# %% [markdown]
# # Sponsor Their Stay — 02: Photo appeal model (premium "Profile Booster")
#
# **Product job.** A rescuer uploads 1–10 photos of an animal. The booster ranks them, recommends the cover photo and
# flags fixable problems (too dark, blurry, low resolution). Inference runs in the browser via ONNX Runtime Web, so the
# marginal cost per user is ~0.
#
# **Training data.** PetFinder.my Pawpularity (9,912 photos, score 1–100 derived from page-view engagement).
# **External check.** We then score the *first photo* of every animal in the Adoption Prediction dataset and test whether
# the photo score carries signal about real adoption speed (a different outcome, a different set of animals).
#
# **Parity.** The exact ONNX file used here is the one served to the browser, and the JS heuristics are computed on the
# same 224×224 resized pixels.

# %%
import json, glob, time, warnings, importlib.util, subprocess, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
# Kaggle images ship torch/torchvision; ONNX tooling may be missing
for mod, pkg in [("onnx", "onnx"), ("onnxruntime", "onnxruntime")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
import onnxruntime as ort
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_squared_error
from scipy.stats import spearmanr
import lightgbm as lgb

ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore")
SEED = 42
ON_KAGGLE = Path("/kaggle/input").exists()
if ON_KAGGLE:
    PAW = Path(glob.glob("/kaggle/input/**/petfinder-pawpularity-score", recursive=True)[0])
    ADO = Path(glob.glob("/kaggle/input/**/petfinder-adoption-prediction", recursive=True)[0])
    OUT, CACHE = Path("/kaggle/working/export"), Path("/kaggle/working/cache")
    ROOT = Path("/kaggle/working")
else:
    ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent
    PAW, ADO = ROOT / "data/raw/petfinder-pawpularity-score", ROOT / "data/raw/petfinder-adoption-prediction"
    OUT, CACHE = ROOT / "web/public/models", ROOT / "data/cache"
OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# Figure style: white surface, recessive grid, validated categorical slots (blue, orange, aqua), direct labels on
# every series (orange/aqua sit below 3:1 contrast on white, so they are never the only cue).

# %%
import matplotlib
if "__file__" in globals(): matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "lines.linewidth": 2, "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left"})
FIG = Path("/kaggle/working/figures") if ON_KAGGLE else ROOT / "docs/figures"
FIG.mkdir(parents=True, exist_ok=True)
def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight", facecolor="white")
    if "__file__" in globals(): plt.close(fig)
    else: plt.show()

# %%
paw = pd.read_csv(PAW / "train.csv")
y = paw.Pawpularity.values.astype(float)
print(paw.shape, "mean", y.mean().round(2), "std", y.std().round(2), "share at 100:", (y == 100).mean().round(3))

# %% [markdown]
# ## 1. Export candidate backbones to ONNX
# Two small ImageNet backbones that are realistic in a browser. We take the penultimate embedding.

# %%
import torch, torchvision
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True     # reproducible GPU embeddings across reruns
torch.backends.cudnn.benchmark = False

class Embed(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        if name == "mobilenet_v3_large":
            m = torchvision.models.mobilenet_v3_large(weights="IMAGENET1K_V2")
            self.body = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten(), m.classifier[0], m.classifier[1])
        elif name == "efficientnet_b0":
            m = torchvision.models.efficientnet_b0(weights="IMAGENET1K_V1")
            self.body = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
    def forward(self, x):  # x: uint8-range float RGB, NCHW, 0..255 — normalisation lives inside the graph
        return self.body((x / 255.0 - self.mean) / self.std)

BACKBONES = ["mobilenet_v3_large", "efficientnet_b0"]
for name in BACKBONES:
    path = CACHE / f"{name}.onnx"
    if not path.exists():
        net = Embed(name).eval()
        torch.onnx.export(net, torch.zeros(1, 3, 224, 224), path, input_names=["pixels"], output_names=["embedding"],
                          dynamic_axes={"pixels": {0: "n"}, "embedding": {0: "n"}}, opset_version=17, dynamo=False)
    print(name, f"{path.stat().st_size/1e6:.1f} MB")

# %% [markdown]
# ## 2. Preprocessing + JS-computable photo heuristics
# Squash-resize to 224×224 (no crop, so the animal is never cut off). Heuristics are computed on those same pixels:
# brightness, contrast, colourfulness (Hasler–Süsstrunk), sharpness (variance of Laplacian), plus original resolution and aspect.

# %%
S = 224
def load_pixels(path):
    im = Image.open(path); w, h = im.size
    im = im.convert("RGB").resize((S, S), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8), w, h

def heuristics(px, w, h):
    f = px.astype(np.float32)
    lum = 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    rg = f[..., 0] - f[..., 1]; yb = 0.5 * (f[..., 0] + f[..., 1]) - f[..., 2]
    lap = (-4 * lum[1:-1, 1:-1] + lum[:-2, 1:-1] + lum[2:, 1:-1] + lum[1:-1, :-2] + lum[1:-1, 2:])
    return dict(brightness=lum.mean(), contrast=lum.std(),
                colourfulness=np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2),
                sharpness=np.log1p(lap.var()), dark_frac=(lum < 40).mean(), bright_frac=(lum > 235).mean(),
                min_side=float(min(w, h)), aspect=w / h)

def embed_all(paths, tag):
    """Returns {backbone: embeddings}, heuristics DataFrame; cached to disk."""
    cache = CACHE / f"{tag}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True); return {b: z[b] for b in BACKBONES}, pd.DataFrame(list(z["heur"]))
    # GPU (Kaggle): run the same PyTorch modules that were exported; CPU: run the exported ONNX files.
    # Section 2b checks the two give the same embeddings.
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        nets = {b: Embed(b).eval().cuda() for b in BACKBONES}
        def run_b(b, x):
            with torch.no_grad(): return nets[b](torch.from_numpy(x).cuda()).cpu().numpy()
    else:
        sess = {b: ort.InferenceSession(str(CACHE / f"{b}.onnx"), providers=["CPUExecutionProvider"]) for b in BACKBONES}
        run_b = lambda b, x: sess[b].run(None, {"pixels": x})[0]
    embs = {b: [] for b in BACKBONES}; heur = []
    t0 = time.time()
    with ThreadPoolExecutor(8) as pool:                       # JPEG decode + resize is the CPU bottleneck
        for start in range(0, len(paths), 64):
            loaded = list(pool.map(load_pixels, paths[start:start + 64]))
            heur += [heuristics(px, w, h) for px, w, h in loaded]
            x = np.stack([px for px, _, _ in loaded]).transpose(0, 3, 1, 2).astype(np.float32)
            for b in BACKBONES: embs[b].append(run_b(b, x))
            if start % 2048 == 0: print(f"{tag}: {start}/{len(paths)}  {time.time()-t0:.0f}s  ({'GPU' if use_gpu else 'CPU/ONNX'})")
    embs = {b: np.concatenate(v) for b, v in embs.items()}
    np.savez(cache, heur=np.array(heur, dtype=object), **embs)
    return embs, pd.DataFrame(heur)

E, H = embed_all([PAW / "train" / f"{i}.jpg" for i in paw.Id], "pawpularity")
print({b: e.shape for b, e in E.items()}, H.shape)

# %% [markdown]
# ### 2b. Parity: PyTorch module vs the exported ONNX file (what the browser runs)

# %%
_x = np.stack([load_pixels(PAW / "train" / f"{i}.jpg")[0] for i in paw.Id[:16]]).transpose(0, 3, 1, 2).astype(np.float32)
for b in BACKBONES:
    with torch.no_grad(): t_out = Embed(b).eval()(torch.from_numpy(_x)).numpy()
    o_out = ort.InferenceSession(str(CACHE / f"{b}.onnx"), providers=["CPUExecutionProvider"]).run(None, {"pixels": _x})[0]
    print(f"{b}: max |torch − onnx| = {np.abs(t_out - o_out).max():.2e}  (embedding scale ~{np.abs(t_out).mean():.2f})")

# %% [markdown]
# ## 3. Validation: 5-fold CV (stratified on score deciles)
# Metrics: **RMSE** (competition metric), **Spearman ρ**, and the product metric **pairwise accuracy** — for random pairs of
# photos whose true scores differ by ≥ 15 points, how often does the model rank them correctly (random = 50%)?

# %%
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(paw, pd.qcut(y, 10, labels=False, duplicates="drop")))
rng = np.random.default_rng(SEED)
PAIRS = rng.integers(0, len(y), size=(200_000, 2))
PAIRS = PAIRS[np.abs(y[PAIRS[:, 0]] - y[PAIRS[:, 1]]) >= 15]

def pair_acc(pred, truth=y, pairs=PAIRS):
    d_true = truth[pairs[:, 0]] - truth[pairs[:, 1]]; d_pred = pred[pairs[:, 0]] - pred[pairs[:, 1]]
    return float((np.sign(d_true) == np.sign(d_pred)).mean() + 0.5 * (d_pred == 0).mean())

def report(name, oof):
    return dict(model=name, rmse=float(np.sqrt(mean_squared_error(y, oof))), spearman=float(spearmanr(y, oof)[0]),
                pair_acc=pair_acc(oof))

def cv(fit_predict):
    oof = np.zeros(len(y))
    for tr, va in folds: oof[va] = fit_predict(tr, va)
    return oof

results = []
results.append(report("B0: predict the mean", cv(lambda tr, va: np.full(len(va), y[tr].mean()))))
meta_cols = ["Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory", "Group", "Collage", "Human", "Occlusion", "Info", "Blur"]
M = paw[meta_cols].values.astype(float)
results.append(report("B1: hand-labelled photo flags (linear)", cv(lambda tr, va: LinearRegression().fit(M[tr], y[tr]).predict(M[va]))))
Hn = H.values.astype(float)
def lgb_fp(X):
    def f(tr, va):
        m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=50, verbose=-1, random_state=SEED)
        return m.fit(X[tr], y[tr]).predict(X[va])
    return f
results.append(report("B2: image heuristics (LightGBM)", cv(lgb_fp(Hn))))

def ridge_fp(X, alpha):
    def f(tr, va):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        return Ridge(alpha=alpha).fit((X[tr] - mu) / sd, y[tr]).predict((X[va] - mu) / sd)
    return f

for b in BACKBONES:
    for a in [1000, 3000, 10000, 30000]:
        results.append(report(f"E: {b} embedding + ridge(α={a})", cv(ridge_fp(E[b], a))))
print(pd.DataFrame(results).round(4).to_string())

# %% [markdown]
# ## 4. Pick the deployed model
# Check whether appending the heuristics to the best embedding helps; if not, deploy embedding-only and use the
# heuristics purely for the plain-language tips.

# %%
emb_res = [r for r in results if r["model"].startswith("E:")]
best = min(emb_res, key=lambda r: r["rmse"])
BEST_B = next(b for b in BACKBONES if b in best["model"]); BEST_A = float(best["model"].split("α=")[1].rstrip(")"))
X_plus = np.hstack([E[BEST_B], Hn])
r_plus = report(f"E+H: {BEST_B} + heuristics ridge(α={BEST_A:g})", cv(ridge_fp(X_plus, BEST_A)))
results.append(r_plus)
USE_HEUR = r_plus["rmse"] < best["rmse"] - 0.02
X_dep = X_plus if USE_HEUR else E[BEST_B]
oof_dep = cv(ridge_fp(X_dep, BEST_A))
results.append(report(f"M: {BEST_B}{' + heuristics' if USE_HEUR else ''} ridge(α={BEST_A:g}) [deployed]", oof_dep))
res_df = pd.DataFrame(results).round(4)
print(res_df.to_string())

# %% [markdown]
# ## 5. Error analysis

# %%
err = pd.DataFrame({"y": y, "pred": oof_dep, "abs": np.abs(y - oof_dep)})
print("MAE by true-score bucket:\n", err.groupby(pd.cut(err.y, [0, 20, 40, 60, 80, 99, 100]))["abs"].mean().round(1))
print("\nPrediction range:", np.percentile(oof_dep, [1, 50, 99]).round(1), "(model is conservative — rarely predicts extremes)")
for c in ["Blur", "Occlusion", "Human", "Collage", "Group"]:
    print(f"{c:10s} MAE with flag {err["abs"][paw[c] == 1].mean():.1f}  without {err["abs"][paw[c] == 0].mean():.1f}")
print("\nHeuristic correlations with truth (Spearman):")
for c in H.columns: print(f"  {c:14s} {spearmanr(H[c], y)[0]:+.3f}")

# %% [markdown]
# ## 6. External validation on real adoption outcomes
# Score the first photo of each listed animal in the Adoption Prediction data (a disjoint set of animals). Question: do
# listings with higher photo scores get adopted faster, and does the score add to the adoption model under the same
# rescuer-grouped CV used in notebook 01?

# %%
ado = pd.read_csv(ADO / "train/train.csv")
first = [ADO / "train_images" / f"{p}-1.jpg" for p in ado.PetID]
has = np.array([p.exists() for p in first])
Ea, Ha = embed_all([p for p, h in zip(first, has) if h], "adoption_first_photo")
mu, sd = X_dep.mean(0), X_dep.std(0) + 1e-6
head = Ridge(alpha=BEST_A).fit((X_dep - mu) / sd, y)
Xa = np.hstack([Ea[BEST_B], Ha.values.astype(float)]) if USE_HEUR else Ea[BEST_B]
ado["photo_score"] = np.nan
ado.loc[has, "photo_score"] = head.predict((Xa - mu) / sd)
# Hand-off to notebook 01 (the adoption-wait model uses this as an optional feature)
ado[["PetID", "photo_score"]].to_csv(CACHE / "adoption_photo_scores.csv", index=False)
print(f"{has.mean():.1%} of listings have a photo")
print("Spearman(photo_score, AdoptionSpeed):", round(spearmanr(ado.photo_score[has], ado.AdoptionSpeed[has])[0], 4))
q = pd.qcut(ado.photo_score, 5, labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
print(ado.groupby(q).agg(mean_speed=("AdoptionSpeed", "mean"), pct_long_stay=("AdoptionSpeed", lambda s: (s == 4).mean())).round(3))
# Within-rescuer comparison removes "good rescuers take good photos" confounding
ado["ps_within"] = ado.photo_score - ado.groupby("RescuerID").photo_score.transform("mean")
multi = ado[has & (ado.groupby("RescuerID").PetID.transform("count") >= 5)]
print("Within-rescuer Spearman (rescuers with ≥5 listings):",
      round(spearmanr(multi.ps_within, multi.AdoptionSpeed - multi.groupby("RescuerID").AdoptionSpeed.transform("mean"))[0], 4))

# %%
qt = ado.groupby(q).AdoptionSpeed.apply(lambda s_: (s_ == 4).mean())
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.bar(range(5), qt.values * 100, color=S1, width=0.62)
for i, v in enumerate(qt.values * 100): ax.text(i, v + 0.8, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
ax.set_xticks(range(5), ["Lowest", "2nd", "3rd", "4th", "Highest"])
ax.set_xlabel("Cover-photo appeal score (quintile)"); ax.set_ylabel("Waited 100+ days (%)")
ax.set_ylim(0, max(qt.values * 100) * 1.18); ax.grid(axis="x", visible=False)
ax.set_title(f"Better first photos, shorter stays ({len(ado[has]):,} adoption listings)")
save(fig, "photo_quintiles_long_stay")

# %% [markdown]
# ### Does the photo score improve the adoption-wait model?
# Re-run notebook 01's deployed configuration with and without `photo_score` (NaN when no photo).

# %%
# Lightweight re-implementation of notebook 01's set-up (keeps this notebook standalone):
from sklearn.metrics import cohen_kappa_score, roc_auc_score
ya = ado.AdoptionSpeed.values
gfolds = list(GroupKFold(5).split(ado, ya, ado.RescuerID))
base_cols = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "MaturitySize", "FurLength",
             "Vaccinated", "Dewormed", "Sterilized", "Health", "Quantity", "Fee", "State", "VideoAmt", "PhotoAmt"]
Xb = ado[base_cols].astype(float).assign(rescuer_listings=ado.RescuerID.map(ado.RescuerID.value_counts()).astype(float))
P = dict(objective="multiclass", num_class=5, learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, seed=SEED)
def grouped(X):
    oof = np.zeros((len(ya), 5))
    for tr, va in gfolds:
        m = lgb.train(P, lgb.Dataset(X.iloc[tr], ya[tr]), 3000, valid_sets=[lgb.Dataset(X.iloc[va], ya[va])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    return dict(auc_long_stay=round(roc_auc_score(ya == 4, oof[:, 4]), 4),
                spearman=round(spearmanr(oof @ np.arange(5), ya)[0], 4))
ext = pd.DataFrame([dict(model="tabular core", **grouped(Xb)),
                    dict(model="tabular core + photo_score", **grouped(Xb.assign(photo_score=ado.photo_score)))])
print(ext.to_string())

# %% [markdown]
# ## 7. Export for the browser
# * `photo_backbone.onnx` — the backbone (normalisation inside the graph; input = 0–255 RGB, 1×3×224×224)
# * `photo_head.json` — standardisation + ridge weights over [embedding ‖ heuristics], score percentiles for the UI
# * `photo_parity.json` — 12 fixture images' heuristics + scores for the browser end-to-end test (kept local)

# %%
import shutil
shutil.copy(CACHE / f"{BEST_B}.onnx", OUT / "photo_backbone.onnx")
pct = np.percentile(head.predict((X_dep - mu) / sd), np.arange(0, 101)).round(3).tolist()
head_json = dict(backbone=BEST_B, input_size=S, heuristics=list(H.columns), heuristics_in_head=bool(USE_HEUR), emb_dim=int(E[BEST_B].shape[1]),
                 mean=mu.round(6).tolist(), std=sd.round(6).tolist(), coef=head.coef_.round(7).tolist(),
                 intercept=float(head.intercept_), train_percentiles=pct,
                 heuristic_ranges={c: [float(H[c].quantile(.05)), float(H[c].quantile(.5)), float(H[c].quantile(.95))] for c in H.columns},
                 validation=res_df.iloc[-1].to_dict(), baselines=res_df.to_dict("records"), external=ext.to_dict("records"),
                 built=time.strftime("%Y-%m-%d"))
(OUT / "photo_head.json").write_text(json.dumps(head_json), encoding="utf-8")

# Browser parity fixtures (local only): 12 Pawpularity images + expected scores for web/e2e/booster.mjs.
# Skipped on Kaggle so no competition images are written to public notebook outputs.
if not ON_KAGGLE:
    fx_dir = OUT.parents[1] / "test-fixtures" / "images"; fx_dir.mkdir(parents=True, exist_ok=True)   # git-ignored
    fx = []
    for i in paw.sample(12, random_state=3).index:
        src = PAW / "train" / f"{paw.Id[i]}.jpg"; shutil.copy(src, fx_dir / src.name)
        fx.append(dict(file=src.name, heuristics=H.loc[i].round(5).tolist(), score=float(head.predict(((X_dep[i] - mu) / sd)[None])[0])))
    (fx_dir.parent / "photo_parity.json").write_text(json.dumps(fx), encoding="utf-8")
for p in ["photo_backbone.onnx", "photo_head.json"]:
    print(f"{p:22s} {(OUT / p).stat().st_size/1e6:.2f} MB")
