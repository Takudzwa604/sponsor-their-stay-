# %% [markdown]
# # Sponsor Their Stay — 03: Which donation ask should a sponsor page show?
#
# **Decision.** Each sponsor page shows a ladder of suggested amounts and a framing. The ladder matters: high asks lose
# donors but raise the average gift, low asks do the opposite, and the best trade-off is unknown in advance.
# We use **Thompson sampling** (a Bayesian bandit) to learn, from *verified gifts only*, which ask converts visitors into the
# most money, while still showing every option often enough to learn.
#
# **No real donation data exists for this product yet**, so this notebook validates the *policy* in a behavioural simulator
# and is explicit about what that does and doesn't show:
# * The simulator's parameters are **assumptions**. Instead of trusting one guess, we draw **500 random "worlds"** from wide
#   ranges and evaluate every policy in all of them, so the conclusions hold across the plausible space, not at a tuned point.
# * Rewards are revenue from completed (webhook-verified) payments, never clicks, so bots that click buttons can't steer
#   the bandit.
# * What it *can't* show: the real-world size of the lift. That needs a live pilot (the policy is built to run one safely).

# %%
import json, time
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
ON_KAGGLE = Path("/kaggle/input").exists()
ROOT = Path("/kaggle/working") if ON_KAGGLE else (Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd().parent)
OUT = ROOT / "export" if ON_KAGGLE else ROOT / "web/public/models"
OUT.mkdir(parents=True, exist_ok=True)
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

# %% [markdown]
# ## 1. Arms: 4 ask ladders × 2 framings
# The *care* ladder is the app's current default (1 day / 1 week / 1 month of care at RM12/day for a dog).

# %%
LADDERS = {
    "low":  [5, 10, 20],
    "care": [12, 85, 360],
    "mid":  [10, 25, 50],
    "high": [25, 50, 100],
}
FRAMINGS = ["plain", "impact"]   # impact: "RM85 = one week of Kopi's food and shelter"
ARMS = [(l, f) for l in LADDERS for f in FRAMINGS]
K = len(ARMS)
DEFAULT_ARM = ARMS.index(("care", "plain"))
ladder_arr = np.array([LADDERS[l] for l, _ in ARMS], dtype=float)          # (K, 3)
is_impact = np.array([f == "impact" for _, f in ARMS])
print(pd.DataFrame({"arm": [f"{l}/{f}" for l, f in ARMS], "ladder": [LADDERS[l] for l, _ in ARMS]}))

# %% [markdown]
# ## 2. Behavioural simulator
# Per visitor:
# 1. With probability `q` the visitor is *warm* (willing to give at all). Impact framing multiplies `q` by `1 + f_imp`.
# 2. A warm visitor has willingness-to-give `W ~ LogNormal(log m, s)`.
# 3. **Anchoring:** the ladder shifts `W` by `(ladder median / RM25)^κ`.
# 4. They give the **largest suggested amount ≤ W**. If `W` is below every option they type a custom amount `W` with
#    probability `p_custom`, otherwise they leave. (This makes expected revenue computable in closed form, below.)
#
# Each world draws its own parameters from wide ranges:
#
# | parameter | range | meaning |
# |---|---|---|
# | `q` | 2–8% | share of visitors who would give anything (shared-link traffic) |
# | `m` | RM15–60 | median willingness to give |
# | `s` | 0.6–1.2 | spread of willingness (log scale) |
# | `κ` | 0–0.35 | strength of anchoring on the ladder |
# | `f_imp` | −5% to +35% | effect of impact framing on giving at all (could be slightly negative) |
# | `p_custom` | 5–30% | chance an under-ladder visitor types their own amount |

# %%
def draw_worlds(n, rng):
    return dict(q=rng.uniform(0.02, 0.08, n), m=rng.uniform(15, 60, n), s=rng.uniform(0.6, 1.2, n),
                kappa=rng.uniform(0, 0.35, n), f_imp=rng.uniform(-0.05, 0.35, n), p_custom=rng.uniform(0.05, 0.30, n))

def visit(world, arms, rng):
    """One visitor per world. arms: (N,) arm index per world → gift amount (0 = no gift)."""
    n = len(arms)
    q = world["q"] * np.where(is_impact[arms], 1 + world["f_imp"], 1.0)
    warm = rng.random(n) < q
    lad = ladder_arr[arms]
    W = np.exp(np.log(world["m"]) + world["s"] * rng.standard_normal(n)) * (lad[:, 1] / 25.0) ** world["kappa"]
    fits = lad <= W[:, None]
    best = np.where(fits, lad, 0).max(axis=1)
    custom = (best == 0) & (rng.random(n) < world["p_custom"])
    gift = np.where(best > 0, best, np.where(custom, W, 0.0))
    return np.where(warm, gift, 0.0)

def true_rpv(world):
    """Exact expected revenue per visitor for every arm in every world (closed form under the lognormal model)."""
    from scipy.stats import norm
    N = len(world["q"]); out = np.zeros((N, K))
    for k in range(K):
        lad = ladder_arr[k]
        mu = np.log(world["m"]) + world["kappa"] * np.log(lad[1] / 25.0)
        sd = world["s"]
        cdf = lambda a: norm.cdf((np.log(a) - mu) / sd)
        # P(give tier j) = P(a_j <= W < a_{j+1}); the top tier takes everything above a_3
        upper = [cdf(lad[1]), cdf(lad[2]), np.ones(N)]
        tier = sum(lad[j] * (upper[j] - cdf(lad[j])) for j in range(3))
        partial = np.exp(mu + sd ** 2 / 2) * norm.cdf((np.log(lad[0]) - mu - sd ** 2) / sd)   # E[W; W < a1]
        q = world["q"] * (1 + world["f_imp"] if is_impact[k] else 1.0)
        out[:, k] = q * (tier + world["p_custom"] * partial)
    return out

N_WORLDS = 500
rng = np.random.default_rng(SEED)
worlds = draw_worlds(N_WORLDS, rng)
t0 = time.time()
RPV = true_rpv(worlds)
# sanity check: closed form vs simulation for a few worlds
_r = np.random.default_rng(9); _arm = np.full(N_WORLDS, 3)
_mc = np.mean([visit(worlds, _arm, _r) for _ in range(20_000)], axis=0)
print("closed form vs Monte Carlo (arm 3), median |rel diff|:", np.median(np.abs(_mc / RPV[:, 3] - 1)).round(3))
print(f"true RPV computed in {time.time()-t0:.0f}s")
best_arm = RPV.argmax(1)
print("How often each arm is truly best across worlds:")
print(pd.Series([f"{ARMS[k][0]}/{ARMS[k][1]}" for k in best_arm]).value_counts(normalize=True).round(3))
print("\nRevenue per 1,000 visitors (RM), median across worlds:")
print(pd.Series(np.median(RPV, 0) * 1000, index=[f"{l}/{f}" for l, f in ARMS]).round(0))
print(f"\nDefault arm (care/plain) earns {np.median(RPV[:, DEFAULT_ARM] / RPV.max(1)):.1%} of the best arm's revenue (median world)")

# %% [markdown]
# **Takeaway so far:** no single ladder wins everywhere, which is exactly the case for learning online rather than picking
# one up front.
#
# ## 3. Policies
# * **Fixed default**: always `care/plain` (what the app did before this notebook).
# * **Uniform A/B/n**: split traffic evenly forever (the classic test that never stops paying for exploration).
# * **ε-greedy (10%)**: best observed mean revenue, random 10% of the time.
# * **Thompson sampling**: Beta posterior on *P(gift)* × Normal-Gamma posterior on *log gift size*;
#   sample both, pick the arm with the highest sampled revenue per visitor.
# * **Oracle**: knows the best arm in each world (upper bound, unachievable).

# %%
class Thompson:
    """Vectorised over worlds. Same maths as web/src/ask.ts (unit-tested there)."""
    A0, B0 = 1.0, 30.0                    # Beta prior on P(gift): mean ≈ 3%
    MU0, KAPPA0, ALPHA0, BETA0 = np.log(30.0), 1.0, 2.0, 1.0   # Normal-Gamma prior on log gift: median ≈ RM30
    def __init__(self, n, rng):
        self.rng = rng
        self.n = np.zeros((n, K)); self.d = np.zeros((n, K)); self.sx = np.zeros((n, K)); self.sxx = np.zeros((n, K))
    def posterior(self):
        d = self.d; xbar = np.where(d > 0, self.sx / np.maximum(d, 1), 0.0)
        S = np.maximum(self.sxx - d * xbar ** 2, 0)
        kn = self.KAPPA0 + d
        mun = (self.KAPPA0 * self.MU0 + d * xbar) / kn
        an = self.ALPHA0 + d / 2
        bn = self.BETA0 + S / 2 + self.KAPPA0 * d * (xbar - self.MU0) ** 2 / (2 * kn)
        return kn, mun, an, bn
    def choose(self):
        kn, mun, an, bn = self.posterior()
        p = self.rng.beta(self.A0 + self.d, self.B0 + self.n - self.d)
        sigma2 = np.minimum(1.0 / self.rng.gamma(an, 1.0 / bn), 4.0)
        mu = mun + np.sqrt(sigma2 / kn) * self.rng.standard_normal(kn.shape)
        return np.argmax(p * np.exp(mu + sigma2 / 2), axis=1)
    def update(self, arms, gift):
        i = np.arange(len(arms))
        self.n[i, arms] += 1
        g = gift > 0
        lg = np.log(np.where(g, gift, 1.0))
        self.d[i, arms] += g; self.sx[i, arms] += lg * g; self.sxx[i, arms] += lg ** 2 * g

class EpsGreedy:
    def __init__(self, n, rng, eps=0.1):
        self.rng, self.eps = rng, eps; self.n = np.zeros((n, K)); self.r = np.zeros((n, K))
    def choose(self):
        mean = np.where(self.n > 0, self.r / np.maximum(self.n, 1), np.inf)   # try every arm once first
        greedy = mean.argmax(1)
        explore = self.rng.random(len(greedy)) < self.eps
        return np.where(explore, self.rng.integers(0, K, len(greedy)), greedy)
    def update(self, arms, gift):
        i = np.arange(len(arms)); self.n[i, arms] += 1; self.r[i, arms] += gift

class Fixed:
    def __init__(self, arm): self.arm = arm
    def choose(self): return np.full(N_WORLDS, self.arm)
    def update(self, *a): pass

class Uniform:
    def __init__(self, rng): self.rng = rng
    def choose(self): return self.rng.integers(0, K, N_WORLDS)
    def update(self, *a): pass

class Oracle:
    def choose(self): return best_arm
    def update(self, *a): pass

def run(policy, T, seed):
    """Expected revenue (true RPV of chosen arm) — removes gift-size noise from the comparison — plus picks over time."""
    r = np.random.default_rng(seed)
    exp_rev = np.zeros(N_WORLDS); share_best = np.zeros(T)
    for t in range(T):
        arms = policy.choose()
        gift = visit(worlds, arms, r)
        policy.update(arms, gift)
        exp_rev += RPV[np.arange(N_WORLDS), arms]
        share_best[t] = (arms == best_arm).mean()
    return exp_rev, share_best

# %% [markdown]
# ## 4. Results at three traffic levels
# * **300 visitors**: one shelter's sponsor pages in a month, learning alone.
# * **3,000**: a busy shelter, or ten small ones pooling what they learn.
# * **30,000**: platform-wide pooling (PetFinder.my scale).

# %%
rows, curves = [], {}
for T in [300, 3_000, 30_000]:
    rev = {}
    for name, make in [("Fixed default (care/plain)", lambda: Fixed(DEFAULT_ARM)),
                       ("Uniform A/B/n", lambda: Uniform(np.random.default_rng(1))),
                       ("ε-greedy 10%", lambda: EpsGreedy(N_WORLDS, np.random.default_rng(2))),
                       ("Thompson sampling", lambda: Thompson(N_WORLDS, np.random.default_rng(3))),
                       ("Oracle (upper bound)", lambda: Oracle())]:
        t0 = time.time()
        rev[name], sb = run(make(), T, seed=100 + T)
        if T == 30_000: curves[name] = sb
        print(f"T={T:>6} {name:28s} {time.time()-t0:5.1f}s")
    oracle = rev["Oracle (upper bound)"]
    for name, r_ in rev.items():
        rows.append(dict(visitors=T, policy=name,
                         rm_per_1000=1000 * np.median(r_ / T),
                         pct_of_oracle=np.median(r_ / oracle),
                         p10_pct_of_oracle=np.quantile(r_ / oracle, 0.10),
                         beats_default=np.mean(r_ > rev["Fixed default (care/plain)"] + 1e-9),
                         lift_vs_default=np.median(r_ / rev["Fixed default (care/plain)"] - 1)))
res = pd.DataFrame(rows)
print(res.round(3).to_string(index=False))

# %% [markdown]
# ## 5. Learning curve (30,000 visitors): share of visitors shown the truly best arm

# %%
win = 500
lc = pd.DataFrame({k: pd.Series(v).rolling(win, min_periods=1).mean().iloc[[299, 999, 2999, 9999, 29999]].values
                   for k, v in curves.items() if k != "Oracle (upper bound)"},
                  index=["300", "1,000", "3,000", "10,000", "30,000"])
print(lc.round(3))

# %%
fig, ax = plt.subplots(figsize=(7.2, 3.8))
x = np.arange(1, 30_001)
spec = [("Thompson sampling", S1, "-"), ("ε-greedy 10%", S2, "-"), ("Uniform A/B/n", S3, "-"), ("Fixed default (care/plain)", MUTED, "--")]
for name, col, ls in spec:
    yv = pd.Series(curves[name]).rolling(win, min_periods=50).mean().values * 100
    ax.plot(x, yv, color=col, linestyle=ls, label=name)
    ax.text(31_500, yv[-1], name.split(" (")[0], color=INK, fontsize=9, va="center")
ax.set_xscale("log"); ax.set_xlim(100, 30_000)
ax.set_xticks([300, 1000, 3000, 10_000, 30_000], ["300\none shelter", "1k", "3k", "10k", "30k\nplatform"])
ax.set_ylabel("Visitors shown the best ask (%)"); ax.set_xlabel("Visitors learned from (log scale)")
ax.set_title(f"Learning which ask works, across {N_WORLDS} simulated donor populations")
save(fig, "bandit_learning_curve")

# %% [markdown]
# ## 6. Robustness: worlds where the default is already best, and where framing backfires

# %%
ts = res[(res.visitors == 3_000)]
default_best = best_arm == DEFAULT_ARM
backfire = worlds["f_imp"] < 0
rev3 = {}
for name, make in [("Thompson sampling", lambda: Thompson(N_WORLDS, np.random.default_rng(3))),
                   ("Fixed default (care/plain)", lambda: Fixed(DEFAULT_ARM))]:
    rev3[name], _ = run(make(), 3_000, seed=103_000)
ratio = rev3["Thompson sampling"] / rev3["Fixed default (care/plain)"]
print(f"worlds where default is truly best: {default_best.mean():.1%}; TS vs default there: median {np.median(ratio[default_best]) - 1:+.1%}")
print(f"worlds where impact framing backfires: {backfire.mean():.1%}; TS vs default there: median {np.median(ratio[backfire]) - 1:+.1%}")
print(f"worst-case world (5th percentile) TS vs default: {np.quantile(ratio, 0.05) - 1:+.1%}")

# %% [markdown]
# ## 7. Export for the browser
# The deployed policy uses the same priors and arms. Live counts (impressions, verified gifts, log-gift sums) would come
# from the payment webhook as a small JSON refreshed daily; the demo ships **only the priors** (no simulated results are
# presented as real data) and updates a local posterior from this browser's simulated gifts.

# %%
policy = dict(arms=[dict(id=f"{l}/{f}", ladder=l, framing=f, amounts=LADDERS[l]) for l, f in ARMS],
              default_arm=f"{ARMS[DEFAULT_ARM][0]}/{ARMS[DEFAULT_ARM][1]}",
              prior=dict(a0=Thompson.A0, b0=Thompson.B0, mu0=float(Thompson.MU0), kappa0=Thompson.KAPPA0,
                         alpha0=Thompson.ALPHA0, beta0=Thompson.BETA0, sigma2_cap=4.0),
              counts={f"{l}/{f}": dict(n=0, d=0, sx=0.0, sxx=0.0) for l, f in ARMS},
              simulation=dict(worlds=N_WORLDS, results=res.round(4).to_dict("records")),
              built=time.strftime("%Y-%m-%d"))
(OUT / "ask_policy.json").write_text(json.dumps(policy, indent=1), encoding="utf-8")
print("wrote", OUT / "ask_policy.json")
