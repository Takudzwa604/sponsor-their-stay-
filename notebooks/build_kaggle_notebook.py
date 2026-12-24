"""Stitch the three percent-format scripts into the single Kaggle notebook (run order = dependency order).

    python notebooks/build_kaggle_notebook.py            # → notebooks/sponsor_their_stay.ipynb
The scripts stay the source of truth; never edit the .ipynb by hand.
"""
import re
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
PARTS = [("02_photo_model.py", "Part 1 — Photo appeal model (Profile Booster)"),
         ("01_adoption_wait_model.py", "Part 2 — Adoption-wait model (sponsorship goals)"),
         ("03_donation_ask_simulation.py", "Part 3 — Donation-ask bandit (Thompson sampling)")]

INTRO = """# 🐾 Sponsor Their Stay: data-backed sponsorship pages for animal rescues

**Live demo:** https://takudzwa604.github.io/sponsor-their-stay-/ · **Code:** https://github.com/Takudzwa604/sponsor-their-stay-

This notebook trains and validates every model behind the app, end to end, from the competition's starter data, and
exports the exact files the browser runs (no server-side inference):

| Part | Model | Validation | Exported to the app |
|---|---|---|---|
| 1 | Photo appeal: EfficientNet-B0 embedding + ridge, trained on Pawpularity | 5-fold CV vs mean / photo-flag / heuristic baselines; **external check on 14,652 adoption listings** | `photo_backbone.onnx`, `photo_head.json` |
| 2 | Adoption wait: LightGBM multiclass on form fields + description text (+ cover-photo score) | 5-fold **GroupKFold by RescuerID**; calibration; ablations incl. paid Google APIs | `adoption_lgb*.json`, `text_model.json`, `metadata.json` |
| 3 | Donation ask: Thompson sampling over ask ladders × framings | 500 simulated donor populations, 4 policies, 3 traffic levels (assumptions stated) | `ask_policy.json` |

Part 1 runs first because Part 2 uses its photo scores. All outputs are written to `/kaggle/working/export`, figures to
`/kaggle/working/figures`. A GPU speeds up Part 1's image embedding but is not required.

**Data use.** Only the PetFinder.my starter datasets attached to this competition. Nothing queries the live PetFinder.my
site. Payments in the app are simulated.
"""

OUTRO = """## Summary

* **Photo appeal** beats every baseline (RMSE 18.6 vs 20.6 for the mean; picks the better of two photos ~70% of the time),
  and its score tracks real adoption outcomes on a disjoint dataset, also within the same rescuer.
* **Adoption wait**: with a cover photo the model clearly beats the rule-of-thumb and logistic baselines on QWK and
  long-stay AUC (exact figures in Part 2's results table above). The free on-device photo score captures most of what
  paid Google Vision/NL features add; the remaining gain is marginal and not worth a per-listing API bill. The long-stay
  probability is calibrated, which is what turns it into an honest funding goal.
* **Donation ask**: Thompson sampling is worth it only with pooled traffic: about +20% revenue vs a fixed ask at
  30,000 visitors, roughly break-even for one shelter alone (300). The simulator's parameters are assumptions; a live
  pilot must measure the real lift.

**Limitations.** Expected-days estimates are ±38 days on average; same-day adoptions are rarely predicted; first-time
rescuers and listings without photos have higher error. Photo appeal is hard to predict and the model is conservative.
The donation results come from simulation, not real donors.
"""

def cells_from_script(src: str, part_title: str):
    chunks = re.split(r"^# %%(.*)$", src, flags=re.M)
    out = []
    # chunks: [preamble, tag1, body1, tag2, body2, ...]
    for tag, body in zip(chunks[1::2], chunks[2::2]):
        body = body.strip("\n")
        if not body.strip():
            continue
        if "[markdown]" in tag:
            md = "\n".join(re.sub(r"^# ?", "", ln) for ln in body.splitlines())
            md = re.sub(r"^# Sponsor Their Stay — 0\d: .*$", f"# {part_title}", md, count=1, flags=re.M)
            out.append(nbf.v4.new_markdown_cell(md))
        else:
            out.append(nbf.v4.new_code_cell(body))
    return out

def is_style_cell(c):
    return c.cell_type == "code" and c.source.startswith("import matplotlib\nif \"__file__\"")

def is_style_note(c):
    return c.cell_type == "markdown" and c.source.startswith("Figure style:")

nb = nbf.v4.new_notebook()
nb.cells.append(nbf.v4.new_markdown_cell(INTRO))
seen_style = False
for fname, title in PARTS:
    for c in cells_from_script((HERE / fname).read_text(encoding="utf-8"), title):
        if is_style_cell(c) or is_style_note(c):
            if seen_style and is_style_cell(c):
                continue        # style is defined once, in Part 1
            if seen_style and is_style_note(c):
                continue
            if is_style_cell(c):
                seen_style = True
        nb.cells.append(c)
nb.cells.append(nbf.v4.new_markdown_cell(OUTRO))
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
out = HERE / "sponsor_their_stay.ipynb"
nbf.write(nb, out)
nbf.write(nb, HERE / "kaggle" / out.name)     # copy pushed by `kaggle kernels push -p notebooks/kaggle`
print(f"wrote {out} ({len(nb.cells)} cells)")
