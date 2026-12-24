# 🐾 Sponsor Their Stay

**Data-backed sponsorship pages for animal rescues, running entirely in the browser.**
Entry for the [PetFinder.my – AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

**Live demo:** https://takudzwa604.github.io/sponsor-their-stay-/

A rescuer describes an animal (and optionally adds a cover photo). Two small models, trained on PetFinder.my's public
starter datasets, estimate **how long the animal is likely to wait for adoption**. That estimate becomes an honest,
itemised sponsorship goal (*"RM1,490 covers Kopi's expected ~101 days of care plus vaccination and sterilisation"*) on a
shareable sponsor page. A premium **Photo Booster** ranks the rescuer's photos and recommends the cover; better cover
photos measurably shorten predicted waits.

> Payments in the demo are **simulated**. No money moves. See [How money would flow](#how-money-would-flow).

## What it does

| Screen | What the model does |
|---|---|
| **Sponsor goal** (`#/`) | Predicts adoption-wait distribution → expected days, P(100+ days), priority badge. Re-scores counterfactuals ("add 5 photos: −4 days", "stronger cover photo: −22 days"). Goal = expected days × daily care cost + outstanding vet items (all editable). |
| **Sponsor page** (`#/p/…`) | The whole page lives in the URL: nothing to host per pet. The goal is **recomputed from the listing on every view**, so editing a link cannot inflate it. Every decoded field is clamped and escaped. |
| **Photo Booster** (`#/boost`) | Scores up to 10 photos on-device (EfficientNet-B0 ONNX + ridge head, ~0.1 s/photo). Free: 3 photos. Unlocked (RM5 donation, simulated): 10 photos + fix-it tips. |

## Models and validation

All numbers are from the public Kaggle run of [`notebooks/sponsor_their_stay.ipynb`](notebooks/sponsor_their_stay.ipynb)
(GPU, reproducible: two runs gave identical results), and **the app serves exactly the model files that run exported**.
Local CPU runs differ in the third decimal (library versions).

**Adoption-wait model** (`01_adoption_wait_model.py`): LightGBM multiclass on form fields + TF-IDF/ridge text score
(+ cover-photo score when available). 5-fold **GroupKFold by RescuerID**: a validation rescuer is never seen in training.

| Model | QWK | Long-stay AUC | MAE (days) |
|---|---|---|---|
| Class prior | 0.000 | 0.500 | 43.8 |
| Type × age rule of thumb | 0.223 | 0.632 | 42.8 |
| Logistic regression | 0.237 | 0.683 | 42.3 |
| LightGBM, form + text (**deployed when no photo**) | 0.384 | 0.774 | 39.1 |
| + cover-photo score (**deployed with photo**) | **0.411** | **0.788** | **38.1** |
| Photo model with median-imputed photo (rejected) | 0.362 | 0.767 | 39.4 |
| + paid Google Vision / NL API features (not deployed) | 0.420 | 0.791 | 38.0 |

Paid Google APIs add only +0.009 QWK / +0.002 AUC on top of the free on-device photo score, not worth a per-listing
API bill. The top 10% of animals by predicted long-stay risk are true long-stayers 69% of the time (base rate 28%), and the
long-stay probability is calibrated decile by decile.

**Photo appeal model** (`02_photo_model.py`): trained on 9,912 Pawpularity photos, 5-fold CV.

| Model | RMSE | Picks the better of two photos* |
|---|---|---|
| Predict the mean | 20.59 | 50% |
| Hand-labelled photo flags | 20.59 | 51% |
| Brightness/sharpness heuristics | 20.72 | 51% |
| MobileNetV3 embedding + ridge | 18.75 | 69% |
| **EfficientNet-B0 embedding + ridge (deployed)** | **18.58** | **70%** |

\*pairs whose true scores differ by ≥15 points.

**External check:** scoring the first photo of 14,652 *adoption* listings (different animals, different outcome), the
lowest photo-score quintile waited 100+ days 39.6% of the time vs 15.4% for the highest; the effect holds *within*
rescuers (Spearman −0.20).

**Donation-ask bandit** (`03_donation_ask_simulation.py`): which suggested amounts (4 ladders) and wording (plain vs
"≈ 1 week of Kopi's food & shelter") each sponsor page shows is chosen by **Thompson sampling** on revenue per visitor,
rewarded by completed payments only. No real donation data exists yet, so the policy is validated in a behavioural
simulator over **500 randomly drawn donor populations** (willingness to give, anchoring, framing effect, all
assumptions with wide ranges):

| Visitors learned from | Thompson vs fixed ask (median) | Share of best possible | Beats fixed ask in |
|---|---|---|---|
| 300 (one shelter alone) | −0.7% | 75% | 47% of worlds |
| 3,000 | +7.5% | 83% | 65% of worlds |
| 30,000 (platform-wide pooling) | **+19.6%** | **92%** | **86% of worlds** |

One shelter's traffic is too little to learn from, so the deployed design pools learning platform-wide. A permanent
even A/B/n split loses ~5% for good. In the worst 5% of worlds (3,000 visitors) Thompson earns 16% less than the fixed
ask. The demo ships priors only; it never presents simulated results as real data.

### Browser ↔ notebook parity
The browser runs the exact exported models: tree dumps evaluated by a small TypeScript walker, the same ONNX file in
ONNX Runtime Web. `npm test` checks features and probabilities against Python on 60 synthetic listings (no competition
rows are redistributed); browser photo scores match Python within ~1–2 points (canvas vs PIL resize).

## How money would flow

- **Sponsors** pay the rescue directly through the rescue's own payment link (FPX / card via e.g. Billplz, ToyyibPay or
  Stripe). The demo's "Pay (simulated)" button stands in for that hand-off.
- **Photo Booster unlocks** are a small donation (RM5) to a partner rescue / PetFinder.my.
- Hosting is a static site (GitHub Pages); inference runs on the visitor's device, so marginal cost per user is ~0.

Cost per 1,000 users vs expected funds raised is estimated in the writeup.

## Repository layout

```
notebooks/            percent-format notebooks: 01 adoption wait, 02 photo appeal, 03 donation-ask bandit
web/                  Vite + TypeScript app
  public/models/      exported models served to the browser
  src/model/          browser ports of the models (+ parity tests)
  e2e/                headless-Chrome end-to-end checks
  test-fixtures/      synthetic parity fixtures (competition images kept local only)
.github/workflows/    test + deploy to GitHub Pages
```

## Run locally

```bash
# models (needs the competition data in data/raw/, see notebooks)
pip install lightgbm scikit-learn pandas pyarrow torch torchvision onnx onnxruntime pillow scipy
python notebooks/02_photo_model.py   # photo model + photo scores for listings
python notebooks/01_adoption_wait_model.py

# app
cd web && npm ci && npm test && npm run dev
```

## Data and limitations

- Trained only on PetFinder.my's public starter datasets (Adoption Prediction 2019, Pawpularity 2021). The app never
  scrapes or queries the live PetFinder.my site.
- Expected-days figures are typically ±38 days off: they're planning estimates, not promises. Same-day adoptions are
  rarely predicted; first-time rescuers and listings without photos have higher error.
- Photo appeal is hard to predict: the model is conservative (rarely outside 22–66) and best used to compare a rescuer's
  own photos.
- Cost defaults (RM12/day dog, RM8/day cat, vet items) are rough assumptions and editable in the UI.
- Booster unlock and gift history are stored in `localStorage` for the demo; production needs server-issued tokens after
  a verified payment webhook.
