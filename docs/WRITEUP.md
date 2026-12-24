# Sponsor Their Stay: honest, data-backed sponsorship pages that run free in the browser

**Live demo:** https://takudzwa604.github.io/sponsor-their-stay-/ · **Notebook:** https://www.kaggle.com/code/takudzwamanyika/sponsor-their-stay · **Code:** https://github.com/Takudzwa604/sponsor-their-stay- · **Video:** [YouTube link]

## The problem

A lonely "Donate Now" button asks for an unspecified amount, for an unspecified animal, for an unspecified time.
People give more readily to a specific animal with a concrete need, but rescuers have no time to estimate each animal's
stay and its cost, and no budget for AI tools that cost more than they raise.

**Sponsor Their Stay** turns a rescue listing into a sponsorship page with an honest, itemised goal, *"RM1,490 covers
Kopi's expected ~101 days of care plus vaccination and sterilisation"*, computed by models trained on PetFinder.my's own
starter data. Everything runs on the visitor's device, so hosting and inference cost essentially nothing.

## What the system does

1. **Sponsor-goal builder (for rescuers).** The rescuer fills in the same fields as a PetFinder.my listing, and can add
   a cover photo. An adoption-wait model predicts the probability of each adoption-speed band. That gives an expected
   stay, a calibrated chance of waiting 100+ days, and a priority badge. The **goal = expected days × daily care cost +
   outstanding vet items**, and the rescuer can edit every cost. Counterfactual re-scoring shows what would shorten the
   wait (*"stronger cover photo: −22 days"*, *"add 5 photos: −4 days"*).
2. **Shareable sponsor page (for sponsors).** The whole page lives in its URL, so there is nothing to host per animal
   and it shares straight to WhatsApp or Facebook. Suggested amounts and wording are chosen by a **Thompson-sampling bandit** that learns which ask raises the most
   money per visitor.
3. **Photo Booster (premium feature for rescuers and owners).** An on-device model ranks up to 10 photos, recommends the cover and
   flags fixable problems. It is free for 3 photos and unlocked with an RM5 donation. Better cover photos measurably
   shorten predicted stays, so it feeds back into the goal builder.

## How money reaches rescuers

- **Sponsors pay the rescue directly**, through the rescue's own payment link (FPX online banking or card via a
  Malaysian gateway such as Billplz, ToyyibPay or Stripe Payment Links). No platform holds funds. PetFinder.my could add
  an optional platform tip.
- **Photo Booster unlocks** are RM5 donations routed the same way, to a partner rescue or to PetFinder.my.
- **Simulated in the demo:** the "Pay (simulated)" button stands in for the gateway hand-off. Gift totals, the booster
  unlock and the bandit's learning are stored in the browser's local storage, not confirmed by a server. In production a
  small serverless function receives the gateway's **payment webhook**, issues a signed unlock token, and updates the
  bandit's pooled counts (a tiny JSON file refreshed daily).

## Models and validation

All numbers come from the public Kaggle notebook (GPU run; two runs gave identical results). **The live app serves
exactly the model files that run exported**: LightGBM trees evaluated by a small TypeScript tree walker, and the same ONNX
file in ONNX Runtime Web. Unit tests check that browser and Python agree on features and probabilities.

**1. Adoption-wait model.** LightGBM multiclass on listing fields plus a TF-IDF/ridge description score (English, Malay
and Chinese text), plus the cover-photo score when one is given. Validation is 5-fold **GroupKFold by RescuerID**: the
model is never tested on a rescuer it trained on, which mirrors a new shelter using the tool.

| Model | QWK | Long-stay AUC | MAE (days) |
|---|---|---|---|
| Type × age rule of thumb | 0.223 | 0.632 | 42.8 |
| Logistic regression | 0.237 | 0.683 | 42.3 |
| LightGBM, form + text (used without a photo) | 0.384 | 0.774 | 39.1 |
| **+ cover-photo score (used with a photo)** | **0.411** | **0.788** | **38.1** |
| + paid Google Vision/NL API features | 0.420 | 0.791 | 38.0 |

- The long-stay probability is **calibrated decile by decile**, which is what makes it usable as a funding goal. The
  top 10% of animals by predicted risk are true long-stayers 69% of the time, against a 28% base rate.
- Paid Google APIs add only +0.009 QWK. They are left out to keep the per-listing cost at zero.
- Filling in a median photo score when none was uploaded scored *worse* than the no-photo model (0.362), so the app
  ships two models and switches between them.

![Adoption model vs baselines, and calibration](https://raw.githubusercontent.com/Takudzwa604/sponsor-their-stay-/main/docs/figures/adoption_models_calibration.png)

**2. Photo-appeal model.** An EfficientNet-B0 embedding (ONNX, 15 MB) plus a ridge head, trained on 9,912 Pawpularity
photos with 5-fold CV. RMSE is 18.58, against 20.59 for predicting the mean and 20.59 for the hand-labelled photo flags.
Given two photos whose true scores differ by 15 or more points, it picks the better one **70%** of the time. That is the
booster's actual job.

**External check:** I scored the first photo of all 14,652 *adoption* listings, which are different animals with a
different outcome. In the lowest photo-score quintile, 39.6% of animals waited 100+ days; in the highest, 15.4% did. The
effect holds within the same rescuer (Spearman −0.20), so it isn't just that good rescuers take good photos. Adding the
score to the adoption model raises long-stay AUC under grouped CV.

![Photo appeal vs long stays](https://raw.githubusercontent.com/Takudzwa604/sponsor-their-stay-/main/docs/figures/photo_quintiles_long_stay.png)

**3. Donation-ask bandit.** There are 8 arms: 4 amount ladders (low, mid, high, or the animal's own day/week/month of
care) × 2 framings (plain, or *"≈ 1 week of Kopi's food & shelter"*). The bandit uses a Beta posterior on whether a
visitor gives and a Normal-Gamma posterior on gift size, and is **rewarded only by completed payments**. No real
donation data exists, so I validated the *policy* in a behavioural simulator. Willingness to give, anchoring on the
ladder, the framing effect and custom amounts are all assumptions with wide ranges, evaluated over **500 randomly drawn
donor populations**, with expected revenue computed in closed form.

| Visitors learned from | vs fixed ask (median) | Share of best possible | Beats fixed ask |
|---|---|---|---|
| 300 (one shelter alone) | −0.7% | 75% | 47% of worlds |
| 3,000 | +7.5% | 83% | 65% |
| 30,000 (platform-wide pooling) | **+19.6%** | **92%** | **86%** |

The honest conclusion: **one shelter's traffic is too little to learn from**, so learning is pooled across all
sponsor pages, a natural role for PetFinder.my. A permanent A/B split loses about 5% for good. In the
worst 5% of worlds, Thompson sampling earns 16% less than the fixed ask. Real-world lift still needs a live pilot.

![Bandit learning curve](https://raw.githubusercontent.com/Takudzwa604/sponsor-their-stay-/main/docs/figures/bandit_learning_curve.png)

## Operating cost per 1,000 active users vs funds raised

**Measured downloads (compressed, from the live site).** A sponsor page or the goal builder is **0.54 MB**. The Photo
Booster adds **18.8 MB** on first use (15 MB model, 3.9 MB runtime). Browsers cache both.

| Item, per 1,000 monthly active users | Estimate |
|---|---|
| Bandwidth: 1,000 × 0.54 MB + 20% opening the booster × 18.8 MB | ≈ 4.3 GB |
| Static hosting: GitHub Pages (current) | **US$0** (within the free 100 GB/month soft limit) |
| Same traffic on a paid CDN at ~US$0.09–0.12/GB | ≈ US$0.40–0.52 |
| Model inference | **US$0** (runs on the visitor's device) |
| Webhook and bandit counts (serverless) | US$0 on free tiers; ≤ US$5/month flat beyond |
| Gateway fees | charged per gift by the payment provider (~RM1 per FPX payment), not a hosting cost |

**Expected funds (assumptions stated).** The simulator's median is **RM1.44 per sponsor-page visitor** with a fixed ask
and **RM1.75** with pooled Thompson sampling: about **RM1,400–1,750 per 1,000 visitors**. That assumes 2–8% of visitors
are willing to give and a median willingness to give of RM15–60. Halving the share willing to give still leaves about RM700–875. On
top, an assumed 200 rescuers × 10% unlocking × RM5 = RM100 from the booster. **Even on a paid CDN, funds exceed running costs by more
than 300×.** The main real cost is the gateway's per-payment fee, which sponsors' gifts cover.

## Safeguards against bots and abuse

- **The bandit learns only from webhook-verified payments**, never clicks, so bots cannot steer which ask is shown.
- **Goals cannot be inflated:** each sponsor page recomputes the goal from the listing on every view. Every field
  decoded from a URL is clamped to valid ranges and HTML-escaped, and tampered links fail safely (all of this is tested).
- Payment amounts are limited to RM2–5,000, and simulated gifts to 5 per minute per browser. In production, the
  gateway's own fraud checks apply, and page creation sits behind a bot check (e.g. Cloudflare Turnstile) and a
  verified PetFinder.my rescuer account, so pages for non-existent animals can be reported and removed.

## Limitations and next steps

- Expected-days estimates are off by about 38 days on average: planning figures, not promises. Same-day adoptions are
  rarely predicted, and first-time rescuers and listings without photos have higher error.
- Photo appeal is genuinely hard to predict. The model is conservative and best used to compare a rescuer's own photos.
- The donation results come from simulation with stated assumptions, not real donors. The next step is a pooled live
  pilot with real gateway webhooks.
- The default cost figures (RM12/day for a dog, RM8 for a cat, vet items) are rough assumptions; rescuers can edit them.
- **Data:** only the PetFinder.my starter datasets (Adoption Prediction, Pawpularity). Nothing scrapes or queries the
  live PetFinder.my site.
