# Demo video: script and shot list (target 2:45, hard limit 3:00)

Judges shortlist the top 100 entries **on the video alone**, judging how clearly it shows a *working system*. So the
video is a live screen recording of the real site, with plain voiceover, and the working product appears within the
first 10 seconds. Flashy editing earns nothing; clarity does.

## Before recording (10-minute checklist)

- [ ] **Photos you're allowed to show publicly.** Use your own pet photos or ones with a free licence (e.g. Unsplash or
      Pexels), **not** the competition's Pawpularity images. You need: 1 clear, bright, close-up photo of a cat; 1 dim
      or blurry photo of the same or a similar cat; 4–5 mixed photos of one animal for the booster. Put them in one folder.
- [ ] Open a **fresh private/incognito window** (so gift totals and the booster unlock start from zero), and set the
      browser window to 1920×1080 with zoom at 110–125% so text is readable on YouTube. Hide the bookmarks bar.
- [ ] Open tabs in this order:
      1. https://takudzwa604.github.io/sponsor-their-stay-/
      2. https://www.kaggle.com/code/takudzwamanyika/sponsor-their-stay (scrolled to the top; outputs visible)
- [ ] Do one dry run of every step: the booster model downloads ~19 MB on first use, so open the booster once before
      recording (in the same window) so it's cached and loads instantly on camera. Then reset its unlock by opening a
      new private window, or record the booster first-use as part of the take.
- [ ] Recorder: **Windows: Win + Alt + R** (Xbox Game Bar) or OBS Studio. Record the voiceover live or afterwards in
      Clipchamp (built into Windows). Speak at a relaxed pace, about 150 words/minute.
- [ ] Your numbers on screen may differ by a day or two if you use your own photos. That's fine: read what's on screen.

## Script

Voiceover is ~370 words (about 2:30 spoken, leaving room for pauses). Times are cumulative.

---

### 1 · Hook: the product in the first 10 seconds (0:00–0:12)

**Screen:** Goal builder already open with the **Kopi (senior dog)** example loaded. Cursor rests on "~101 days" and "71%".

**Voiceover:**
> "This is Kopi, a six-year-old black mixed-breed dog. Our model says dogs like Kopi wait about a hundred days for a
> home, with a seventy-one percent chance of waiting longer. Sponsor Their Stay turns that into a sponsorship goal
> people can actually fund."

---

### 2 · The goal builder: a model doing real work (0:12–0:45)

**Screen:**
1. Scroll the right panel slowly: probability bars → "What would shorten the wait" → goal table (RM1,490).
2. In the form, change **Photos** from 1 to 5 and watch the numbers drop live.
3. Open "Adjust cost assumptions", change *Daily care, dog* from 12 to 10, and watch the goal update. Close it.

**Voiceover:**
> "A rescuer fills in the same fields as a PetFinder listing. A LightGBM model, trained on PetFinder's own adoption
> data, predicts the wait. The goal is that stay times the daily cost of care, plus outstanding vet work, and every
> cost is editable. It also re-scores what-ifs, like adding photos, all inside the browser."

---

### 3 · Cover photo changes the prediction (0:45–1:10)

**Screen:**
1. Click the **Comot (kitten)** example: "~51 days".
2. Click "Add the cover photo" and choose the **dim/blurry** photo: appeal score low, wait rises (around 60+ days), and
   the top suggestion becomes "Use a stronger cover photo … −20-something days".
3. Choose the **bright close-up** instead: wait drops (around 40 days).

**Voiceover:**
> "Photos matter. An image model scores the cover photo on the rescuer's own device; it's never uploaded. A weak photo
> pushes Comot's wait up; a strong one brings it down by weeks. Across fourteen thousand real listings, animals with
> the weakest photos were two and a half times as likely to wait over a hundred days."

---

### 4 · Sponsor page and the donation flow (1:10–1:40)

**Screen:**
1. Type a rescue name (e.g. "Demo Rescue"), then click **Create shareable sponsor page**.
2. Show the page: badge, story, goal, progress bar at RM0.
3. Click a suggested amount → the payment dialog (point at the yellow "Simulated payment" note) → **Pay (simulated)**.
   The progress bar moves.
4. Open "Why these amounts?" for 2 seconds. Click **Copy** on the share link.

**Voiceover:**
> "One click creates a sponsor page. It lives entirely in the link, and the goal is recomputed every view, so editing
> the link can't inflate it. Payments here are simulated; in production they go straight to the rescue's own FPX or
> card link. The suggested amounts come from a Thompson-sampling bandit that learns from completed payments only."

---

### 5 · Photo Booster: the premium feature (1:40–2:05)

**Screen:**
1. Click **Photo Booster ✨**. Drop 4–5 photos: 3 get scored (free tier) and the best gets "★ Recommended cover photo".
2. Click **Donate RM5 & unlock (simulated)**, then drop the photos again: all scored, with fix-it tips such as "Too dark".

**Voiceover:**
> "The Photo Booster ranks a rescuer's photos: free for three, and an RM5 donation unlocks ten plus fix-it tips. It
> picks the better of two photos about seventy percent of the time, so it's a comparison tool, not a grade."

---

### 6 · Under the hood: validation (2:05–2:35)

**Screen:** Kaggle notebook tab. Scroll to and pause ~4 s on each figure:
1. *Adoption-wait model vs baselines* + calibration plot.
2. *Better first photos, shorter stays* bar chart.
3. *Learning which ask works* bandit curve.

**Voiceover:**
> "Everything is validated in a public Kaggle notebook. The adoption model is tested with rescuer-grouped
> cross-validation, so it never sees the shelter it's tested on. It beats rule-of-thumb baselines, and its
> probabilities are calibrated. Paid Google APIs would add almost nothing, so we don't use them. For the donation
> bandit we're honest: with no real donor data we tested it across five hundred simulated donor populations. It needs
> pooled traffic to pay off, about twenty percent more than a fixed ask at platform scale."

---

### 7 · Cost and close (2:35–2:48)

**Screen:** Back to the sponsor page (with the progress bar moved). End on the URL bar.

**Voiceover:**
> "Free static hosting and on-device models mean near-zero cost per thousand users, against over a thousand ringgit
> raised per thousand visitors in our simulation. Sponsor Their Stay. Links are in the writeup."

---

## After recording

- Trim dead air at the start and end only. No music is needed (if you add any, keep it quiet under the voice).
- Check the length is **under 3:00** (aim 2:45–2:55).
- Upload to YouTube as **Unlisted or Public** (judges must be able to open it without signing in), title
  "Sponsor Their Stay: PetFinder.my AI Fur Good demo". Then put the link in the writeup's `[YouTube link]` placeholder
  and in the Media Gallery.
- Take 3–4 screenshots for the gallery while recording: goal builder, cover-photo result, sponsor page, booster results.
