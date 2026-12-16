# FurFund — adoption forecast and fundraising in the browser

**PetFinder.my — AI Fur Good (Kaggle Research Hackathon)**

- Live demo: https://lucyleeswiss-lab.github.io/petfinder-ai-fur-good/
- 3-minute demo video: https://youtu.be/yB1D8HPQxnE
- Repository: https://github.com/lucyleeswiss-lab/petfinder-ai-fur-good
- Reproduction notebook: `notebooks/furfund_v1_reproduce.ipynb`

## The problem

PetFinder.my lists 230,000 animals and has produced 89,000 adoptions, yet shelters and individual
rescuers usually work with no budget and no data team. Every extra day an animal waits costs food,
boarding and vet money — and a rescuer cannot tell whether a listing will be adopted in a week or
five months, which details to fix first, or what the wait will cost. FurFund answers those three
questions in one static web page for $0, with the model running inside the visitor's browser.

## What FurFund does

A rescuer fills in the fields an adoption listing carries (species, age, breed, sex, colours, size,
fur, vaccination, deworming, sterilising, health, fee, photos, video count and description), or
starts from one of four one-click sample profiles. One page holds five sections:

1. **Listing** — the intake form.
2. **Score** — an Adoption Speed Score from 0 to 100, the calibrated probability of adoption within
   30 days, a typical-wait band and the five-way outcome distribution.
3. **What to fix first** — for every field the rescuer can still change, the model is re-run with
   that one field altered, showing the lift in percentage points and in days: a per-animal
   counterfactual from the same model, not a generic checklist.
4. **Fund the wait** — a goal of one-off care plus expected days in care × daily food and boarding,
   with milestones along the predicted wait, a simulated donation flow and a sponsor match.
5. **Share** — a poster PNG drawn on a canvas, ready-to-copy share text, and an engagement filter
   demo that credits only signed, human-looking shares.

The page makes no network requests after the first load: no server, no login, no API key, no build
step.

## The data and the model

The training set has 14,993 rows and 24 columns; the test set has 3,972 rows. `AdoptionSpeed` is
ordinal: same day (2.7%), within a week (20.6%), within a month (26.9%), within 90 days (21.7%),
not adopted after 100 days (28.0%). 5,595 rescuers posted the animals, so animals from the same
rescuer share photo style, location, fee habits and phrasing.

Validation therefore groups the five folds by `RescuerID`; a random split lets the model memorise
the rescuer and overstates accuracy. The shipped model is a cold-start variant built only from
fields a first-time rescuer can fill in on day one. It uses four cumulative-hazard gradient-boosted
classifiers, P(y > k) for k = 0..3, and derives class probabilities from the hazard differences, so
the ordinal order is used rather than discarded.

| model (5-fold CV grouped by rescuer) | macro-F1 | accuracy | QWK | AUC (≤30 d) |
|---|---|---|---|---|
| majority class | 0.0875 | 0.2799 | 0.000 | — |
| logistic regression, 7 fields | 0.2261 | 0.3479 | 0.177 | 0.613 |
| HistGB multiclass | 0.2834 | 0.3693 | 0.299 | 0.671 |
| HistGB ordinal, cold start (350 × 31) | 0.2810 | 0.3642 | 0.309 | 0.674 |
| **HistGB ordinal, cold start, shipped (100 × 15)** | **0.2829** | **0.3792** | **0.327** | **0.690** |
| HistGB ordinal + rescuer history (350 × 31) | 0.2977 | 0.3795 | 0.335 | 0.684 |

The shipped model is also the small one: 100 boosting iterations × 15 leaves export to 11,600 tree
nodes, 277 KB of JSON (66 KB gzipped), and it is slightly more accurate than the 350 × 31
configuration (2.17 MB, QWK 0.313, AUC 0.674). A plain JavaScript tree walker evaluates it with no
library. On held-out rows it reproduces scikit-learn's raw margins to a maximum difference of
7.3 × 10⁻⁶; a browser self-test at `/tests/selftest.html` passes 26 checks with max |Δ| 5 × 10⁻⁷.

Calibration is applied before any probability is shown. Raw P(adopted ≤ 30 days) is over-confident
at the top and under-confident at the bottom; an isotonic map fitted on out-of-fold predictions cuts
the expected calibration error from 0.0089 to 0.0019 and ships as a 70-breakpoint step table. Only
that curve is calibrated; the five class probabilities keep the model's shape and are rescaled so
the fast band sums to the calibrated value.

## What the checklist is worth

Averaged over a held-out fold (n = 2,999, base P(≤30 d) = 0.509): a 60+ word description +1.7 pp,
recording vaccination status +1.1 pp, waiving the fee +1.0 pp, three photos +0.9 pp, and a video
−0.2 pp (no gain). The page recomputes these numbers for the animal in the form. Permutation
importance puts age, breed and description length above photo count. A photo-quality pilot was an
honest negative: classical image statistics on 539 photos (296 pets) showed no usable correlation
with adoption speed (|ρ| ≤ 0.11, all p > 0.05), so photo quality is excluded and a learned image
embedding is left for the next iteration.

## Who pays, and how the money reaches the rescue

FurFund does not take a cut and never holds money. Three parties pay:

- **Donors** give small gifts (the demo uses RM 15–100 chips) to the rescue running the campaign;
  the real transaction happens on the rescue's or PetFinder.my's existing payment channel (bank
  transfer, e-wallet or a licensed payment gateway), linked from the share text and poster.
- **Sponsors** pledge a match per verified share (in the demo, the first RM 100 donated is doubled).
  The ledger credits a share only when it carries this session's signed token, the visitor dwelled
  at least 2.5 seconds with pointer movement, and the session is within its three-credit limit. A
  demo "bot farm ×12" is rejected in full.
- **PetFinder.my, shelters and rescuers** pay nothing: hosting is a static GitHub Pages or
  Cloudflare Pages site, and inference runs on the donor's or rescuer's own device.

What is simulated: the donation button, the sponsor match and the engagement ledger. No card data
is collected and no money moves; the page says so on screen ("DEMO — no card, no money moves"). The
conversion rates (0.3% / 1.0% / 2.5%) and average gifts (RM 15–25) are external charity benchmarks,
not measured on PetFinder data. In a live deployment the rescue's payment link replaces the
simulated button and a sponsor's pledge is settled against the signed ledger; PetFinder.my could
host the page or link to it from listings without changing its own systems.

## Cost per 1,000 users versus funds raised

First load is about 400 KB raw (~180 KB gzipped; the model is 277 KB / 66 KB gzipped). 1,000
monthly active users × 4 views is about 1.6 GB/month. Hosting, inference and the optional
engagement ledger all run on free tiers (GitHub/Cloudflare Pages, client CPU, Workers/KV).
**Cost per 1,000 active users: $0.00.**

Against that, the fundraising arithmetic — an assumption, not an observation: per 1,000
fundraising-page visitors, the conservative scenario (0.3% conversion, 3 gifts of RM 15) raises
RM 45; the base (1.0%, 10 gifts of RM 20) raises RM 200 (~US$44); the strong (2.5%, 25 gifts of
RM 25) raises RM 625 (~US$139). Cost is RM 0 in every row. A shelter with 10,000 monthly visits
lands near RM 2,000 per month under the base case. The operating cost is zero, so any gift at all
is net new money for the animals.

## Limitations

- Model quality is moderate: QWK 0.33 and AUC 0.69. FurFund is guidance with a visible band, never
  a gate that hides an animal from donors; same-day adoptions are effectively unpredictable
  (class-0 F1 ≈ 0.00).
- Counterfactual lifts are means over a held-out fold; individual animals move more or less, and
  the page hides a field that comes out negative for that animal.
- Conversion and gift-size figures are external benchmarks; the payment step is simulated.
- Photo quality is not modelled (honest negative result above).
- Presets are written-from-scratch profiles using real code values and measured benchmarks; no
  competition listing text or PetID is redistributed.
- The engagement filter's behavioural layer is a client-side rule demo; a learned classifier
  would need training on synthetic logs and would be disclosed as such.

## Reproduce it

The public notebook `notebooks/furfund_v1_reproduce.ipynb` runs end to end (about 2–3 minutes on a
Kaggle CPU kernel) and writes the shipped artefacts: `model.json`, `calibration.json`,
`catalog.json`, `samples.json`, `metrics.json` and the parity fixture. The live page and self-test
were checked in headless Chromium at desktop and 390 px viewports with 0 console errors.
