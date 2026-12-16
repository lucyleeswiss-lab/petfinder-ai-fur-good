# PetFinder.my — AI Fur Good (Kaggle Research Hackathon)

Working repository for the **PetFinder.my — AI Fur Good** hackathon ($50,000; deadline
2027-02-28 23:59 UTC). The entry is **FurFund**: a static web app where a rescuer enters the fields
an adoption listing carries, and the page says how long adoption will probably take, which listing
fixes are worth doing first, and how much money to raise for that wait. All inference runs in the
visitor's browser, so the running cost is $0.

- Competition: https://www.kaggle.com/competitions/petfinder-ai-fur-good
- Entry status: rules accepted (team `lucyleego`, 2026-12-16)
- License: code MIT, documentation CC BY 4.0 (competition requires an OSI license for a winning entry)
- GitHub: https://github.com/lucyleeswiss-lab/petfinder-ai-fur-good
- Live demo (GitHub Pages): **https://lucyleeswiss-lab.github.io/petfinder-ai-fur-good/**
- Live self-test: https://lucyleeswiss-lab.github.io/petfinder-ai-fur-good/tests/selftest.html
- 3-minute demo video (YouTube, public): https://youtu.be/yB1D8HPQxnE

![FurFund — desktop](docs/screenshots/desktop-default.png)

## What is in this repository

```
web/                          the product (static files, no build step, no server)
  index.html, styles.css      one page, five sections: listing → score → fix list → fund → share
  app.js                      UI, counterfactual checklist, fundraising maths, poster, engagement filter
  model.js                    tree traversal + calibration + class probabilities (browser inference)
  features.js                 raw listing fields → the 40-number feature vector (port of the notebook)
  model.json                  4 hazard ensembles, 11,600 nodes, 277 KB (66 KB gzipped)
  calibration.json            isotonic step table for P(adopted ≤ 30 days), 70 breakpoints
  catalog.json                integer code maps + breed/colour/state names for the form
  samples.json               four one-click presets with the outputs Python expects from them
  metrics.json                every number the docs quote, machine-readable
  tests/selftest.html         in-browser parity test: JS inference vs the notebook (26 checks)
  tests/viewports.html        the page in phone/tablet frames for layout checks
notebooks/furfund_v1_reproduce.ipynb   the public-notebook deliverable: audit → CV → calibration →
                                       counterfactuals → export, with outputs saved
scripts/01_eda.py             dataset audit → data/eda_summary.json
scripts/02_model.py           grouped-CV baselines + ordinal model, calibration, importance, lifts
scripts/03_photo_pilot.py     photo-quality pilot (honest negative result)
scripts/04_export_model.py    export the shipped model to web/model.json (+ parity fixture)
scripts/05_size_sweep.py      model size vs accuracy sweep → data/model_size_sweep.json
docs/WRITEUP.md               the Kaggle Writeup (≤1,500 words)
docs/design.md                product, serving, cost and limitation design note
docs/screenshots/             the images referenced here (headless Chromium, 2026-12-16)
docs/rules-and-rubric.md      verified competition constraints summarised in English
data/*.json                   machine-readable results behind every number quoted
```

## Run it

```bash
cd web && python3 -m http.server 8000    # browsers block local JSON reads from file://
# → http://localhost:8000            the app
# → http://localhost:8000/tests/selftest.html    inference parity test
```

Or open the deployed copy: https://lucyleeswiss-lab.github.io/petfinder-ai-fur-good/
(the parity test is at `/tests/selftest.html`, also reachable from `/selftest.html`).

`web/tests/qa_headless.py` drives the same pages in headless Chromium (console errors, presets,
fix list, donation, poster, bot filter, phone viewport) and regenerates `docs/screenshots/`:

```bash
pip install playwright && playwright install chromium
python3 web/tests/qa_headless.py
```

The notebook runs on Kaggle (attach the *PetFinder.my Adoption Prediction* dataset) or locally:

```bash
pip install pandas numpy scipy scikit-learn pillow
python3 -m nbconvert --to notebook --execute notebooks/furfund_v1_reproduce.ipynb --output-dir /tmp
```

It writes `model.json`, `calibration.json`, `catalog.json`, `samples.json`, `metrics.json` and
`tests/parity_sample.json` into `web/` (or `/kaggle/working/furfund_web/` on Kaggle) — the same
files the page loads.

Raw competition data is **not** committed (competition rules: non-commercial use, no redistribution
to non-participants), and the shipped presets contain no competition listing text or PetID: they
are profiles built from the dataset's patterns with written-from-scratch description text.
Reproduce the raw data with the Kaggle API after joining:

```bash
python -m kaggle competitions download -c petfinder-ai-fur-good -p data/raw --unzip
```

The full archive is 3.12 GB (≈600 files, mostly listing photos). Two workspace limits were hit: a
single file cannot exceed **512 MiB**, so `download-all` cannot be saved whole, and the file list API
rate-limits after ~15 paged requests. The CSV files and the photo sample were therefore fetched one
file at a time through `competitions.CompetitionApiService/DownloadDataFile`.

## What the product does

| screen | what it is | where the ML is |
|---|---|---|
| **Listing** | the same 12 fields an adoption listing carries, plus photo/video counts and free text | — |
| **Score** | 0–100 Speed Score, calibrated `P(adopted ≤ 30 days)`, a typical-wait band and the five-way outcome distribution | 4 cumulative-hazard tree ensembles, evaluated in JavaScript |
| **Fix list** | each row re-runs the model with one field changed and shows the lift in pp and days | the model's own counterfactual, per animal |
| **Fund the wait** | goal = one-off care + expected days × daily cost, milestones along the wait, simulated donations and a sponsor match | expected days come from the model; the arithmetic is stated plainly |
| **Share** | PNG poster, share text, and an engagement filter that credits only signed, in-limit, human-looking shares | rules + a documented bot filter, demo only |

Payments are **simulated** (rule requirement); no card data is collected and no money moves.
The page makes **no network request after the first load** — the model files are the only assets.

## Headline results (2026-12-16, reproduced by the notebook)

Data: 14,993 training rows × 24 columns, 3,972 test rows × 23 columns, no PetID overlap. 5,595
rescuers, the top 10 of them hold 13.9% of rows. AdoptionSpeed is ordinal: 0 same day (2.7%),
1 within a week (20.6%), 2 within a month (26.9%), 3 within 90 days (21.7%), 4 not adopted after
100 days (28.0%). 2.27% of listings have no photo; the median description is 44 words and 23.1% are
under 20 words; 15.5% ask a fee.

Validation is grouped by `RescuerID` (5 folds): one rescuer's animals share photo style, location,
fee habits and wording, so a random split leaks.

| model | macro-F1 | accuracy | QWK | AUC (≤30 d) |
|---|---|---|---|---|
| majority class | 0.0875 | 0.2799 | 0.000 | — |
| logistic, 7 fields | 0.2261 | 0.3479 | 0.177 | 0.613 |
| HistGB multiclass | 0.2834 | 0.3693 | 0.299 | 0.671 |
| HistGB ordinal, cold start | 0.2810 | 0.3642 | 0.309 | 0.674 |
| **HistGB ordinal, cold start, shipped size** | **0.2829** | **0.3792** | **0.327** | **0.690** |
| HistGB ordinal + rescuer history | 0.2977 | 0.3795 | 0.335 | 0.684 |

The product ships the **cold-start** model: a first-time rescuer has no portfolio history, and
dropping the two rescuer features costs 0.017 macro-F1. Its size (100 boosting iterations × 15
leaves, 11,600 nodes) is also *more* accurate than the bigger 350 × 31 configuration — that pair of
facts is the whole zero-cost argument.

**Calibration is mandatory before display.** Raw `P(adopted ≤ 30 days)` is over-confident at the top
and under-confident at the bottom (ECE 0.0089); the isotonic map fitted on out-of-fold predictions
cuts it to **0.0019** and is shipped as a 70-breakpoint step table. The five class probabilities
keep the model's own shape, rescaled so the fast band sums to that calibrated number; mapping three
cumulative curves independently would let two of them collide and collapse a class to ~0%.

**Actionable counterfactuals** (held-out fold, n = 2,999, base `P(≤30 d)` = 0.509): description to
60+ words **+1.7 pp**, vaccination status recorded **+1.1 pp**, fee waived **+1.0 pp**, three photos
**+0.9 pp**, a video **−0.2 pp** (no gain). The page recomputes these per animal, so the number
beside a checkbox is that model's answer for that listing, not the population average.

**Browser serving, measured:** the four hazard models export to 11,600 nodes = 276.9 KB of JSON
(65.7 KB gzipped) and are walked by `web/model.js` with no library. The exported trees reproduce
scikit-learn's raw margins to **7.3e-06**; `web/tests/selftest.html` re-checks traversal,
featurisation, calibration and expected days in a real browser (26 checks, max |Δ| 5e-7).

**Presets** (measured against the training data, not invented): adult dog with one photo, a fee and
8 words → 14/100, median 156 days, while similar listings were adopted within 30 days 36% of the
time (n = 152); complete kitten listing → 56/100, median 25 days (52%, n = 4,272); cat with no photo
or text → 28/100 (28%, n = 341); purebred puppy with a fee → 78/100, median 9 days (51%, n = 409).

**Honest negative result:** classical photo statistics (brightness, contrast, Laplacian variance,
colourfulness, resolution, file size) on 539 sampled listing photos show no usable correlation with
adoption speed (|Spearman ρ| ≤ 0.11, all p > 0.05, 296 pets, sampled classes 0–1 only), and the
cover photo is statistically indistinguishable from photo #2. Hand-made photo-quality heuristics are
therefore excluded; an image branch needs a learned embedding, which is next iteration's work.

## Cost per 1,000 users

| item | value |
|---|---|
| first load | ≈400 KB raw / ≈180 KB gzipped (HTML+CSS+JS ≈120 KB, model 277 KB / 66 KB gzipped) |
| 1,000 MAU × 4 views | ≈1.6 GB/month |
| hosting | $0 — Cloudflare Pages free tier (unlimited bandwidth) or GitHub Pages (100 GB/month) |
| inference | $0 — client CPU, no server call, no API key |
| optional ledger | $0 — Workers/KV free tiers (100k requests/day) |
| **cost per 1,000 active users** | **$0.00** |

Fundraising maths (external charity benchmarks, **not** measured on PetFinder data): per 1,000
fundraising-page visitors at 0.3% / 1.0% / 2.5% conversion with RM 15–25 gifts → RM 45 / 200 / 625
raised, cost RM 0.

## Status

- [x] Join the competition (rules accepted 2026-12-16)
- [x] Dataset audit, baselines, ordinal model, calibration, error analysis
- [x] Photo pilot (negative result, documented)
- [x] Static product: five sections, in-browser inference, counterfactual fix list, fund calculator,
      poster, engagement filter — verified in headless Chromium (0 console errors, desktop + 390 px)
- [x] Public Kaggle notebook v1 (reproduces every number, writes the shipped artefacts)
- [x] Public GitHub repository push → https://github.com/lucyleeswiss-lab/petfinder-ai-fur-good
- [x] Hosting: GitHub Pages (`gh-pages` branch, `web/` served at the site root) →
      https://lucyleeswiss-lab.github.io/petfinder-ai-fur-good/
- [x] Writeup → docs/WRITEUP.md (≤1,500 words)
- [x] 3-minute demo video → https://youtu.be/yB1D8HPQxnE (public on YouTube, 2:43, 720p), Media Gallery
