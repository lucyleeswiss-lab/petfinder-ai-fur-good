# PetFinder.my — AI Fur Good (Kaggle Research Hackathon)

Working repository for the **PetFinder.my — AI Fur Good** hackathon ($50,000; deadline
2027-02-28 23:59 UTC). The goal is a *working* digital fundraising system for PetFinder.my,
shelters and individual rescuers, where a data-science/ML component does real work and the
running cost stays near zero.

- Competition: https://www.kaggle.com/competitions/petfinder-ai-fur-good
- Entry status: rules accepted (team `lucyleego`, 2026-12-16)
- License: code MIT, documentation CC BY 4.0 (competition requires an OSI license for a winning entry)

## What is in this repository

```
scripts/01_eda.py            dataset audit → data/eda_summary.json
scripts/02_model.py          grouped-CV baselines + ordinal gradient-boosting model,
                             calibration, permutation importance, counterfactual "profile lift"
                             → data/model_results.json
scripts/03_photo_pilot.py    photo-quality pilot on a sampled set of listing photos
                             → data/photo_pilot.json, data/photo_features.csv
scripts/04_export_model.py   export the shipped model to web/model.json (+ parity fixture)
scripts/05_size_sweep.py     model size vs accuracy sweep → data/model_size_sweep.json
web/model.json, model.js     the model and its browser-side inference (277 KB / 69 KB gzipped)
docs/design.md               product, serving and cost design
docs/rules-and-rubric.md     verified competition constraints summarized in English
data/*.json                  machine-readable results behind every number quoted
```

Raw competition data is **not** committed (competition rules: non-commercial use, no
redistribution to non-participants). Reproduce it with the Kaggle API after joining:

```bash
python -m kaggle competitions download -c petfinder-ai-fur-good -p data/raw --unzip
```

The full archive is 3.12 GB (≈600 files, mostly listing photos). Note two workspace limits hit
here: a single file cannot exceed **512 MiB** (writing a larger file fails with `OSError: [Errno 27]
File too large`), so `download-all` cannot be saved whole, and the file list API rate-limits
after ~15 paged requests. The CSV files and the photo sample were therefore fetched one file at a
time through the Kaggle API (`competitions.CompetitionApiService/DownloadDataFile`, which needs
the full path, e.g. `petfinder-adoption-prediction/train/train.csv`).

## Headline results (2026-12-16)

Data: 14,993 training rows × 24 columns, 3,972 test rows × 23 columns, no PetID overlap.
AdoptionSpeed is ordinal: 0 same day (2.7%), 1 within a week (20.6%), 2 within a month (26.9%),
3 within 90 days (21.7%), 4 not adopted after 100 days (28.0%).

Validation is **grouped by RescuerID** (5 folds): 5,595 rescuers post multiple pets and a
random split leaks their style, location and photo habits into the validation fold.

| model | macro-F1 | accuracy | QWK | AUC (adopted ≤30 d) |
|---|---|---|---|---|
| majority class | 0.0875 | 0.2799 | 0.000 | — |
| logistic (7 fields) | 0.2261 | 0.3479 | 0.177 | 0.613 |
| HistGB multiclass | 0.2923 | 0.3775 | 0.314 | 0.676 |
| **HistGB ordinal (4 cumulative hazards)** | **0.2977** | **0.3795** | **0.335** | **0.684** |
| HistGB ordinal, cold start (rescuer-history features removed) | 0.2810 | 0.3642 | 0.309 | 0.674 |

The cold-start variant is what the product ships: a first-time rescuer has no portfolio history,
and dropping those two features costs only ~0.02 macro-F1.

The ordinal model is over-confident in its top decile (predicted 0.85 vs observed 0.73) and
under-confident at the bottom (0.14 vs 0.22), so the product applies isotonic calibration
before showing any score to a rescuer.

Actionable counterfactuals (held-out fold, n=2,999, base P(adopted ≤30 d) = 0.515):
description ≥ 60 words **+1.9 pp**, resolve vaccination status **+1.0 pp**, fee → 0 **+0.9 pp**,
≥ 3 photos **+0.7 pp**, add a video **+0.1 pp**.

Browser serving: the four hazard models export to 11,600 tree nodes = 277 KB of JSON
(68.6 KB gzipped) and are evaluated in plain JavaScript; the exported trees reproduce
scikit-learn's raw margins to 8.4e-06. Smaller trees were both cheaper and slightly more
accurate (see the sweep table in `docs/design.md`), which is the whole zero-cost argument.

Honest negative result: classical photo statistics (brightness, contrast, Laplacian variance,
colourfulness, resolution, file size) on 539 sampled listing photos show **no usable
correlation** with adoption speed (|Spearman ρ| ≤ 0.11, all p > 0.05, 296 pets, sampled classes
0–1 only), and the cover photo (#1) is statistically indistinguishable from photo #2. Hand-made
photo-quality heuristics are therefore excluded from the product; an image branch needs a
learned embedding model, not handcrafted features.

## Reproducing

```bash
pip install --user pandas numpy scipy scikit-learn pillow
python3 scripts/01_eda.py
python3 scripts/02_model.py
python3 scripts/03_photo_pilot.py    # needs the Kaggle API and a joined competition
python3 scripts/05_size_sweep.py     # ~3 min: size/accuracy trade-off
python3 scripts/04_export_model.py   # writes web/model.json
```

## Status

- [x] Join the competition (rules accepted)
- [x] Dataset audit, baselines, ordinal model, calibration, error analysis
- [x] Photo pilot
- [ ] Product build (static site + in-browser inference)
- [ ] Public Kaggle Notebook, Writeup (≤1,500 words), 3-minute demo video
