# FurFund — design note

A zero-cost digital fundraising system for PetFinder.my, shelters and individual rescuers.
This note covers what is built, where machine learning actually does work, what it costs, and
which claims are still assumptions.

## 1. Product

A single static page (no server, no login) with five screens:

1. **Intake** — the rescuer adds photos and the same fields an adoption listing carries
   (type, age, breed, gender, colours, size, fur, vaccinated/dewormed/sterilised, health, fee,
   state, video, free-text description).
2. **Score** — an *Adoption Speed Score* (0–100) and an expected time-to-adoption band, both from
   a calibrated ordinal model that runs in the browser.
3. **Fix list** — for every field the rescuer can still change, the model is re-run with that one
   field changed and the resulting lift is shown in percentage points and expected days.
   This is a counterfactual computed from the same model, not a heuristic.
4. **Fundraising page** — goal = vet costs + (expected waiting days × daily boarding/food cost),
   with milestones placed along the expected wait. The goal arithmetic is transparent and stated
   as such; only the timing comes from the model.
5. **Donate / share** — donation checkout is **simulated** (no real card processing), and the
   share loop records only engagements that pass a bot filter.

## 2. Where the ML is real

Model: four cumulative-hazard gradient-boosted classifiers, `P(y > k)` for k = 0..3 over the
ordinal label (0 = adopted same day … 4 = not adopted after 100 days). Class probabilities come
from the differences of the hazards, which also yields P(adopted ≤ 30 days) directly.

Validation (5 folds grouped by `RescuerID`, so a rescuer's other pets never sit in the training
fold of the same rescuer):

| model | macro-F1 | accuracy | QWK | AUC (≤30 d) |
|---|---|---|---|---|
| majority class | 0.0875 | 0.2799 | — | — |
| logistic, 7 fields | 0.2261 | 0.3479 | 0.177 | 0.613 |
| HistGB multiclass | 0.2923 | 0.3775 | 0.314 | 0.676 |
| **HistGB ordinal** | **0.2977** | **0.3795** | **0.335** | **0.684** |
| HistGB ordinal, cold start | 0.2810 | 0.3642 | 0.309 | 0.674 |

Calibration is mandatory before display: the raw top decile predicts 0.85 against an observed
0.73, and the bottom decile 0.14 against 0.22, so an isotonic map is fitted on out-of-fold
predictions and shipped as a small lookup table.

Counterfactual lift measured on a held-out fold (n = 2,999, base P(≤30 d) = 0.515):
description ≥ 60 words **+1.9 pp**, resolve vaccination status **+1.0 pp**, fee → 0 **+0.9 pp**,
≥ 3 photos **+0.7 pp**, add a video **+0.1 pp**.

### Serving the model for $0

The tree ensemble is exported to compact JSON (each node is
`[feature, threshold, left, right, value]`, ≈22 bytes) and evaluated by a few hundred lines of
plain JavaScript in the browser. 100 boosting iterations × 5 classes ≈ 64 KB; the four ordinal
models total ≈ 250 KB, 60–90 KB gzipped. No API key, no inference server, no per-request cost.
ONNX Runtime Web is only needed if a learned image embedding model is added later.

## 3. Cost per 1,000 users

| item | value |
|---|---|
| first load | ≈400 KB raw / ≈180 KB gzipped (HTML+JS 120 KB, model 250 KB) |
| 1,000 MAU × 4 views | ≈1.6 GB/month |
| hosting | $0 — Cloudflare Pages free tier (unlimited bandwidth) or GitHub Pages (100 GB/month) |
| inference | $0 — client CPU/GPU |
| optional ledger | $0 — Workers/KV free tiers (100k requests/day) |
| **cost per 1,000 active users** | **$0.00** |

## 4. Fundraising math (assumption, not observation)

Per 1,000 fundraising-page visitors, average gift RM15–25 (≈$3.3–5.5):

| scenario | conversion | raised (RM) | ≈USD | cost | cost / raised |
|---|---|---|---|---|---|
| conservative | 0.3% | 45 | $10 | $0 | 0% |
| base | 1.0% | 200 | $44 | $0 | 0% |
| strong | 2.5% | 625 | $139 | $0 | 0% |

These conversion rates are external charity benchmarks, **not** measured on PetFinder data.
For scale: PetFinder.my lists 230,000 animals and has produced 89,000 adoptions; a shelter with
10,000 monthly visits lands near RM2,000/month of additional giving under the base scenario.

## 5. Abuse resistance

Only engagements that pass a signed-token + per-session limit check are credited toward sponsor
matching. A small classifier on engagement features (dwell time, pointer entropy, repeat
intervals) is trained on **synthetic** logs and used only as a secondary signal; this limitation
is stated in the Writeup rather than hidden.

## 6. Known limitations

1. Model quality is moderate (AUC 0.68). It is presented as guidance with bands, never as a
   gate that would hide a pet from donors.
2. Same-day adoptions are effectively unpredictable (class-0 F1 = 0.004); the top band says
   "likely fast", not a number.
3. Conversion and average-gift figures are external benchmarks, and the payment step is
   simulated, as the rules allow.
4. The bot classifier is trained on synthetic engagement logs.
5. No image-quality branch yet: classical photo statistics showed no usable signal
   (|Spearman ρ| ≤ 0.11, n = 296 pets, sampled classes 0–1), so an image branch must be built on
   learned embeddings in a later iteration.
6. The live demo must stay online through judging; it is static and free, but the account and
   domain must remain active.

## 7. Reproduction

See the root `README.md`; scripts 01–03 regenerate every number quoted here.
