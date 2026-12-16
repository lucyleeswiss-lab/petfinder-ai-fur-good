# FurFund — design note

A zero-cost digital fundraising system for PetFinder.my, shelters and individual rescuers.
This note covers what is built, where machine learning actually does work, what it costs, and
which claims are still assumptions. Every number here is reproduced by
`notebooks/furfund_v1_reproduce.ipynb` and stored in `web/metrics.json`.

![FurFund — desktop](screenshots/desktop-default.png)

## 1. Product

One static page (no server, no login, no build step) with five sections:

1. **Listing** — the same fields an adoption listing carries (type, age, breed, gender, colours,
   size, fur, vaccinated/dewormed/sterilised, health, quantity, fee, state, video, photos,
   free-text description, name). Four one-click presets let a judge test it immediately.
2. **Score** — an *Adoption Speed Score* (0–100), the calibrated chance of adoption within 30 days,
   a typical-wait band and the five-way outcome distribution, all from a model that runs in the browser.
3. **Fix list** — for every field the rescuer can still change, the model is re-run with that one
   field changed and the lift is shown in percentage points and in days. This is a counterfactual
   computed from the same model, per animal — not a heuristic and not a population average.
4. **Fund the wait** — goal = one-off care + (expected days in care × daily food/boarding), with
   milestones placed along the expected wait. The goal arithmetic is transparent and stated as
   such; only the number of days comes from the model.
5. **Share** — poster PNG generated on a canvas, share text, and an engagement filter that credits
   only shares carrying this session's signature, inside a per-session limit, and with human-looking
   behaviour. Donations are **simulated** (no card, no money moves), as the rules allow.

## 2. Where the ML is real

Model: four cumulative-hazard gradient-boosted classifiers, `P(y > k)` for k = 0..3 over the ordinal
label (0 = adopted same day … 4 = not adopted after 100 days). Class probabilities come from the
differences of the hazards, so the order of the label is used rather than thrown away.

Validation (5 folds grouped by `RescuerID`, so a rescuer's other animals never sit in the training
fold of the same rescuer; 5,595 rescuers, top 10 hold 13.9% of rows):

| model | macro-F1 | accuracy | QWK | AUC (≤30 d) |
|---|---|---|---|---|
| majority class | 0.0875 | 0.2799 | — | — |
| logistic, 7 fields | 0.2261 | 0.3479 | 0.177 | 0.613 |
| HistGB multiclass | 0.2834 | 0.3693 | 0.299 | 0.671 |
| HistGB ordinal, cold start | 0.2810 | 0.3642 | 0.309 | 0.674 |
| **HistGB ordinal, cold start, shipped size (100 × 15)** | **0.2829** | **0.3792** | **0.327** | **0.690** |
| HistGB ordinal + rescuer history | 0.2977 | 0.3795 | 0.335 | 0.684 |

The product ships the cold-start variant: a first-time rescuer has no history, and the two rescuer
features are worth only 0.017 macro-F1. It is also the *small* variant, which was both cheaper and
more accurate (section below).

**Calibration is mandatory before anything is shown.** The raw 30-day probability is over-confident
at the top (predicted 0.75 against an observed 0.74 in the top decile of the bigger model, 0.85 vs
0.73 in earlier runs) and under-confident at the bottom. An isotonic map fitted on out-of-fold
predictions cuts the expected calibration error of `P(adopted ≤ 30 days)` from **0.0089 to 0.0019**
and ships as a 70-breakpoint step table (`web/calibration.json`, <1 KB). The browser reproduces the
fit exactly (max table error 0.0).

Only that one curve ships. Mapping all three cumulative probabilities independently was tried and
rejected: two curves can collide and collapse a class probability to ~0%, which reads as a bug.
Instead the five class probabilities keep the model's own shape and are rescaled so that the fast
band (classes 0–2) sums to the calibrated 30-day probability — one calibrated number, a coherent
distribution around it.

Counterfactual lift measured on a held-out fold (n = 2,999, base P(≤30 d) = 0.509):
description ≥ 60 words **+1.7 pp**, record the vaccination status **+1.1 pp**, fee → 0 **+1.0 pp**,
≥ 3 photos **+0.9 pp**, add a video **−0.2 pp**. The page recomputes the same procedure for the
animal in the form, so what a rescuer sees is that animal's own counterfactual.

Permutation importance (macro-F1 drop, held-out fold) puts age, breed and description length above
photo count — which is why the Fix List ranks description first and says a video does little.

### Serving the model for $0 (measured, not estimated)

The tree ensemble is exported to compact JSON (`web/model.json`, format
`{base, trees: [[[feature, threshold, left, right, value], ...]]}`) and evaluated by plain
JavaScript (`web/model.js`), with no library and no server.

Size/accuracy sweep (`scripts/05_size_sweep.py`, same grouped CV; JSON size is the exact download):

| boosting iters × leaves | nodes | JSON | QWK | macro-F1 | AUC (≤30 d) |
|---|---|---|---|---|---|
| 350 × 31 | 85,400 | 2.17 MB | 0.313 | 0.287 | 0.674 |
| 200 × 31 | 48,800 | 1.24 MB | 0.323 | 0.289 | 0.681 |
| 150 × 15 | 17,400 | 442 KB | 0.328 | 0.286 | 0.689 |
| **100 × 15 (shipped)** | **11,600** | **277 KB (66 KB gzip)** | **0.327** | **0.283** | **0.690** |
| 80 × 15 | 9,280 | 236 KB | 0.328 | 0.283 | 0.690 |

Smaller trees are both cheaper and more accurate here. The shipped export reproduces scikit-learn's
raw margins to **7.3e-06** on held-out rows; the traversal costs ~0.24 ms per animal for all four
hazards in Python, and JavaScript on the same node count is faster. ONNX Runtime Web is only needed
if a learned image embedding is added later.

### Verified in a browser, not assumed

`web/tests/selftest.html` runs the whole chain in the page — tree traversal against the notebook's
margins, featurisation for every preset, calibrated probability, class probabilities and expected
days — and reports 26 checks passing with max |Δ| 5e-7. `docs/screenshots/selftest.png` is that page.

End-to-end QA was run in headless Chromium at 1440 px and 390 px (2026-12-16): **0 console errors**,
no horizontal overflow on the phone viewport, four presets rendering distinct scores (14 / 56 / 28 /
78 out of 100), the fix list recomputing on every edit (adding three photos to the no-photo cat:
+13.2 pp, ≈25 days sooner), the donation and sponsor-match arithmetic, the poster download, and the
engagement filter rejecting a 12-share bot batch while crediting the human share.

## 3. Cost per 1,000 users

| item | value |
|---|---|
| first load | ≈400 KB raw / ≈180 KB gzipped (HTML+CSS+JS ≈120 KB, model 250–277 KB) |
| 1,000 MAU × 4 views | ≈1.6 GB/month |
| hosting | $0 — Cloudflare Pages free tier (unlimited bandwidth) or GitHub Pages (100 GB/month) |
| inference | $0 — client CPU, no server call, no key |
| optional ledger | $0 — Workers/KV free tiers (100k requests/day) |
| **cost per 1,000 active users** | **$0.00** |

## 4. Fundraising math (assumption, not observation)

Per 1,000 fundraising-page visitors, average gift RM15–25 (≈$3.3–5.5):

| scenario | conversion | raised (RM) | ≈USD | cost | cost / raised |
|---|---|---|---|---|---|
| conservative | 0.3% | 45 | $10 | $0 | 0% |
| base | 1.0% | 200 | $44 | $0 | 0% |
| strong | 2.5% | 625 | $139 | $0 | 0% |

These conversion rates are external charity benchmarks, **not** measured on PetFinder data. For
scale: PetFinder.my lists 230,000 animals and has produced 89,000 adoptions; a shelter with 10,000
monthly visits lands near RM2,000/month of additional giving under the base scenario.

## 5. Abuse resistance

Only engagements that pass a signed-token + per-session limit check and look human (dwell time,
pointer movement) are credited toward sponsor matching. The demo shows the two rule layers and
labels the behavioural part as a demo; the classifier that would replace it is trained on
**synthetic** logs and is disclosed as such in the Writeup rather than hidden.

## 6. Known limitations

1. Model quality is moderate (QWK 0.33, AUC 0.69). It is presented as guidance with bands, never as
   a gate that would hide an animal from donors.
2. Same-day adoptions are effectively unpredictable (class-0 F1 ≈ 0.00); the top band says
   "likely fast", not a number.
3. Counterfactual lifts are means over a held-out fold; the page recomputes them per animal, and the
   copy says individual listings move more or less. A field can even come out **negative** for one
   animal — the page then hides it instead of asking for it.
4. Conversion and average-gift figures are external benchmarks, and the payment step is simulated.
5. No image-quality branch yet: classical photo statistics showed no usable signal (|ρ| ≤ 0.11,
   n = 296 pets, classes 0–1), so the photo slot only counts photos. A learned embedding is next.
6. The preset descriptions are written from scratch: the competition forbids redistributing the
   dataset, so no listing text or PetID ships in the product. Preset field values and benchmarks
   come from the training data.
7. The live demo must stay online through judging; it is static and free, but the account and
   domain must remain active. **It is not deployed yet.**

## 7. Reproduction and running

```bash
cd web && python3 -m http.server 8000      # app at :8000, parity test at :8000/tests/selftest.html
python3 -m nbconvert --to notebook --execute notebooks/furfund_v1_reproduce.ipynb --output-dir /tmp
```

Scripts 01–05 regenerate the numbers quoted here; the notebook regenerates the shipped artefacts.
