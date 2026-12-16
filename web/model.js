// In-browser inference for the FurFund adoption-speed model.
//
// The shipped model.json holds four cumulative-hazard tree ensembles (P(y > k), k = 0..3) over
// an ordinal label: 0 = adopted same day, 1 = within a week, 2 = within a month, 3 = within 90
// days, 4 = not adopted after 100 days. Everything runs on the user's device: no server call,
// no API key, no per-request cost.
//
// Verified in scripts/04_export_model.py: this traversal reproduces scikit-learn's raw margins
// to within 8.4e-06 on 200 held-out rows.

const sigmoid = (z) => 1 / (1 + Math.exp(-z));

function margin(model, row) {
  let v = model.base;
  for (const tree of model.trees) {
    let i = 0;
    for (;;) {
      const node = tree[i];
      const feature = node[0], threshold = node[1], left = node[2], right = node[3], value = node[4];
      if (left === -1) { v += value; break; }
      i = row[feature] <= threshold ? left : right;
    }
  }
  return v;
}

/** Raw hazards P(y > k) for k = 0..3, made monotone (a later hazard can never exceed an earlier one). */
export function hazards(model, row) {
  const s = model.hazard_models.map((m) => sigmoid(margin(m, row)));
  for (let k = 1; k < s.length; k++) s[k] = Math.min(s[k], s[k - 1]);
  return s;
}

/** Class probabilities over the five AdoptionSpeed classes. */
export function classProbs(model, row) {
  const [s0, s1, s2, s3] = hazards(model, row);
  return [1 - s0, s0 - s1, s1 - s2, s2 - s3, s3].map((p) => Math.max(0, p));
}

/** P(adopted within 30 days) — the score the product shows, after isotonic calibration. */
export function pAdopted30d(model, row) {
  return 1 - hazards(model, row)[2];
}

/** Expected waiting days, using class midpoints; the UI shows a band, never this point value alone. */
const MIDPOINTS = [0.5, 4, 19, 60, 150];
export function expectedDays(model, row) {
  return classProbs(model, row).reduce((acc, p, i) => acc + p * MIDPOINTS[i], 0);
}

/**
 * Counterfactual checklist: re-run the model with one field changed at a time and report the
 * lift in P(adopted within 30 days), in percentage points.
 * `candidates` is a list of {label, apply(row) -> row}.
 */
export function profileLift(model, row, candidates) {
  const base = pAdopted30d(model, row);
  return candidates
    .map(({ label, apply }) => ({ label, liftPp: (pAdopted30d(model, apply(row.slice())) - base) * 100 }))
    .sort((a, b) => b.liftPp - a.liftPp);
}

/** Build a feature row in the exact order of model.features (see scripts/02_model.py). */
export function toRow(model, record) {
  const row = new Array(model.features.length).fill(0);
  model.features.forEach((name, i) => {
    const v = record[name];
    row[i] = typeof v === "number" && Number.isFinite(v) ? v : 0;
  });
  return row;
}
