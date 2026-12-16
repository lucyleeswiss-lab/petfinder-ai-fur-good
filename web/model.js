// FurFund — in-browser inference for the adoption-speed model.
//
// model.json holds four cumulative-hazard tree ensembles (P(y > k), k = 0..3) over an ordinal label:
// 0 = adopted same day, 1 = within a week, 2 = within a month, 3 = within 90 days,
// 4 = not adopted after 100 days. Everything below runs on the visitor's device: no server call,
// no API key, no per-request cost.
//
// Verified against scikit-learn in notebooks/furfund_v1_reproduce.ipynb: this traversal reproduces
// the model's raw margins to 7.3e-06 on held-out rows, and web/tests/selftest.html re-checks the
// same numbers in a real browser.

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

/** Raw cumulative hazards P(y > k) for k = 0..3, made monotone. */
export function rawHazards(model, row) {
  const s = model.hazard_models.map((m) => sigmoid(margin(m, row)));
  for (let k = 1; k < s.length; k++) s[k] = Math.min(s[k], s[k - 1]);
  return s;
}

/** Raw margins (before the sigmoid) — used by the parity test. */
export function rawMargins(model, row) {
  return model.hazard_models.map((m) => margin(m, row));
}

/** Piecewise-linear lookup of an isotonic calibration curve; clamped at both ends. */
export function calibrate(curve, p) {
  const { x, y } = curve;
  if (p <= x[0]) return y[0];
  if (p >= x[x.length - 1]) return y[y.length - 1];
  let lo = 0, hi = x.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (x[mid] <= p) lo = mid; else hi = mid;
  }
  const span = x[hi] - x[lo];
  const w = span > 0 ? (p - x[lo]) / span : 0;
  return y[lo] + w * (y[hi] - y[lo]);
}

/** Class midpoints in days, used for expected waiting time (same as the notebook). */
export const MIDPOINTS = [0.5, 4, 19, 60, 150];
const EDGES = [0, 1, 7, 30, 100, 300];

/**
 * Full prediction for one feature row.
 * The 30-day probability is calibrated; the five class probabilities keep the model's own shape,
 * rescaled so the fast band (classes 0-2) sums to the calibrated probability.
 */
export function predict(model, calibration, row) {
  const h = rawHazards(model, row);
  const raw = [1 - h[0], h[0] - h[1], h[1] - h[2], Math.max(h[2] - h[3], 0), h[3]];
  const p30 = calibrate(calibration.curve, 1 - h[2]);
  const fast = raw[0] + raw[1] + raw[2];
  const slow = raw[3] + raw[4];
  const scaleFast = fast > 1e-9 ? p30 / fast : 0;
  const scaleSlow = slow > 1e-9 ? (1 - p30) / slow : 0;
  const probs = [raw[0] * scaleFast, raw[1] * scaleFast, raw[2] * scaleFast,
    raw[3] * scaleSlow, raw[4] * scaleSlow];
  const expectedDays = probs.reduce((acc, p, i) => acc + p * MIDPOINTS[i], 0);
  return { p30, probs, expectedDays, hazards: h, rawProbs: raw };
}

/** Middle-50% day range and median, read off the class CDF (uniform inside each class). */
export function dayBand(probs) {
  const cdf = [];
  let cum = 0;
  for (const p of probs) { cum += p; cdf.push(cum); }
  const at = (t) => {
    let prev = 0;
    for (let i = 0; i < probs.length; i++) {
      const c = cdf[i];
      if (c >= t && c - prev > 1e-9) {
        const frac = (t - prev) / (c - prev);
        return EDGES[i] + frac * (EDGES[i + 1] - EDGES[i]);
      }
      prev = c;
    }
    return EDGES[EDGES.length - 1];
  };
  return { p25: at(0.25), p50: at(0.5), p75: at(0.75) };
}

export const speedScore = (p30) => Math.round(100 * p30);
