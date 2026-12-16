#!/usr/bin/env python3
"""04 — Export the shipped model to compact JSON for in-browser inference.

The product runs entirely client-side. Four cumulative-hazard HistGB models are serialised as
one flat node array per boosting tree, and evaluated by plain JavaScript (see web/model.js):

    model = { base: float, trees: [ [ [feature, threshold, left, right, value], ... ], ... ] }

Node indices are local to their tree; leaf nodes carry left = right = -1 and prediction adds the
leaf's value to the model baseline. This script also writes a parity fixture and reports the
exact download size.
"""
import json
import os
import subprocess

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

BASE = "data/raw/petfinder-ai-fur-prediction" if False else "data/raw/petfinder-adoption-prediction"
tr = pd.read_csv(f"{BASE}/train/train.csv")

exec(open("scripts/02_model.py").read().split("# ---------------- baseline 1")[0])

FEATURES = [c for c in X.columns if c not in ("rescuer_pets", "rescuer_pets_log")]
Xm = X[FEATURES].copy()
for c in CAT_COLS:
    if c in Xm:
        Xm[c] = Xm[c].astype("category").cat.codes
Xm = Xm.astype(float)
y = tr.AdoptionSpeed.values

MAX_ITER, LEAVES = 100, 15  # chosen by scripts/05_size_sweep.py: no accuracy loss, 87 KB gzipped

models = []
for k in range(4):
    yk = (y > k).astype(int)
    m = HistGradientBoostingClassifier(
        max_iter=MAX_ITER, learning_rate=0.06, max_leaf_nodes=LEAVES, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, random_state=42)
    m.fit(Xm, yk)
    trees = []
    for stage in m._predictors:
        nodes = []
        for n in stage[0].nodes:
            leaf = bool(n["is_leaf"])
            nodes.append([
                int(n["feature_idx"]),
                None if leaf else round(float(n["num_threshold"]), 6),
                -1 if leaf else int(n["left"]),
                -1 if leaf else int(n["right"]),
                round(float(n["value"]), 6),
            ])
        trees.append(nodes)
    models.append({"base": round(float(m._baseline_prediction.ravel()[0]), 6), "trees": trees})

payload = {
    "features": FEATURES,
    "cat_features": [c for c in CAT_COLS if c in FEATURES],
    "classes": [0, 1, 2, 3, 4],
    "hazard_models": models,   # P(y > k) for k = 0..3
    "notes": "HistGradientBoostingClassifier, cumulative-hazard ordinal model, cold-start features",
}
os.makedirs("web", exist_ok=True)
with open("web/model.json", "w") as f:
    json.dump(payload, f, separators=(",", ":"))
size = os.path.getsize("web/model.json")
gzip_size = len(subprocess.run(["gzip", "-c", "web/model.json"], capture_output=True).stdout)


def margin(model, row):
    v = model["base"]
    for tree in model["trees"]:
        i = 0
        while True:
            f, thr, left, right, val = tree[i]
            if left == -1:
                v += val
                break
            i = left if row[f] <= thr else right
    return v


rng = np.random.default_rng(0)
idx = rng.choice(len(Xm), 25, replace=False)
sample = Xm.iloc[idx].values.tolist()
expected = [[margin(hm, r) for hm in models] for r in sample]
with open("web/parity_sample.json", "w") as f:
    json.dump({"rows": sample, "expected_raw_hazards": expected}, f)

total_nodes = sum(len(t) for hm in models for t in hm["trees"])
print(json.dumps({
    "features": len(FEATURES),
    "trees_per_model": len(models[0]["trees"]),
    "total_nodes": int(total_nodes),
    "json_bytes": size,
    "json_kb": round(size / 1024, 1),
    "gzip_kb": round(gzip_size / 1024, 1),
}, indent=1))
