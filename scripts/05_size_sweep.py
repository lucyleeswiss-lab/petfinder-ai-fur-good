#!/usr/bin/env python3
"""05 — Size/accuracy trade-off for the client-side model.

The browser ships the trees as JSON, so model size is a product constraint: fewer boosting
iterations and smaller trees shrink the download but cost accuracy. This script sweeps the two
knobs with the same grouped CV as 02_model.py and records, per configuration, the out-of-fold
QWK / AUC(<=30 d) and the exact JSON size the browser would download.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

BASE = "data/raw/petfinder-adoption-prediction"
tr = pd.read_csv(f"{BASE}/train/train.csv")
exec(open("scripts/02_model.py").read().split("# ---------------- baseline 1")[0])

FEATURES = [c for c in X.columns if c not in ("rescuer_pets", "rescuer_pets_log")]
Xm = X[FEATURES].copy()
for c in CAT_COLS:
    if c in Xm:
        Xm[c] = Xm[c].astype("category").cat.codes
Xm = Xm.astype(float)
y = tr.AdoptionSpeed.values
groups = tr.RescuerID.values
gkf = GroupKFold(n_splits=5)


def run(max_iter, leaves):
    cum = np.zeros((len(y), 4))
    for trn, val in gkf.split(Xm, y, groups):
        c = np.zeros((len(val), 4))
        for k in range(4):
            yk = (y[trn] > k).astype(int)
            m = HistGradientBoostingClassifier(
                max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=leaves, min_samples_leaf=40,
                l2_regularization=1.0, early_stopping=False, random_state=42)
            m.fit(Xm.iloc[trn], yk)
            c[:, k] = m.predict_proba(Xm.iloc[val])[:, 1]
        for k in range(1, 4):
            c[:, k] = np.minimum(c[:, k], c[:, k - 1])
        cum[val] = c
    probs = np.clip(np.vstack([1 - cum[:, 0], cum[:, 0] - cum[:, 1], cum[:, 1] - cum[:, 2],
                               cum[:, 2] - cum[:, 3], cum[:, 3]]).T, 0, 1)
    qwk = cohen_kappa_score(y, probs.argmax(1), weights="quadratic")
    auc = roc_auc_score((y <= 2).astype(int), 1 - cum[:, 2])
    f1 = f1_score(y, probs.argmax(1), average="macro")

    # exact size of the exported JSON for this configuration (fit on the full data)
    nodes = 0
    for k in range(4):
        yk = (y > k).astype(int)
        m = HistGradientBoostingClassifier(
            max_iter=max_iter, learning_rate=0.06, max_leaf_nodes=leaves, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=42).fit(Xm, yk)
        nodes += sum(len(st[0].nodes) for st in m._predictors)
    # ~26 bytes per node in the compact array form used by scripts/04_export_model.py
    return {"max_iter": max_iter, "leaves": leaves, "nodes": int(nodes),
            "qwk": round(float(qwk), 4), "macro_f1": round(float(f1), 4),
            "auc_30d": round(float(auc), 4),
            "json_kb_est": round(nodes * 26 / 1024, 0)}


out = []
for it, lv in [(350, 31), (200, 31), (150, 15), (100, 15), (80, 15)]:
    r = run(it, lv)
    out.append(r)
    print(json.dumps(r), flush=True)

json.dump(out, open("data/model_size_sweep.json", "w"), indent=1)
