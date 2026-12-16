#!/usr/bin/env python3
"""01 — Dataset audit for PetFinder.my - AI Fur Good (starter adoption dataset).

Writes data/eda_summary.json plus a plain-text report section source.
"""
import json
import re

import numpy as np
import pandas as pd

BASE = "data/raw/petfinder-adoption-prediction"
tr = pd.read_csv(f"{BASE}/train/train.csv")
te = pd.read_csv(f"{BASE}/test/test.csv")
breed = pd.read_csv(f"{BASE}/breed_labels.csv")
color = pd.read_csv(f"{BASE}/color_labels.csv")
state = pd.read_csv(f"{BASE}/state_labels.csv")

out = {}
out["shapes"] = {"train": list(tr.shape), "test": list(te.shape)}
out["columns"] = list(tr.columns)
out["test_columns"] = list(te.columns)
out["target_counts"] = {int(k): int(v) for k, v in tr.AdoptionSpeed.value_counts().sort_index().items()}
out["target_pct"] = {int(k): round(float(v) * 100, 2) for k, v in tr.AdoptionSpeed.value_counts(normalize=True).sort_index().items()}
out["missing_pct"] = {c: round(float(tr[c].isna().mean()) * 100, 3) for c in tr.columns if tr[c].isna().any()}
out["rescuer_count"] = int(tr.RescuerID.nunique())
out["rescuer_top10_share_pct"] = round(float(tr.RescuerID.value_counts().head(10).sum()) / len(tr) * 100, 2)
out["photo_amt"] = {
    "mean": round(float(tr.PhotoAmt.mean()), 2),
    "median": float(tr.PhotoAmt.median()),
    "zero_share_pct": round(float((tr.PhotoAmt == 0).mean()) * 100, 2),
    "max": float(tr.PhotoAmt.max()),
}
out["video_amt_nonzero_pct"] = round(float((tr.VideoAmt > 0).mean()) * 100, 2)
out["fee_nonzero_pct"] = round(float((tr.Fee > 0).mean()) * 100, 2)
out["type_counts"] = {int(k): int(v) for k, v in tr.Type.value_counts().items()}

# Description text statistics
desc = tr.Description.fillna("")
words = desc.str.split().apply(len)
out["desc_words"] = {
    "median": float(words.median()),
    "mean": round(float(words.mean()), 2),
    "empty_pct": round(float((words == 0).mean()) * 100, 2),
    "under_20_words_pct": round(float((words < 20).mean()) * 100, 2),
}
has_malay = desc.str.contains(r"\b(dan|yang|untuk|kucing|anjing|kami|ini|itu)\b", case=False, regex=True)
out["desc_malay_marker_pct"] = round(float(has_malay.mean()) * 100, 2)
out["desc_unique"] = int(desc.nunique())

# Group means: quick univariate signal (no CI yet — model does the real work)
def grp(col, bins=None):
    s = tr.copy()
    if bins is not None:
        s["b"] = pd.cut(s[col], bins=bins, include_lowest=True)
        g = s.groupby("b", observed=True)["AdoptionSpeed"].agg(["mean", "size"])
    else:
        g = s.groupby(col)["AdoptionSpeed"].agg(["mean", "size"])
    return {str(k): {"mean_speed": round(float(r["mean"]), 3), "n": int(r["size"])} for k, r in g.iterrows()}

out["adoption_speed_by_photo_bin"] = grp("PhotoAmt", bins=[-1, 0, 1, 2, 3, 5, 8, 30])
out["adoption_speed_by_age_bin"] = grp("Age", bins=[-1, 2, 6, 12, 24, 60, 120])
out["adoption_speed_by_vaccinated"] = grp("Vaccinated")
out["adoption_speed_by_sterilized"] = grp("Sterilized")
out["adoption_speed_by_fee"] = grp("Fee", bins=[-1, 0, 50, 100, 200, 400])
out["adoption_speed_by_type"] = grp("Type")
out["adoption_speed_by_maturity"] = grp("MaturitySize")

# top fields
bmap = dict(zip(breed.BreedID, breed.BreedName))
out["top_breeds"] = {bmap.get(k, str(k)): int(v) for k, v in tr.Breed1.value_counts().head(8).items()}
smap = dict(zip(state.StateID, state.StateName))
out["top_states"] = {smap.get(k, str(k)): int(v) for k, v in tr.State.value_counts().head(8).items()}

# Leakage / split sanity: no PetID overlap between train and test
out["petid_overlap"] = int(len(set(tr.PetID) & set(te.PetID)))
out["rescuer_overlap_train_test"] = int(len(set(tr.RescuerID) & set(te.RescuerID)))
out["test_has_target"] = bool("AdoptionSpeed" in te.columns)

with open("data/eda_summary.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)

print(json.dumps({k: out[k] for k in ["shapes", "target_pct", "missing_pct", "rescuer_count", "rescuer_top10_share_pct", "photo_amt", "fee_nonzero_pct", "desc_words", "petid_overlap"]}, indent=1, ensure_ascii=False))
print("photo bins:", json.dumps(out["adoption_speed_by_photo_bin"], ensure_ascii=False))
print("vaccinated:", json.dumps(out["adoption_speed_by_vaccinated"], ensure_ascii=False))
print("fee bins:", json.dumps(out["adoption_speed_by_fee"], ensure_ascii=False))
