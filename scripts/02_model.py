#!/usr/bin/env python3
"""02 — Honest baseline + gradient-boosted ordinal model for adoption speed.

Design decisions
- Target AdoptionSpeed is ordinal (0 = adopted same day ... 4 = not adopted after 100 days),
  so we model the four cumulative hazards P(y > k) and read them as a survival-style
  "speed profile". We also report the plain 5-class multiclass model for comparison.
- Cross-validation is grouped by RescuerID: 5,595 rescuers post multiple pets, and the same
  rescuer's pets share photo style, location and text style, so a random split leaks.
- No rescuer target statistics, no test-set peeking: features are derived only from fields
  available for a newly posted pet (the same fields the live product receives from a rescuer).
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, brier_score_loss,
                             cohen_kappa_score, confusion_matrix)
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder

RNG = 42
BASE = "data/raw/petfinder-adoption-prediction"
tr = pd.read_csv(f"{BASE}/train/train.csv")
te = pd.read_csv(f"{BASE}/test/test.csv")
breed = pd.read_csv(f"{BASE}/breed_labels.csv")

breed_type = dict(zip(breed.BreedID, breed.Type))


def featurize(df, all_df):
    x = pd.DataFrame(index=df.index)
    x["type"] = df.Type
    x["age_log"] = np.log1p(df.Age)
    x["age_missing_or_zero"] = (df.Age <= 0).astype(int)
    x["age_bin"] = pd.cut(df.Age, [-1, 2, 6, 12, 24, 60, 1000], labels=False).fillna(0).astype(int)
    x["breed1"] = df.Breed1
    x["breed2"] = df.Breed2
    x["is_mixed"] = (df.Breed2 > 0).astype(int)
    x["purebred_flag"] = df.Breed1.map(lambda b: int(breed_type.get(b, 1) == 1))
    x["gender"] = df.Gender
    for c in ["Color1", "Color2", "Color3"]:
        x[c.lower()] = df[c]
    x["n_colors"] = (df[["Color1", "Color2", "Color3"]] > 0).sum(axis=1)
    for c in ["MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized", "Health"]:
        x[c.lower()] = df[c]
    x["unknown_health_fields"] = sum((df[c] == 3).astype(int) for c in ["Vaccinated", "Dewormed", "Sterilized"])
    x["quantity"] = df.Quantity
    x["fee"] = df.Fee
    x["is_free"] = (df.Fee == 0).astype(int)
    x["fee_band"] = pd.cut(df.Fee, [-1, 0, 50, 100, 200, 100000], labels=False).fillna(0).astype(int)
    x["state"] = df.State
    x["video_amt"] = df.VideoAmt
    x["has_video"] = (df.VideoAmt > 0).astype(int)
    x["photo_amt"] = df.PhotoAmt.fillna(0)
    x["photo_log"] = np.log1p(df.PhotoAmt.fillna(0))
    x["no_photo"] = (df.PhotoAmt.fillna(0) == 0).astype(int)
    x["photo_many"] = (df.PhotoAmt.fillna(0) >= 8).astype(int)

    desc = df.Description.fillna("")
    x["desc_words"] = desc.str.split().apply(len)
    x["desc_chars"] = desc.str.len()
    x["desc_short"] = (x["desc_words"] < 20).astype(int)
    x["desc_has_number"] = desc.str.contains(r"\d").astype(int)
    x["desc_has_contact"] = desc.str.contains(r"01\d[\-\s]?\d{3,4}[\-\s]?\d{4}", regex=True).astype(int)
    x["desc_malay"] = desc.str.contains(r"\b(dan|yang|untuk|kucing|anjing|kami|ini)\b", case=False, regex=True).astype(int)
    x["desc_exclaim"] = desc.str.count("!").clip(0, 5)
    x["name_present"] = df.Name.notna().astype(int)
    x["name_len"] = df.Name.fillna("").str.len()

    # Rescuer portfolio size: how many pets this rescuer posts in total (train+test), no target info
    rc = all_df.RescuerID.value_counts()
    x["rescuer_pets"] = df.RescuerID.map(rc).astype(float)
    x["rescuer_pets_log"] = np.log1p(x["rescuer_pets"])
    return x


all_df = pd.concat([tr[["RescuerID"]], te[["RescuerID"]]])
X = featurize(tr, all_df)
y = tr.AdoptionSpeed.values

CAT_COLS = ["type", "breed1", "gender", "color1", "color2", "color3", "maturitysize", "furLength".lower(),
            "vaccinated", "dewormed", "sterilized", "health", "state"]
CAT_COLS = [c for c in X.columns if c in CAT_COLS]
NUM_COLS = [c for c in X.columns if c not in CAT_COLS]

results = {"n_features": int(X.shape[1]), "cat_features": CAT_COLS, "num_features": NUM_COLS}

gkf = GroupKFold(n_splits=5)
groups = tr.RescuerID.values

# ---------------- baseline 1: majority class ----------------
maj = pd.Series(y).mode()[0]
results["baseline_majority"] = {
    "class": int(maj),
    "macro_f1": round(f1_score(y, np.full_like(y, maj), average="macro"), 4),
    "accuracy": round(accuracy_score(y, np.full_like(y, maj)), 4),
    "qwk": round(cohen_kappa_score(y, np.full_like(y, maj), weights="quadratic"), 4),
}

# ---------------- baseline 2: multinomial logistic on 6 obvious fields ----------------
simple = ["age_log", "photo_log", "is_free", "vaccinated", "sterilized", "desc_words", "type"]
oof_lr = np.zeros((len(y), 5))
for trn, val in gkf.split(X, y, groups):
    lr = LogisticRegression(max_iter=2000)
    Xtr = X.iloc[trn][simple].astype(float).values
    Xva = X.iloc[val][simple].astype(float).values
    lr.fit((Xtr - Xtr.mean(0)) / (Xtr.std(0) + 1e-9), y[trn])
    oof_lr[val] = lr.predict_proba((Xva - Xtr.mean(0)) / (Xtr.std(0) + 1e-9))
results["baseline_logistic"] = {
    "macro_f1": round(f1_score(y, oof_lr.argmax(1), average="macro"), 4),
    "accuracy": round(accuracy_score(y, oof_lr.argmax(1)), 4),
    "qwk": round(cohen_kappa_score(y, oof_lr.argmax(1), weights="quadratic"), 4),
    "auc_adopted_30d": round(roc_auc_score((y <= 2).astype(int), oof_lr[:, :3].sum(1)), 4),
}

# ---------------- model A: multiclass HistGB ----------------
def fit_predict_hgb(Xtr, ytr, Xva, cat_idx):
    m = HistGradientBoostingClassifier(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=False, categorical_features=cat_idx, random_state=RNG)
    m.fit(Xtr, ytr)
    return m


def to_matrix(df, cat_cols):
    Xc = df.copy()
    enc = None
    return Xc


# encode categoricals as integer codes consistent across folds
cat_idx = [X.columns.get_loc(c) for c in CAT_COLS]
Xm = X.copy()
for c in CAT_COLS:
    Xm[c] = Xm[c].astype("category").cat.codes
Xm = Xm.astype(float)

t0 = time.time()
oof_mc = np.zeros((len(y), 5))
fold_f1 = []
for k, (trn, val) in enumerate(gkf.split(Xm, y, groups)):
    m = fit_predict_hgb(Xm.iloc[trn], y[trn], Xm.iloc[val], cat_idx)
    p = m.predict_proba(Xm.iloc[val])
    oof_mc[val] = p
    fold_f1.append(round(f1_score(y[val], p.argmax(1), average="macro"), 4))
results["model_multiclass_hgb"] = {
    "fold_macro_f1": fold_f1,
    "macro_f1": round(f1_score(y, oof_mc.argmax(1), average="macro"), 4),
    "accuracy": round(accuracy_score(y, oof_mc.argmax(1)), 4),
    "qwk": round(cohen_kappa_score(y, oof_mc.argmax(1), weights="quadratic"), 4),
    "auc_adopted_30d": round(roc_auc_score((y <= 2).astype(int), oof_mc[:, :3].sum(1)), 4),
    "fit_seconds": round(time.time() - t0, 1),
}
cm = confusion_matrix(y, oof_mc.argmax(1))
results["model_multiclass_hgb"]["confusion"] = cm.tolist()
per_class = f1_score(y, oof_mc.argmax(1), average=None)
results["model_multiclass_hgb"]["per_class_f1"] = [round(float(v), 4) for v in per_class]

# ---------------- model B: ordinal cumulative hazards ----------------
t0 = time.time()
oof_ord = np.zeros((len(y), 5))
acc_probs = np.zeros((len(y), 4))  # P(y > k)
for trn, val in gkf.split(Xm, y, groups):
    cum = np.zeros((len(val), 4))
    for k in range(4):
        yk = (y[trn] > k).astype(int)
        mk = HistGradientBoostingClassifier(
            max_iter=350, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, categorical_features=cat_idx, random_state=RNG)
        mk.fit(Xm.iloc[trn], yk)
        cum[:, k] = mk.predict_proba(Xm.iloc[val])[:, 1]
    # enforce monotonic non-increasing hazards
    for k in range(1, 4):
        cum[:, k] = np.minimum(cum[:, k], cum[:, k - 1])
    acc_probs[val] = cum
    p0 = 1 - cum[:, 0]
    p1 = cum[:, 0] - cum[:, 1]
    p2 = cum[:, 1] - cum[:, 2]
    p3 = cum[:, 2] - cum[:, 3]
    p4 = cum[:, 3]
    oof_ord[val] = np.clip(np.vstack([p0, p1, p2, p3, p4]).T, 0, 1)

results["model_ordinal_hgb"] = {
    "macro_f1": round(f1_score(y, oof_ord.argmax(1), average="macro"), 4),
    "accuracy": round(accuracy_score(y, oof_ord.argmax(1)), 4),
    "qwk": round(cohen_kappa_score(y, oof_ord.argmax(1), weights="quadratic"), 4),
    "auc_adopted_30d": round(roc_auc_score((y <= 2).astype(int), 1 - acc_probs[:, 2]), 4),
    "brier_adopted_30d": round(brier_score_loss((y <= 2).astype(int), 1 - acc_probs[:, 2]), 4),
    "fit_seconds": round(time.time() - t0, 1),
    "mean_expected_speed": round(float((oof_ord * np.arange(5)).sum(1).mean()), 3),
}

# calibration deciles for the adopted-within-30-days score
p30 = 1 - acc_probs[:, 2]
qt = pd.qcut(p30, 10, duplicates="drop")
cal = pd.DataFrame({"p": p30, "y": (y <= 2).astype(int), "bin": qt}).groupby("bin", observed=True).agg(
    n=("y", "size"), predicted=("p", "mean"), actual=("y", "mean"))
results["calibration_30d"] = [{"predicted": round(float(r.predicted), 3), "actual": round(float(r.actual), 3), "n": int(r.n)} for r in cal.itertuples()]

# ---------------- permutation importance (single grouped split) ----------------
trn, val = next(iter(gkf.split(Xm, y, groups)))
mref = fit_predict_hgb(Xm.iloc[trn], y[trn], Xm.iloc[val], cat_idx)
base_f1 = f1_score(y[val], mref.predict_proba(Xm.iloc[val]).argmax(1), average="macro")
rng = np.random.default_rng(RNG)
imp = {}
for c in Xm.columns:
    Xp = Xm.iloc[val].copy()
    Xp[c] = rng.permutation(Xp[c].values)
    imp[c] = round(float(base_f1 - f1_score(y[val], mref.predict_proba(Xp).argmax(1), average="macro")), 5)
results["permutation_importance_macro_f1"] = dict(sorted(imp.items(), key=lambda kv: kv[1], reverse=True))

# ---------------- counterfactual "profile lift" on the same model ----------------
valX = Xm.iloc[val].copy()
p_base = mref.predict_proba(valX)[:, :3].sum(1)   # P(adopted within 30 days)


def lift(col_changes):
    Xc = valX.copy()
    for c, v in col_changes.items():
        Xc[c] = v
    return float((mref.predict_proba(Xc)[:, :3].sum(1) - p_base).mean())


photo_code_by_value = Xm.groupby(X.photo_amt)["photo_amt"].first()
results["profile_lift"] = {
    "add_photos_to_3_if_fewer": round(lift({"photo_amt": np.maximum(valX.photo_amt.values, 3),
                                           "photo_log": np.log1p(np.maximum(valX.photo_amt.values, 3))}), 4),
    "vaccinate_unknown_or_no": round(lift({"vaccinated": np.where(valX.vaccinated.values != Xm.vaccinated.mode()[0], Xm.vaccinated.mode()[0], valX.vaccinated.values)}), 4),
    "set_fee_zero": round(lift({"fee": 0.0, "is_free": 1.0, "fee_band": 0.0}), 4),
    "description_to_60_words": round(lift({"desc_words": np.maximum(valX.desc_words.values, 60), "desc_short": 0.0}), 4),
    "add_video": round(lift({"video_amt": 1.0, "has_video": 1.0}), 4),
    "base_mean_p_adopted_30d": round(float(p_base.mean()), 4),
}

# ---------------- error analysis ----------------
val_df = tr.iloc[val][["PetID", "Type", "Age", "PhotoAmt", "AdoptionSpeed"]].copy()
val_df["pred"] = mref.predict_proba(valX).argmax(1)
val_df["p30"] = p_base
conf = val_df[(val_df.AdoptionSpeed <= 2) & (val_df.pred >= 3)]
results["error_analysis"] = {
    "val_n": int(len(val_df)),
    "false_slow_rate": round(float(len(conf) / max(1, ((val_df.AdoptionSpeed <= 2).sum()))), 4),
    "false_slow_median_photos": float(conf.PhotoAmt.median()) if len(conf) else None,
    "hard_class_0_to_4_share": round(float(((val_df.AdoptionSpeed == 0) & (val_df.pred >= 2)).mean() / max(1e-9, (val_df.AdoptionSpeed == 0).mean())), 4),
}

with open("data/model_results.json", "w") as f:
    json.dump(results, f, indent=1, ensure_ascii=False)

print(json.dumps({k: v for k, v in results.items() if k != "permutation_importance_macro_f1"}, indent=1, ensure_ascii=False)[:4000])
print("\nTOP IMPORTANCE")
for k, v in list(results["permutation_importance_macro_f1"].items())[:12]:
    print(f"  {k:22s} {v:+.5f}")
