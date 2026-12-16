#!/usr/bin/env python3
"""03 — Photo pilot: do measurable photo-quality signals relate to adoption speed?

Downloads a stratified sample of training photos (up to 2 per pet, 250 pets per class
where available) and computes classical, license-free image statistics — no pretrained
weights needed, so the whole thing runs offline and costs nothing.

Features per photo: width/height, aspect, brightness, contrast, sharpness (variance of
Laplacian), colourfulness (Hasler-Süsstrunk), saturation, edge density, file size.
Pet-level: best/mean values across its photos, and whether photo #1 differs from the rest
(the cover-photo question the product asks: "which photo should lead?").
"""
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from kaggle.api.kaggle_api_extended import KaggleApi

RNG = 42
BASE = "data/raw/petfinder-adoption-prediction"
IMG_DIR = "data/images"
tr = pd.read_csv(f"{BASE}/train/train.csv")

# stratified sample: 250 pets per AdoptionSpeed class, only pets with >=1 photo
pool = tr[tr.PhotoAmt >= 1]
parts = [g.sample(min(250, len(g)), random_state=RNG) for _, g in pool.groupby("AdoptionSpeed")]
sample = pd.concat(parts)[["PetID", "AdoptionSpeed", "PhotoAmt", "Age", "Type"]].reset_index(drop=True)
print("sampled pets:", len(sample))

api = KaggleApi()
api.authenticate()

os.makedirs(IMG_DIR, exist_ok=True)
todo = []
for r in sample.itertuples():
    for k in range(1, min(int(r.PhotoAmt), 2) + 1):
        p = f"{IMG_DIR}/{r.PetID}-{k}.jpg"
        if not os.path.exists(p):
            todo.append((r.PetID, k, p))
print("images to fetch:", len(todo))

t0 = time.time()
fail = 0
for i, (pid, k, p) in enumerate(todo):
    try:
        api.competition_download_file(
            "petfinder-ai-fur-good",
            f"petfinder-adoption-prediction/train_images/{pid}-{k}.jpg",
            path="data/tmp_img", force=True, quiet=True)
        src = f"data/tmp_img/petfinder-adoption-prediction/train_images/{pid}-{k}.jpg"
        if os.path.exists(src):
            os.replace(src, p)
    except Exception:
        fail += 1
    if i % 100 == 0:
        print(f"  {i}/{len(todo)}  {time.time() - t0:.0f}s  fail={fail}", flush=True)
print("fetched %d images (%d failed) in %.0fs" % (len(os.listdir(IMG_DIR)), fail, time.time() - t0))


def stats(path):
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        return None
    w, h = im.size
    arr = np.asarray(im.resize((160, 160)), dtype=np.float32) / 255.0
    gray = arr.mean(2)
    lap = np.asarray(Image.fromarray((gray * 255).astype(np.uint8)).filter(im.filter.FIND_EDGES)) if False else None
    # variance of Laplacian via simple convolution (no scipy dependency)
    k = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(gray, (3, 3))
    lapmap = (win * k).sum(axis=(2, 3))
    sharp = float(lapmap.var())
    rg = arr[:, :, 0] - arr[:, :, 1]
    yb = 0.5 * (arr[:, :, 0] + arr[:, :, 1]) - arr[:, :, 2]
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))
    mx = arr.max(2); mn = arr.min(2)
    sat = float(np.mean((mx - mn) / (mx + 1e-6)))
    gx = np.abs(np.diff(gray, axis=1)).mean(); gy = np.abs(np.diff(gray, axis=0)).mean()
    return dict(w=w, h=h, aspect=w / max(1, h), megapix=w * h / 1e6,
                brightness=float(gray.mean()), contrast=float(gray.std()),
                sharpness=sharp, colorfulness=colorfulness, saturation=sat,
                edge_density=float(gx + gy), filesize_kb=os.path.getsize(path) / 1024,
                dark_share=float((gray < 0.15).mean()), blown_share=float((gray > 0.95).mean()))


rows = []
for f in os.listdir(IMG_DIR):
    if not f.endswith(".jpg"):
        continue
    pid, k = f[:-4].rsplit("-", 1)
    s = stats(f"{IMG_DIR}/{f}")
    if s is None:
        continue
    s.update(PetID=pid, img_no=int(k))
    rows.append(s)
photos = pd.DataFrame(rows)
photos.to_csv("data/photo_features.csv", index=False)
print("photo rows:", photos.shape)

merged = photos.merge(sample, on="PetID", how="inner")
pet = merged.groupby("PetID").agg(
    AdoptionSpeed=("AdoptionSpeed", "first"), Type=("Type", "first"), Age=("Age", "first"),
    n_photos=("img_no", "count"),
    brightness_mean=("brightness", "mean"), brightness_max=("brightness", "max"),
    contrast_mean=("contrast", "mean"), contrast_max=("contrast", "max"),
    sharp_mean=("sharpness", "mean"), sharp_max=("sharpness", "max"),
    colorful_mean=("colorfulness", "mean"), colorful_max=("colorfulness", "max"),
    edge_mean=("edge_density", "mean"), megapix_mean=("megapix", "mean"),
    sat_mean=("saturation", "mean"), dark_mean=("dark_share", "mean"),
    file_kb_mean=("filesize_kb", "mean")).reset_index()

out = {"n_photos": int(len(photos)), "n_pets": int(len(pet)),
       "photo_stats_describe": {c: {"mean": round(float(photos[c].mean()), 3), "std": round(float(photos[c].std()), 3)} for c in
                                ["megapix", "brightness", "contrast", "sharpness", "colorfulness", "saturation", "edge_density", "filesize_kb"]}}

# rank correlation of pet-level photo features with adoption speed
from scipy.stats import spearmanr
corr = {}
for c in ["n_photos", "brightness_mean", "contrast_mean", "sharp_mean", "colorful_mean", "edge_mean", "megapix_mean", "sat_mean", "dark_mean", "file_kb_mean"]:
    rho, p = spearmanr(pet[c], pet.AdoptionSpeed)
    corr[c] = {"rho": round(float(rho), 4), "p": round(float(p), 5), "n": int(len(pet))}
out["spearman_photo_vs_adoption_speed"] = corr

# does a better cover photo (photo #1) beat the pet's other photos?
first = photos[photos.img_no == 1].set_index("PetID")
out["cover_vs_rest"] = {}
if (photos.img_no == 2).any():
    for c in ["sharpness", "brightness", "contrast", "colorfulness"]:
        a = first[c]; b = photos[photos.img_no == 2].set_index("PetID")[c]
        idx = a.index.intersection(b.index)
        out["cover_vs_rest"][c] = {"mean_photo1": round(float(a.loc[idx].mean()), 4),
                                   "mean_photo2": round(float(b.loc[idx].mean()), 4),
                                   "n": int(len(idx))}

# class means of key photo features
out["by_adoption_speed"] = {int(k): {"n": int(len(g)),
                                     "brightness_mean": round(float(g.brightness_mean.mean()), 3),
                                     "contrast_mean": round(float(g.contrast_mean.mean()), 3),
                                     "sharp_mean": round(float(g.sharp_mean.mean()), 1),
                                     "colorful_mean": round(float(g.colorful_mean.mean()), 1),
                                     "file_kb_mean": round(float(g.file_kb_mean.mean()), 0)}
                            for k, g in pet.groupby("AdoptionSpeed")}

with open("data/photo_pilot.json", "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False)[:2500])
