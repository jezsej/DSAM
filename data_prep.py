#!/usr/bin/env python
"""
ABIDE Preprocessing for DSAM + Harmonisation Experiments (CC200)
===============================================================
1. Loads ABIDE PCP/CPAC CC200 ROI time series (T x 200, .1D files).
2. Z-scores each ROI time series (zero mean, unit variance).
3. Computes Pearson FC per subject.
4. Auto-sets the common T to the shortest kept run (after a min-length filter).
5. Saves DSAM-compatible blobs + harmonisation-ready FC.

Notes
-----
- Expects PCP/CPAC layout like: .../cpac/filt_noglobal/rois_cc200/**.1D
- Phenotype file must contain SUB_ID, DX_GROUP (1=ASD, 2=TC), SITE_ID, ADOS_SOCIAL.
"""

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from nilearn.connectome import ConnectivityMeasure
from tqdm import tqdm

# ----------------------------
# CONFIG
# ----------------------------
#self.root_path.joinpath("abide/cpac/filt_noglobal").rglob("*rois_cc200.1D")
ROOT_DIR = Path(os.path.abspath("dataset/abide"))
#OUT_DIR = ROOT_DIR.joinpath("abide/processed")
# ROOT_DIR   = Path("/fastdata/acq21js/abide/Outputs/")
DATA_DIR   = ROOT_DIR / "cpac/filt_noglobal/"   # <-- CC200 ROI time series live here
OUTPUT_DIR = ROOT_DIR.joinpath("blobs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_ROIS         = 200
MIN_TIMEPOINTS   = 120   # drop subjects shorter than this BEFORE choosing the common T
MIN_ROI_STD      = 1e-6  # drop subject if any ROI is ~constant before z-scoring

# ----------------------------
# HELPERS
# ----------------------------
def extract_sub_id(p: Path):
    """Return the first 5–7 digit number from path components (typical ABIDE SUB_ID)."""
    for tok in [p.name, *p.parts]:
        m = re.search(r"(\d{5,7})", tok)
        if m:
            return int(m.group(1))
    return None

def zscore(ts_2d: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score time series per ROI. ts_2d shape: [T, R]."""
    mu = ts_2d.mean(axis=0, keepdims=True)
    sd = ts_2d.std(axis=0, keepdims=True)
    return (ts_2d - mu) / (sd + eps)

# ----------------------------
# LOAD PHENOTYPIC DATA
# ----------------------------
pheno_path = ROOT_DIR / "raw/Phenotypic_V1_0b_preprocessed1.csv"
pheno = pd.read_csv(pheno_path)
needed_cols = ["SUB_ID", "DX_GROUP", "SITE_ID", "ADOS_SOCIAL"]
missing = [c for c in needed_cols if c not in pheno.columns]
if missing:
    raise ValueError(f"Missing columns in phenotype CSV: {missing}")
pheno = pheno[needed_cols]

# ----------------------------
# DISCOVER CC200 ROI FILES
# ----------------------------
roi_files = (
    list(DATA_DIR.rglob("*rois_cc200*.1D")) +
    list(DATA_DIR.rglob("*.1D"))  # fallback, in case naming differs
)
# Deduplicate while keeping order
seen = set(); nifti_files = []
for p in roi_files:
    if p not in seen:
        seen.add(p)
        nifti_files.append(p)

print(f"Found {len(nifti_files)} CC200 ROI files.")

# ----------------------------
# PASS 1: Load, QC, collect lengths
# ----------------------------
ts_per_subject = []     # (sub_id, site, label, ados, ts_full)
lengths = []
skipped_short, skipped_pheno, skipped_bad = 0, 0, 0

for roi_path in tqdm(nifti_files, desc="Loading CC200 (pass 1)"):
    sub_id = extract_sub_id(roi_path)
    if sub_id is None:
        skipped_bad += 1
        continue

    row = pheno[pheno["SUB_ID"] == sub_id]
    if row.empty:
        skipped_pheno += 1
        continue

    # ABIDE standard: DX_GROUP 1=ASD, 2=TC
    dx = int(row.iloc[0]["DX_GROUP"])
    label = 1 if dx == 1 else 0

    site = row.iloc[0]["SITE_ID"]
    ados_social = row.iloc[0]["ADOS_SOCIAL"]

    try:
        ts = np.loadtxt(roi_path)  # shape [T, 200]
        if ts.ndim != 2 or ts.shape[1] != NUM_ROIS:
            skipped_bad += 1
            continue

        # QC: min frames
        if ts.shape[0] < MIN_TIMEPOINTS:
            skipped_short += 1
            continue

        # QC: any nearly-constant ROI before z-scoring?
        if np.any(ts.std(axis=0) < MIN_ROI_STD):
            skipped_bad += 1
            continue

        ts_per_subject.append((sub_id, site, label, ados_social, ts.astype(np.float32)))
        lengths.append(ts.shape[0])

    except Exception as e:
        print(f"[skip] {roi_path.name}: {e}")
        skipped_bad += 1
        continue

if not ts_per_subject:
    raise RuntimeError("No subjects passed initial filtering. Check DATA_DIR and MIN_TIMEPOINTS.")

chosen_T = int(min(lengths))
print(f"\nAuto-selected common T = {chosen_T} (min across {len(lengths)} kept subjects)")
print(f"T stats (pre-crop): min={np.min(lengths)}, P25={np.percentile(lengths,25)}, "
      f"median={np.median(lengths)}, P75={np.percentile(lengths,75)}, max={np.max(lengths)}")
print(f"Skipped: short={skipped_short}, no_pheno={skipped_pheno}, bad={skipped_bad}")

# ----------------------------
# PASS 2: Crop → z-score → FC → collect
# ----------------------------
all_ts, all_fnc, all_labels, all_sites, all_ados, all_sub_ids = [], [], [], [], [], []
conn_measure = ConnectivityMeasure(kind="correlation", vectorize=False)

for sub_id, site, label, ados_social, ts in tqdm(ts_per_subject, desc="Cropping+FC (pass 2)"):
    ts_c = ts[:chosen_T, :]                 # crop to common T
    ts_c = zscore(ts_c).astype(np.float32)  # z-score per ROI (zero mean, unit var)

    fc = conn_measure.fit_transform([ts_c])[0].astype(np.float32)  # [200, 200]

    all_ts.append(ts_c)
    all_fnc.append(fc)
    all_labels.append(int(label))
    all_sites.append(site)
    # ADOS may be NaN
    try:
        all_ados.append(np.float32(ados_social) if pd.notna(ados_social) else np.float32(np.nan))
    except Exception:
        all_ados.append(np.float32(np.nan))
    all_sub_ids.append(int(sub_id))

# ----------------------------
# SAVE OUTPUT
# ----------------------------
all_ts_arr  = np.array(all_ts, dtype=np.float32)        # [N, T, 200]
all_fnc_arr = np.array(all_fnc, dtype=np.float32)       # [N, 200, 200]
labels_arr  = np.array(all_labels, dtype=np.int64)      # [N]
sites_arr   = np.array(all_sites, dtype=object)         # [N] strings; encode later if needed
ados_arr    = np.array(all_ados, dtype=np.float32)      # [N]
subs_arr    = np.array(all_sub_ids, dtype=np.int64)     # [N]

print(f'\nProcessed {len(all_ts_arr)} subjects with valid data.')
print(f'Chosen T           : {chosen_T}')
print(f'Label counts       : {{0: {(labels_arr==0).sum()}, 1: {(labels_arr==1).sum()}}}')
print(f'# Sites            : {len(np.unique(sites_arr))}')
print(f'ts shape           : {all_ts_arr.shape}')
print(f'fnc shape          : {all_fnc_arr.shape}')
print(f'labels shape       : {labels_arr.shape}')
print(f'sites shape        : {sites_arr.shape}')
print(f'ados shape         : {ados_arr.shape}')

print("\nSaving processed data...")
np.save(OUTPUT_DIR / "timeseriesdata.npy", all_ts_arr)
np.save(OUTPUT_DIR / "fncdata.npy",       all_fnc_arr)
np.save(OUTPUT_DIR / "labels.npy",        labels_arr)
np.save(OUTPUT_DIR / "site.npy",          sites_arr)      # strings; GRL can take encoded site IDs
np.save(OUTPUT_DIR / "ados.npy",          ados_arr)
np.save(OUTPUT_DIR / "subjectIds.npy",    subs_arr)
np.save(OUTPUT_DIR / "chosen_T.npy",      np.array([chosen_T], dtype=np.int32))

print(f"\n✅ Saved {len(all_ts_arr)} subjects to {OUTPUT_DIR}")