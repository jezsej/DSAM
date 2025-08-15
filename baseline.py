"""
roi_connectome_from_1d.py
-------------------------

Build ASD vs Control classifier **directly from .1D ROI time-series** that come
with the ABIDE-PCP CPAC pipeline (filt_noglobal, cc200).

Assumes:
  • Phenotypic_V1_0b_preprocessed1.csv in ABIDE format.
  • All *.1D files live under ROOT_1D/…/<SITE>_<SUB7>_rois_cc200.1D
"""

# ---------- 0  Imports & configuration ----------------------------------------
import numpy as np, pandas as pd, glob, os, re
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, confusion_matrix
from nilearn.connectome import ConnectivityMeasure
import os
from pathlib import Path

CSV_PHENO = Path(os.path.abspath("dataset/")).joinpath(f"abide/raw/Phenotypic_V1_0b_preprocessed1.csv") 
ROOT_1D  = Path(os.path.abspath("dataset/")).joinpath(f"abide/cpac/filt_noglobal/") 
N_ROIS    = 200                                              # cc200 atlas size

# ---------- 1  Load phenotypic table & build file list ------------------------
pheno      = pd.read_csv(CSV_PHENO)
pheno      = pheno[["SUB_ID", "SITE_ID", "DX_GROUP","FILE_ID"]]        # keep what we need

# pheno["FILE_ID"] = pheno.apply(
#         lambda r: f"{r['SITE_ID']}_{int(r['SUB_ID']):07d}", axis=1)
# print(f"pheno: {pheno}")

def path_for(subject, file_id):
    return os.path.join(ROOT_1D, f"{subject}/{file_id}_rois_cc200.1D")

print(f"{ pheno[["FILE_ID","SUB_ID"]]}")

have_file = pheno[["FILE_ID", "SUB_ID"]].apply(
    lambda row: os.path.exists(path_for(row["SUB_ID"], row["FILE_ID"])),
    axis=1
)
pheno     = pheno[have_file]                                 # drop missing

print(f"Found {len(pheno)} subjects with .1D time-series")

# ---------- 2  Read .1D time-series, build correlation ------------------------
conn = ConnectivityMeasure(kind="correlation",
                           vectorize=False, discard_diagonal=True)
upper = np.triu_indices(N_ROIS, k=1) # this is the upper triangle indices generated to flatten the matrix

X, y, site = [], [], []

for fid, dx, site_id, sub in pheno[["FILE_ID", "DX_GROUP", "SITE_ID","SUB_ID"]].itertuples(index=False):
    ts = np.loadtxt(path_for(sub, fid))           # shape: T × R
    if ts.ndim == 1:                         # rare single-line edge-case
        ts = ts.reshape(1, -1)

    # optional within-subject z-scaling
    ts = (ts - ts.mean(0)) / ts.std(0, ddof=1)
    # print("NaNs in ts:", np.isnan(ts).sum())
    # ts = ts[:, ~np.isnan(ts).any(axis=0)]
    if np.isnan(ts).any():
        print("Skipping subject due to NaNs after normalization")
        continue
    assert not np.isnan(ts).any(), "Input contains NaNs"

    C  = conn.fit_transform([ts])[0]         # R × R Pearson r
    Z  = np.arctanh(np.clip(C, -0.999, 0.999)) # Fisher-Z transform
    X.append(Z[upper])
    y.append(1 if dx == 1 else 0)            # 1 = ASD, 0 = CTL
    site.append(site_id)

X      = np.vstack(X)
y      = np.asarray(y)
groups = np.asarray(site)

print(f"Feature matrix: {X.shape}  (subjects × edges)")

# ---------- 3  Leave-site-out classification ---------------------------------
logo = LeaveOneGroupOut()
clf  = make_pipeline(StandardScaler(),
                     LogisticRegressionCV(Cs=10, cv=5,
                                          penalty="l2", max_iter=1000,
                                          n_jobs=-1))

ba, auroc = [], [] # balanced accuracy and area under ROC
for train, test in logo.split(X, y, groups):
    clf.fit(X[train], y[train])
    y_pred   = clf.predict(X[test])
    y_prob   = clf.predict_proba(X[test])[:, 1]

    ba_i     = balanced_accuracy_score(y[test], y_pred)
    auc_i    = roc_auc_score(y[test], y_prob)
    ba.append(ba_i); auroc.append(auc_i)

    print(f"{groups[test][0]:<10s}  BA={ba_i:.3f}  AUROC={auc_i:.3f}  "
          f"n={len(test)}  ConfMat={confusion_matrix(y[test], y_pred).ravel()}")

print("\n=== Overall ===")
print(f"Balanced accuracy {np.mean(ba):.3f} ± {np.std(ba):.3f}")
print(f"AUROC           {np.mean(auroc):.3f} ± {np.std(auroc):.3f}")