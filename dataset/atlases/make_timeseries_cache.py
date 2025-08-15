#!/usr/bin/env python
"""
prepare_hcp_dsam.py
===================
End-to-end converter that turns pre-processed HCP-style 4-D NIfTIs into the
*.npy files required by the Brain-Network-Transformer / DSAM config.

Assumptions
-----------
1. Each subject lives in  <root>/<SUBJECT>/MNINonLinear/Results/.../*_clean.nii*
   (this is exactly how the HCP distributes its “FIX-cleaned” data).
2. You have a demographics table with either  columns  Subject & Gender (F/M)
   OR a BIDS  participants.tsv  with  participant_id & sex.
3. You have an atlas NIfTI (e.g. Schaefer-400) in the *same space* as the data.
"""

import argparse, glob, re, numpy as np, pandas as pd, nibabel as nib
from pathlib import Path
from nilearn.maskers import NiftiLabelsMasker
from tqdm import tqdm   # optional progress bars

# ---------------------------------------------------------------------
#  Helper functions
# ---------------------------------------------------------------------

def find_subjects(root):
    """Return a sorted list of six-digit subject IDs present under <root>."""
    pattern = Path(root).glob('*/*/Results/*/*_clean.nii*')
    subs = set()
    for p in pattern:
        m = re.search(r'/(\d{6})/', str(p))
        if m:
            subs.add(m.group(1))
    return sorted(subs)

def load_gender_table(tab):
    """Return a pandas Series mapping Subject-ID → 'F' or 'M'."""
    df = pd.read_csv(tab, sep=None, engine="python")
    if {'Subject', 'Gender'}.issubset(df.columns):
        ser = df.set_index('Subject')['Gender'].str.upper()
    elif {'participant_id', 'sex'}.issubset(df.columns):
        ser = (df.assign(Subject=df['participant_id'].str.replace('sub-',''))
                 .set_index('Subject')['sex'].str.upper())
    else:
        raise ValueError("Cannot locate gender columns in " + tab)
    return ser

def paths_per_subject(root, sub_ids):
    """Pick one *_clean.nii* path per subject (change if you need multiple)."""
    out = []
    for s in sub_ids:
        hits = glob.glob(f'{root}/{s}/MNINonLinear/Results/*/*_clean.nii*')
        if not hits:
            raise FileNotFoundError(f'No *_clean.nii found for subject {s}')
        out.append(sorted(hits)[0])          # choose first run
    return out                               # length == len(sub_ids)

def extract_timeseries(nii_paths, masker):
    """Return stacked time-series array  (N, T, R)."""
    ts = [masker.fit_transform(p).astype(np.float32)   # (T,R)
          for p in tqdm(nii_paths, desc='Extracting ROI signals')]
    return np.stack(ts)

def ts_to_fnc(all_ts):
    """Convert batched ROI signals (N,T,R) to Fisher-Z FC matrices (N,R,R)."""
    n, _, r = all_ts.shape
    fnc = np.empty((n, r, r), dtype=np.float32)
    for i in tqdm(range(n), desc='Computing FNC'):
        c = np.corrcoef(all_ts[i].T)                 # (R,R)
        z = np.arctanh(np.clip(c, -0.999999, 0.999999))
        np.fill_diagonal(z, 0)
        fnc[i] = z
    return fnc

# ---------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------

def main(args):
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Enumerate subjects ---------------------------------------------------
    sub_ids = find_subjects(args.data_root)
    print(f'Found {len(sub_ids)} subjects with *_clean.nii*')

    # 2. Build ID & label arrays ---------------------------------------------
    gender_series = load_gender_table(args.demographics)
    labels = np.array([0 if gender_series[s] == 'F' else 1 for s in sub_ids],
                      dtype=np.int64)
    subj_arr = np.asarray(sub_ids,
                          dtype=f'<U{max(len(s) for s in sub_ids)}')  # fixed-len

    # 3. ROI time-series extraction ------------------------------------------
    atlas_img = nib.load(args.atlas)
    masker = NiftiLabelsMasker(atlas_img,
                               standardize=True,
                               t_r=args.tr,
                               low_pass=args.low_pass,
                               high_pass=args.high_pass)

    nii_paths = paths_per_subject(args.data_root, sub_ids)
    ts = extract_timeseries(nii_paths, masker)                    # (N,T,R)

    # 4. Static functional networks (Fisher-Z) -------------------------------
    fnc = ts_to_fnc(ts)                                           # (N,R,R)

    # 5. Save everything ------------------------------------------------------
    np.save(out_dir/'timeseriesdata.npy',   ts)
    np.save(out_dir/'hcpsFNCFiltered.npy',  fnc)
    np.save(out_dir/'subjectIds.npy',       subj_arr)   # for node_id & seires_id
    np.save(out_dir/'genderLabels.npy',     labels)

    print('✅ Finished. Files written to', out_dir)

# ---------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------

if __name__ == '__main__':
    p = argparse.ArgumentParser(
        description="Convert HCP *_hp2000_clean.nii* to Schaefer-100 DSAM inputs")
    p.add_argument('--data_root',   required=True,
                   help='Folder containing bcWGSd*_hp2000_clean.nii(.dat) files')
    p.add_argument('--demographics', required=True,
                   help='CSV/TSV with Subject/Gender or participant_id/sex')
    p.add_argument('--atlas',
                   help='Optional path to a custom 100-ROI atlas in MNI space')
    p.add_argument('--out', default='./dsam_inputs', help='Output directory')
    p.add_argument('--tr', type=float, default=0.72)
    p.add_argument('--low_pass',  type=float, default=None)
    p.add_argument('--high_pass', type=float, default=None)
    main(p.parse_args())