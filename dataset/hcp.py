import numpy as np
import torch
from sklearn import preprocessing
import pandas as pd
import sys
# from dataset.atlases.dataset_atlas import HCPDatasetAtlas
# from dataset.atlases.dataset_atlas_new import HCPDatasetAtlas
# from dataset.atlases.dataset_atlas_umah_zscored_regression import HCPDatasetAtlas
# from .preprocess import StandardScaler
from sklearn.preprocessing import StandardScaler
from omegaconf import DictConfig, open_dict
from dataset.atlases.hcp_ts_dataset import HCPDatasetAtlas
from pathlib import Path


def load_hcp_data_dsam(cfg: DictConfig):
    
    ts_data = cfg.dataset.time_seires          # shape: (N, T, R)
    pearson_data = cfg.dataset.node_feature   # shape: (N, R, R)
    label_data = cfg.dataset.label                                # shape: (N,)
    ts_id = cfg.dataset.seires_id                           # subject IDs (for ts)
    pearson_id = cfg.dataset.node_id                             # subject IDs (for FC)

    """
    Loads DSAM input data: time series, functional connectivity matrices, and labels,
    aligning them by subject ID.

    """
    #Load the dataset altogether
    dataset = HCPDatasetAtlas(root=cfg.dataset.name,
                              time_series_path=ts_data,
                              fnc_path=pearson_data,
                              labels_path=label_data,
                              subject_ids_path=ts_id,
                              threshold=100,
                              normalisation="subject_norm",
                                time_length=1200,
                                num_nodes=200,
                                include_edge_weights=True,
                                transform=None
                              )
    # === 1. Load .npy files ===
    ts_data = np.load(ts_data, allow_pickle=True)          # (N, T, R)
    pearson_data = np.load(pearson_data, allow_pickle=True)  # (N, R, R)
    label_data = np.load(label_data, allow_pickle=True)      # (N,)
    ts_id = np.load(ts_id, allow_pickle=True)                # subject IDs for time series
    pearson_id = np.load(pearson_id, allow_pickle=True)      # subject IDs for FC matrices
    # === 2. Match IDs and prepare lookup tables ===
    id2fc = dict(zip(pearson_id, pearson_data))      # FC matrix per subject
    id2label = dict(zip(pearson_id, label_data))     # Gender per subject

    final_ts, final_fc, final_label = [], [], []

    # === 3. Align and filter by ID ===
    for ts, sid in zip(ts_data, ts_id):
        if sid in id2fc and sid in id2label:
            fc = id2fc[sid]
            if not np.any(np.isnan(fc)):  # Skip if FC has NaNs
                final_ts.append(ts)
                final_fc.append(fc)
                final_label.append(id2label[sid])

    # === 4. Convert to numpy arrays ===
    final_ts = np.stack(final_ts)          # shape: (N, T, R)
    # trim  ts and FC to 100 ROIs 
    final_ts = final_ts[:, :, :200]        # shape: (N, T, 100)
    final_fc = np.stack(final_fc)          # shape: (N, R, R)
    final_fc = final_fc[:, :200, :200]     # shape: (N, 100, 100)
    labels = np.array(final_label)         # shape: (N,)

    # === 5. Standardize time series across subjects ===
    N, T, R = final_ts.shape
    ts_reshaped = final_ts.reshape(-1, R)                   # shape: (N*T, R)
    scaler = StandardScaler()
    ts_scaled = scaler.fit_transform(ts_reshaped).reshape(N, T, R)

    # === 6. Convert to torch tensors ===
    final_ts = torch.tensor(ts_scaled, dtype=torch.float32)
    final_fc = torch.tensor(final_fc, dtype=torch.float32)
    labels = torch.tensor(labels, dtype=torch.long)

    # === 7. Update cfg with inferred dimensions ===
    with open_dict(cfg):
        cfg.dataset.node_sz = final_fc.shape[1]
        cfg.dataset.node_feature_sz = final_fc.shape[2]
        cfg.dataset.timeseries_sz = final_ts.shape[2]
    print(f"HCP Dataset loaded: ts {final_ts.shape}, FC {final_fc.shape}, Y {labels.shape}, data {dataset}")
    return final_ts, final_fc, labels, dataset



# def load_hcp_data_dsam(cfg: DictConfig):

#     # --- 1. read the five blobs ------------------------------------------------
#     ts   = np.load(cfg.dataset.time_seires,   mmap_mode='r')  # (N,T,R)
#     fc   = np.load(cfg.dataset.node_feature, mmap_mode='r')   # (N,R,R)
#     y    = np.load(cfg.dataset.label)                         # (N,)
#     ids  = np.load(cfg.dataset.node_id)                       # (N,)
#     ids2 = np.load(cfg.dataset.seires_id)                     # (N,)
#     assert np.array_equal(ids, ids2), "ID arrays inconsistent"

#     # --- 2. basic constants ----------------------------------------------------
#     N, T, R = ts.shape                    #  (1048, 1200, 200)
#     num_nodes  = 100    # 100 (or <= R)

#     # --- 3. per-run z-score ----------------------------------------------------
#     #  subtract run-mean and divide by run-sd  (broadcast over T×R grid)
#     mean = ts.mean(axis=(1,2), keepdims=True)
#     std  = ts.std(axis=(1,2),  keepdims=True) + 1e-8
#     ts_z = (ts - mean) / std               # (N,T,R)  still intact

#     # --- 4. slice ROIs / reshape for DSAM -------------------------------------
#     # keep first k ROIs
#     ts_z = ts_z[:, :, :num_nodes]         # (N, T, num_nodes)

#     # reorder => (N, num_nodes, T)  so that time is last
#     ts_z = ts_z.transpose(0, 2, 1)        # (N, num_nodes, T)

#     # flatten subjects × nodes  ->  (N*num_nodes, T)  == (* , 1200)
#     ts_z = ts_z.reshape(-1, T).astype(np.float32)

#     ts_tensor = torch.from_numpy(ts_z).contiguous()  # (… , 1, 1200)
#     fc_tensor = torch.from_numpy(fc[:, :num_nodes, :num_nodes]).float()
#     y_tensor  = torch.from_numpy(y).long()
#     print(f"labels: {y}")
#     # --- 5. build the PyG dataset (graph part only) ----------------------------
#     pyg_dataset = HCPDatasetAtlas(
#         root        = cfg.dataset.name,
#         time_series = ts,                          # still (N,T,R) for viz
#         fc_mats     = fc[:, :num_nodes, :num_nodes],
#         labels      = y,
#         threshold   = cfg.dataset.get('threshold', 100),
#         edge_weights= True)

#     # --- 6. write sizes back to the Hydra config -------------------------------
#     with open_dict(cfg):
#         cfg.dataset.node_sz, cfg.dataset.node_feature_sz = fc_tensor.shape[1:]
#         cfg.dataset.timeseries_sz = T                    # 1200
#     print(f"HCP Dataset loaded: ts {ts_tensor.shape}, FC {fc_tensor.shape}, Y {y_tensor.shape}, data {pyg_dataset}")
#     return ts_tensor, fc_tensor, y_tensor, pyg_dataset

def load_hcp_data(cfg: DictConfig):

    ts_data = np.load(cfg.dataset.time_seires, allow_pickle=True)
    pearson_data = np.load(cfg.dataset.node_feature, allow_pickle=True)
    label_df = np.load(cfg.dataset.label)

    


    pearson_id=np.load(cfg.dataset.node_id)
    ts_id = np.load(cfg.dataset.seires_id)

    id2pearson = dict(zip(pearson_id, pearson_data))

    # id2gender = dict(zip(label_df['id'], label_df['sex']))
    id2gender = dict(zip(pearson_id, label_df))


    final_timeseires, final_label, final_pearson = [], [], []


    for ts, l in zip(ts_data, ts_id):
        if l in id2gender and l in id2pearson:
            if np.any(np.isnan(id2pearson[l])) == False:
                final_timeseires.append(ts)
                final_label.append(id2gender[l])
                final_pearson.append(id2pearson[l])

    encoder = preprocessing.LabelEncoder()

    encoder.fit(label_df)

    labels = encoder.transform(final_label)

    scaler = StandardScaler(mean=np.mean(
        final_timeseires), std=np.std(final_timeseires))

    final_timeseires = scaler.transform(final_timeseires)

    final_timeseires, final_pearson, labels = [np.array(
        data) for data in (final_timeseires, final_pearson, labels)]

    final_timeseires, final_pearson, labels = [torch.from_numpy(
        data).float() for data in (final_timeseires, final_pearson, labels)]

    with open_dict(cfg):

        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
        cfg.dataset.timeseries_sz = final_timeseires.shape[2]
    print(f"HCP Dataset loaded: {final_timeseires.shape}, {final_pearson.shape}, {labels.shape}")
    return final_timeseires, final_pearson, labels
