# import os, torch, numpy as np
# from torch_geometric.data import InMemoryDataset, Data

# class HCPDatasetAtlas(InMemoryDataset):
#     """
#     Very lightweight PyG dataset that wraps the five *.npy blobs produced by
#     prepare_hcp_dsam.py into Data objects of the form

#         x            – (R ,   R)  node-feature matrix  (connection profiles)
#         edge_index   – (2, E)     source / target indices
#         edge_attr    – (E, 1)     correlation weights   (optional)
#         pearson_corr – (R ,   R)  full FC matrix        (debug / viz)
#         ts           – (T ,   R)  ROI time-series       (optional)
#         y            – (1,)       scalar class label
#         index        – (1,)       0-based running ID
#     """

#     def __init__(self,
#                  root: str,
#                  time_series: np.ndarray,
#                  fc_mats:     np.ndarray,
#                  labels:      np.ndarray,
#                  threshold:   int  = 100,
#                  edge_weights: bool = True):

#         self.ts   = time_series            # (N,T,R)
#         self.fcs  = fc_mats                # (N,R,R)
#         self.y    = labels.reshape(-1, 1)  # (N,1)
#         self.th   = threshold
#         self.we   = edge_weights
#         print(f"Dataset: TS: {self.ts.shape}, FC: {self.fcs.shape}, labels: {self.y.shape}")
#         print(f"TS: {len(self.ts)}, FC: {len(self.fcs)}, labels: {len(self.y)}")
#         assert len(self.ts) == len(self.fcs) == len(self.y)

#         super().__init__(root)
#         self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

#     @property
#     def processed_file_names(self):       # single cached file
#         return ['hcp_dsam.pt']

#     @property
#     def raw_file_names(self):
#         # Return *anything* (even an empty list); PyG only checks that it
#         # is iterable.  We never touch raw_paths because `download()` is a
#         # no-op and `process()` builds data_list from the in-memory arrays.
#         return []

#     @property
#     def processed_file_names(self):
#         return ['hcp_dsam.pt']

#     def download(self):
#         # Nothing to download – the npy blobs are already on disk
#         pass

#     def process(self):
#         data_list = []
#         N, T, R = self.ts.shape
#         for i in range(N):
#             R = 100
#             fc = self.fcs[i, :R, :R]           # (100, 100)
#             num_nodes = 100                                       # or cfg.dataset.num_nodes
#             ts = self.ts[i, :, :num_nodes].T          # (num_nodes, 1200)
#             conn = fc.copy()
#             np.fill_diagonal(conn, 0)
#             print(f"ts shape: {ts.shape},   ")
#             # ── build a *sparse* edge list: keep top-|th| absolute correlations
#             triu_idx  = np.triu_indices(R, k=1)
#             weights   = conn[triu_idx]
#             top_k     = np.argpartition(np.abs(weights), -self.th)[-self.th:]
#             rows, cols = triu_idx[0][top_k], triu_idx[1][top_k]

#             edge_index = torch.tensor(
#                 np.vstack([np.concatenate([rows, cols]),
#                            np.concatenate([cols, rows])]),  # make it undirected
#                 dtype=torch.long)

#             if self.we:
#                 edge_w = torch.tensor(
#                     np.concatenate([weights[top_k], weights[top_k]]),
#                     dtype=torch.float32).view(-1, 1)
#             else:
#                 edge_w = None

#             # node features = each ROI's connection profile (same idea as BNT)
#             x = torch.tensor(ts, dtype=torch.float32)       # (R,R)
#             data = Data(x=x,
#                         edge_index=edge_index,
#                         edge_attr=edge_w,
#                         pearson_corr=torch.tensor(fc, dtype=torch.float32),
#                         ts=torch.tensor(ts, dtype=torch.float32),
#                         y=torch.tensor(self.y[i], dtype=torch.long),
#                         index=torch.tensor([i], dtype=torch.long))
#             data_list.append(data)

#         data, slices = self.collate(data_list)
#         torch.save((data, slices), self.processed_paths[0])

import numpy as np
import torch
from torch_geometric.data import InMemoryDataset, Data
from sklearn.preprocessing import RobustScaler
import networkx as nx
from tqdm import tqdm
from typing import List
from nilearn.connectome import ConnectivityMeasure


def threshold_adj_array(adj_array: np.ndarray, threshold: int, num_nodes: int) -> np.ndarray:
    G = nx.Graph()
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            w = adj_array[i, j]
            if np.isnan(w):
                continue
            G.add_edge(i, j, weight=w)

    sorted_edges = sorted(G.edges(data=True), key=lambda x: abs(x[2]['weight']), reverse=True)
    top_edges = sorted_edges[:threshold]
    G_filtered = nx.Graph()
    G_filtered.add_nodes_from(range(num_nodes))
    G_filtered.add_edges_from([(u, v, d) for u, v, d in top_edges])

    return nx.to_numpy_array(G_filtered)


def compute_derivative(ts: np.ndarray) -> np.ndarray:
    return np.diff(ts, axis=0, prepend=ts[0:1])


def smooth_signal(ts: np.ndarray, window_size: int = 5) -> np.ndarray:
    kernel = np.ones(window_size) / window_size
    return np.array([np.convolve(ts[:, i], kernel, mode='same') for i in range(ts.shape[1])]).T


def normalise_timeseries(ts: np.ndarray, method: str) -> np.ndarray:
    if method == "roi":
        return RobustScaler().fit_transform(ts).T
    elif method == "subject_norm":
        flat = ts.flatten().reshape(-1, 1)
        return RobustScaler().fit_transform(flat).reshape(ts.shape).T
    return ts.T


class HCPDatasetAtlas(InMemoryDataset):
    def __init__(self, root, time_series_path, fnc_path, labels_path, subject_ids_path,
                 threshold=100, time_length=1200, num_nodes=100,
                 normalisation="subject_norm", include_edge_weights=True,
                 transform=None, pre_transform=None):

        self.time_series_path = time_series_path
        self.fnc_path = fnc_path
        self.labels_path = labels_path
        self.subject_ids_path = subject_ids_path
        self.threshold = threshold
        self.time_length = time_length
        self.num_nodes = num_nodes
        self.normalisation = normalisation
        self.include_edge_weights = include_edge_weights
        

        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self):
        return ['hcp_dataset_npy_processed.pt']

    def process(self):
        ts = np.load(self.time_series_path)          # shape: (N, T, R)
        # fc = np.load(self.fnc_path)                  # shape: (N, R, R)
        fc = ConnectivityMeasure(kind='correlation', vectorize=False)
        labels = np.load(self.labels_path)           # shape: (N,)
        subject_ids = np.load(self.subject_ids_path) # shape: (N,)
        print(f"Dataset: TS: {ts.shape} labels: {labels.shape}")
        print(f"TS: {len(ts)},labels: {len(labels)}, subject_ids: {len(subject_ids)}")
        assert len(ts)  == len(labels) == len(subject_ids), "Mismatched input lengths"

        data_list: List[Data] = []

        for i in tqdm(range(len(ts)), desc="Processing subjects"):
            # raw_ts = ts[i][:self.time_length]  # (T, R)
            raw_ts = ts[i][:self.time_length, :self.num_nodes]  # (T, 100)
            # deriv_ts = compute_derivative(raw_ts)
            # smooth_ts = smooth_signal(raw_ts)

            raw_ts = normalise_timeseries(raw_ts, self.normalisation)
            # deriv_ts = normalise_timeseries(deriv_ts, self.normalisation)
            # smooth_ts = normalise_timeseries(smooth_ts, self.normalisation)

            # Stack channels: shape (R, 3, T)
            # multi_channel = np.stack([raw_ts, deriv_ts, smooth_ts], axis=1)
            # assert multi_channel.shape == (self.num_nodes, 3, self.time_length), f"Got {multi_channel.shape}"



            # subj_fc = fc[i]
            # subj_fc = fc[i][:self.num_nodes, :self.num_nodes]
            ts_to_fc = ts[i][:self.time_length, :self.num_nodes]
            subj_fc = fc.fit_transform([ts_to_fc])[0]  # shape: (R, R)
            adj_array = threshold_adj_array(subj_fc, self.threshold, self.num_nodes)
            G = nx.from_numpy_array(adj_array)
            edge_index = torch.tensor(list(G.edges), dtype=torch.long).T.contiguous()

            if self.include_edge_weights:
                edge_attr = torch.tensor([G[u][v]['weight'] for u, v in G.edges], dtype=torch.float).unsqueeze(1)
            else:
                edge_attr = None

            x = torch.tensor(raw_ts, dtype=torch.float)  # shape: (R, 3, T)
            y = torch.tensor([labels[i]], dtype=torch.long)
            # print(f"Single sample x shape: {x.shape}")  # Should be (100, 3, 1200)
            data = Data(
                x=x,
                ts=x,  # required by DSAM
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                pearson_corr=torch.tensor(subj_fc, dtype=torch.float32),
                index=torch.tensor([i]),
                hcp_id=torch.tensor([int(subject_ids[i])])
            )

            data_list.append(data)

        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])