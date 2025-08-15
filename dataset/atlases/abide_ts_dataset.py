# from pathlib import Path
# import os
# import numpy as np, pandas as pd, torch
# from torch_geometric.data import Data, InMemoryDataset
# from sklearn.preprocessing import StandardScaler

# class ABIDEROIDataset(InMemoryDataset):
#     """
#     ABIDE-PCP (CPAC/filt_noglobal) dataset that loads cc200 ROI time-series
#     files and builds sparse correlation graphs.
#     """

#     def __init__(
#         self,
#         root: str,
#         target_var: str      = "diagnosis",
#         num_nodes: int       = 200,
#         threshold: int       = 1000,       # keep the strongest k edges
#         normalisation: str   = "subject_norm",
#         time_length: int     = 150,        # keep first 150 frames
#         edge_weights: bool   = True,
#         transform=None,
#         pre_transform=None,
#     ):
#         self.target_var    = target_var
#         self.num_nodes     = num_nodes
#         self.threshold     = threshold
#         self.normalisation = normalisation
#         self.time_length   = time_length
#         self.edge_weights  = edge_weights
#         super().__init__(root, transform, pre_transform)
#         self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

#     # --------------------------------------------------------------- #
#     # Required bookkeeping
#     # --------------------------------------------------------------- #
#     @property
#     def raw_file_names(self):
#         # sentinel files that must exist – actual .1D files live inside dirs
#         return ["Phenotypic_V1_0b_preprocessed1.csv"]

#     @property
#     def processed_file_names(self):
#         return ["data.pt"]

#     def download(self):
#         # PCP data are assumed to be present already
#         pass

#     # --------------------------------------------------------------- #
#     # Helpers
#     # --------------------------------------------------------------- #
#     def _roi_file(self, sub_id: str) -> Path:
#         """
#         Build the path to the cc200 ROI time-series .1D file for a subject.
#         Handles both 6- and 7-digit zero-padded IDs.
#         """
#         subj_dir = Path(os.path.abspath("dataset/")).joinpath(f"abide/cpac/filt_noglobal/{sub_id}")
#         if not subj_dir.exists():
#             raise FileNotFoundError(f"Subject directory not found: {subj_dir}")
#         # match the cc200 .1D file
#         pattern  = f"*{sub_id}*_rois_cc200.1D"
#         matches  = list(subj_dir.glob(pattern))
#         if len(matches) != 1:
#             raise FileNotFoundError(f"ROI file not found for {sub_id}")
#         return matches[0]

#     def _load_ts(self, path: Path) -> np.ndarray:
#         """
#         Read a .1D file -> numpy array (T, 200).  The format is whitespace-
#         separated; comments start with '#'.
#         """
#         ts = np.loadtxt(path)
#         # (optional) if rows < cols the file might be transposed
#         if ts.shape[0] < ts.shape[1]:
#             ts = ts.T
#         return ts

#     # --------------------------------------------------------------- #
#     # Core processing
#     # --------------------------------------------------------------- 
#     def process(self):
#         pheno = pd.read_csv(Path(os.path.abspath("dataset/")).joinpath(f"{self.raw_dir}/Phenotypic_V1_0b_preprocessed1.csv"))
#         site2idx = {s: i for i, s in enumerate(sorted(pheno['SITE_ID'].unique()))}

#         data_list = []
#         for _, row in pheno.iterrows():
#             sub_id = f"{int(row.SUB_ID):05d}"  # zero-pad to 5 digits
#             try:
#                 ts = self._load_ts(self._roi_file(sub_id))
#             except (IOError, FileNotFoundError):
#                 continue
         
#             # keep first `time_length` frames
#             if ts.shape[0] < self.time_length:
#                 continue
#             ts = ts[: self.time_length]

#             # subject-level z-score
#             if self.normalisation == "subject_norm":
#                 scaler = StandardScaler()
#                 ts = scaler.fit_transform(ts)

#             # correlation matrix

#             assert not np.isnan(ts).any(), "Input contains NaNs"
#             assert np.std(ts, axis=1).all() != 0, "Input has constant rows"

#             corr = np.corrcoef(ts.T)
#             corr = np.nan_to_num(corr)
#             corr = corr[:self.num_nodes, :self.num_nodes]  # keep only first `num_nodes` ROIs
#             np.fill_diagonal(corr, 0.0)

#             if corr.shape != (self.num_nodes, self.num_nodes):
#                 print(f"Skipping sample with shape {corr.shape}")
#                 continue

#             assert corr.shape == (self.num_nodes, self.num_nodes), \
#                 f"Expected {self.num_nodes}x{self.num_nodes} corr matrix, got {corr.shape}"

#             # sparsify: retain k strongest |r| edges (undirected → store both dirs)
#             flat = np.abs(corr).flatten()
#             kth  = np.partition(flat, -self.threshold)[-self.threshold]
#             mask = np.abs(corr) >= kth
#             rows, cols = np.where(mask)
#             edge_index = torch.tensor([rows, cols], dtype=torch.long)

#             edge_attr = (
#                 torch.tensor(corr[rows, cols], dtype=torch.float32)
#                 if self.edge_weights else None
#             )

#             # node features: identity (one-hot) – replace if you have better features
#             # x = torch.eye(self.num_nodes, dtype=torch.float32)
#             x = torch.tensor(ts.T, dtype=torch.float32)
#             x = x[:self.num_nodes]  # ensure shape (num_nodes, time_length)

#             index = torch.tensor(row.SUB_ID, dtype=torch.long)  # subject index

#             pearson_corr = torch.tensor(corr[rows, cols], dtype=torch.float32)

#             # label
           
#             if self.target_var == "diagnosis":
#                 y = torch.tensor([row.DX_GROUP == 1]).long()   # 1 = ASD
#             else:
#                 raise ValueError("Unrecognised target_var")
#             if x.shape[0] != self.num_nodes:
#                 print(f"Warning: Subject {row.SUB_ID} has {x.shape[0]} nodes, expected {self.num_nodes}.")
#                 continue
#             site_id = torch.tensor([site2idx[row['SITE_ID']]], dtype=torch.long)

#             data_list.append(Data(x=x,
#                                   edge_index=edge_index,
#                                   edge_attr=edge_attr,
#                                   y=y, index=index,
#                                   site_id=site_id,
#                                   pearson_corr=pearson_corr))
        
#         print(f"Loaded {len(data_list)} subjects with valid data.")
#         data, slices = self.collate(data_list)
#         torch.save((data, slices), self.processed_paths[0])

import torch
from torch_geometric.data import InMemoryDataset, Data
import numpy as np, pandas as pd, torch
import networkx as nx
from sklearn.preprocessing import RobustScaler
from nilearn.connectome import ConnectivityMeasure
from typing import List
from tqdm import tqdm
from pathlib import Path
import os

import os
import numpy as np
import pandas as pd
import torch
import networkx as nx
from tqdm import tqdm
from pathlib import Path
from typing import List
from torch_geometric.data import InMemoryDataset, Data
from sklearn.preprocessing import RobustScaler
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


def normalise_timeseries(ts: np.ndarray, method: str = "subject_norm") -> np.ndarray:
    if method == "roi":
        return RobustScaler().fit_transform(ts).T
    elif method == "subject_norm":
        flat = ts.flatten().reshape(-1, 1)
        return RobustScaler().fit_transform(flat).reshape(ts.shape).T
    return ts.T


class ABIDEDataset(InMemoryDataset):
    def __init__(self, root,
                    time_series_path: str,
                    fnc_path: str,
                    labels_path: str,
                    subject_ids_path: str,
                    site_path: str = None,
                    ados_path: str = None,
                 threshold=100, time_length=140, num_nodes=200,
                 normalisation="subject_norm", include_edge_weights=True,
                 transform=None, pre_transform=None):

        self.threshold = threshold
        self.time_length = time_length
        self.num_nodes = num_nodes
        self.normalisation = normalisation
        self.include_edge_weights = include_edge_weights
        ROOT_DIR = Path(os.path.abspath("dataset/"))
        OUT_DIR = ROOT_DIR.joinpath("abide/processed")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        self.output_path = OUT_DIR
        self.root_path = ROOT_DIR
        self.site_labels = None

        self.time_series_path, self.labels_path, self.subject_ids_path, self.site_path, self.ados_path, self.fnc_path = time_series_path, labels_path, subject_ids_path, site_path, ados_path, fnc_path
        super().__init__(root,  transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def processed_file_names(self):
        return ['abide_dataset_graph.pt']

    @property
    def raw_file_names(self):
        return ["Phenotypic_V1_0b_preprocessed1.csv"]

    def _roi_file(self, sub_id: str):
        subj_dir = self.root_path.joinpath(f"abide/cpac/filt_noglobal/{sub_id}")
        if not subj_dir.exists():
            raise FileNotFoundError(f"Subject directory not found: {subj_dir}")
        pattern = f"*{sub_id}*_rois_cc200.1D"
        matches = list(subj_dir.glob(pattern))
        if len(matches) != 1:
            raise FileNotFoundError(f"ROI file not found for {sub_id}")
        return matches[0]

    def _load_ts(self, path: Path) -> np.ndarray:
        ts = np.loadtxt(path)
        if ts.shape[0] < ts.shape[1]:
            ts = ts.T
        return ts

    def _common_roi_indices(self) -> List[int]:
        max_rois = self.num_nodes
        ts_paths = list(self.root_path.joinpath("abide/cpac/filt_noglobal").rglob("*rois_cc200.1D"))
        roi_presence_matrix = []

        for path in tqdm(ts_paths, desc="Scanning ROI coverage"):
            try:
                ts = self._load_ts(path)
                presence = np.zeros(max_rois, dtype=bool)
                if ts.shape[1] > max_rois:
                    continue
                presence[:ts.shape[1]] = True
                roi_presence_matrix.append(presence)
            except:
                continue

        if not roi_presence_matrix:
            raise ValueError("No valid ROI files found.")

        roi_presence_matrix = np.stack(roi_presence_matrix)
        common_mask = roi_presence_matrix.all(axis=0)
        common_indices = np.where(common_mask)[0].tolist()

        print(f"✅ Found {len(common_indices)} common ROIs across all subjects.")
        return common_indices

    def _to_npy(self):
        subject_ids, ts_list, labels, sites = [], [], [], []
        pheno = pd.read_csv(self.root_path.joinpath("abide/raw/Phenotypic_V1_0b_preprocessed1.csv"))
        pheno = pheno[pheno['DX_GROUP'].notna()]
        pheno["DX_GROUP"] = pheno["DX_GROUP"].astype(int)

        # roi_indices = self._common_roi_indices()
        # self.num_nodes = len(roi_indices)

        for _, row in tqdm(pheno.iterrows(), total=len(pheno), desc="Processing subjects"):
            sub_id = f"{int(row.SUB_ID):05d}"
            label = 1 if row['DX_GROUP'] == 1 else 0

            try:
                ts = self._load_ts(self._roi_file(sub_id))
            except:
                continue

            if ts.shape[0] < self.time_length:
                continue

            ts = ts[:self.time_length, :self.num_nodes]  # enforce shape: [T, R]

            if ts.shape[1] < self.num_nodes:
                print(f"Warning: Subject {sub_id} has {ts.shape[1]} nodes, expected {self.num_nodes}.")
                continue

            subject_ids.append(sub_id)
            ts_list.append(ts)
            labels.append(label)

        np.save(self.output_path / "timeseriesdata.npy", np.array(ts_list))
        np.save(self.output_path / "labels.npy", np.array(labels))
        np.save(self.output_path / "subjectIds.npy", np.array(subject_ids))
        # np.save(self.output_path / "roi_indices.npy", np.array(roi_indices))

        if 'SITE_ID' in pheno.columns:
            filtered_ids = [int(s) for s in subject_ids]
            pheno_filtered = pheno.set_index("SUB_ID").loc[filtered_ids]
            sites = pheno_filtered['SITE_ID'].astype('category').cat.codes.to_numpy()
            np.save(self.output_path / "site.npy", sites)
            print(f"Saved site information for {len(sites)} aligned subjects.")

        return (
            self.output_path / "timeseriesdata.npy",
            self.output_path / "labels.npy",
            self.output_path / "subjectIds.npy",
            self.output_path / "site.npy" if 'SITE_ID' in pheno.columns else None
        )

    def process(self):
        ts = np.load(self.time_series_path).astype(np.float32)
        labels = np.load(self.labels_path)
        subject_ids = np.load(self.subject_ids_path)
        sites = np.load(self.site_path, allow_pickle=True) if self.site_path else None
        # roi_indices = np.load(self.output_path / "roi_indices.npy").tolist()
        # self.num_nodes = len(roi_indices)
        site_codes = None
        site_labels = None
        if sites is not None:
            if isinstance(sites, np.ndarray) and sites.dtype.kind in {"U", "S", "O"}:
                # sites are strings -> encode to 0..K-1
                site_labels, site_codes = np.unique(sites.astype(str), return_inverse=True)
                site_codes = site_codes.astype(np.int64)
                self.site_labels = site_labels
                np.save(self.output_path / "site_labels.npy", site_labels)
            else:
                # already numeric
                site_codes = sites.astype(np.int64)
        print(f"Dataset: TS: {ts.shape} labels: {labels.shape}")
        print(f"TS: {len(ts)}, labels: {len(labels)}, subject_ids: {len(subject_ids)}")
        print(f'np.unique(labels, return_counts=True): {np.unique(labels, return_counts=True)}')
        print(f'np.unique(sites, return_counts=True): {np.unique(sites, return_counts=True)}')
        print("labels:", labels.shape, labels[:10], labels.dtype)   # (N,), int64 in {0,1}
        print("sites:", np.unique(sites)[:5], len(np.unique(sites))) # check count
        print(f'site_codes: {site_codes[:5]}, len: {len(np.unique(site_codes))}')  # (N,), int64 in {0,1,...,K-1}
        assert ts.ndim == 3 and ts.shape[1] == 124
        assert labels.ndim == 1 and set(np.unique(labels)).issubset({0,1})
        assert len(ts) == len(labels) == len(subject_ids), "Mismatched input lengths"
        conn = ConnectivityMeasure(kind='correlation', vectorize=False)
        fnc = []
        data_list: List[Data] = []

        for i in tqdm(range(len(ts)), desc="Processing ABIDE subjects"):
            raw_ts = ts[i][:self.time_length, :][:, :self.num_nodes]
            raw_ts = normalise_timeseries(raw_ts, self.normalisation)

            subj_fc = conn.fit_transform([raw_ts.T])[0]
            fnc.append(subj_fc)
            adj_array = threshold_adj_array(subj_fc, self.threshold, self.num_nodes)
            G = nx.from_numpy_array(adj_array)
            edge_index = torch.tensor(list(G.edges), dtype=torch.long).T.contiguous()

            edge_attr = None
            if self.include_edge_weights:
                edge_attr = torch.tensor([G[u][v]['weight'] for u, v in G.edges], dtype=torch.float32).unsqueeze(1)

            x = torch.tensor(raw_ts, dtype=torch.float32)
            y = torch.tensor([labels[i]], dtype=torch.long)

            data = Data(
                x=x,
                ts=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=y,
                pearson_corr=torch.tensor(subj_fc, dtype=torch.float32),
                index=torch.tensor([i]),
                abide_id=torch.tensor([int(subject_ids[i])]),
                # roi_indices=torch.tensor(roi_indices, dtype=torch.long)
            )

            if site_codes is not None:
                data.site = torch.tensor([site_codes[i]], dtype=torch.long)
                # data.site_labels = torch.tensor([site_labels[i]], dtype=torch.long)

            data_list.append(data)

        np.save(self.output_path / "fncdata.npy", np.array(fnc, dtype=np.float32))
        data, slices = self.collate(data_list)
        torch.save((data, slices), self.processed_paths[0])
        print(f"Processed {len(data_list)} subjects with valid data.")