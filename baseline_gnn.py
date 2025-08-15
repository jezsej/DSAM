"""
gnn_roi_connectome_asd.py
-------------------------
Leave-site-out autism vs control classification with a Graph Neural Network
on ROI-wise Pearson-correlation connectomes.

✓  Input   : ABIDE phenotypic CSV  +  .1D ROI-time-series (cc200, filt_noglobal)
✓  Output  : Balanced accuracy & AUROC per held-out site

PyTorch ≥ 2.2  •  torch_geometric ≥ 2.5
"""

# ───────────────────────────────────────────────────────────────────────────────
# 0  Imports & configuration
# ───────────────────────────────────────────────────────────────────────────────
import os, numpy as np, pandas as pd, torch, random
from torch import nn
from torch_geometric.data import Data, InMemoryDataset, DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from nilearn.connectome import ConnectivityMeasure
from pathlib import Path

CSV_PHENO = Path(os.path.abspath("dataset/")).joinpath(f"abide/raw/Phenotypic_V1_0b_preprocessed1.csv")    # change as needed
ROOT_1D  = Path(os.path.abspath("dataset/")).joinpath(f"abide/cpac/filt_noglobal/") 
N_ROIS    = 200                                              # cc200 atlas size
BATCH     = 32
EPOCHS    = 80
LR        = 1e-3
SEED      = 42

torch.manual_seed(SEED); np.random.seed(SEED); random.seed(SEED)

# ───────────────────────────────────────────────────────────────────────────────
# 1  Load phenotypic table & helper to read 1D files
# ───────────────────────────────────────────────────────────────────────────────
pheno      = pd.read_csv(CSV_PHENO)
pheno      = pheno[["SUB_ID", "SITE_ID", "DX_GROUP","FILE_ID"]]        # keep what we need

def path_for(subject, file_id):
    return os.path.join(ROOT_1D, f"{subject}/{file_id}_rois_cc200.1D")


have_file = pheno[["FILE_ID", "SUB_ID"]].apply(
    lambda row: os.path.exists(path_for(row["SUB_ID"], row["FILE_ID"])),
    axis=1
)
pheno     = pheno[have_file]

print(f"✓ Found {len(pheno)} .1D files across {pheno.SITE_ID.nunique()} sites")

# ───────────────────────────────────────────────────────────────────────────────
# 2  Build PyG dataset   (done once, cached in RAM)
# ───────────────────────────────────────────────────────────────────────────────
upper = np.triu_indices(N_ROIS, k=1)
edge_index = np.hstack([np.vstack(upper), np.vstack(upper[::-1])])  # shape (2, 2E)
edge_index = torch.tensor(edge_index, dtype=torch.long)

conn = ConnectivityMeasure(kind="correlation", vectorize=False, discard_diagonal=True)

graphs, labels, sites = [], [], []
for fid, dx, site, sub in pheno[["FILE_ID", "DX_GROUP", "SITE_ID","SUB_ID"]].itertuples(index=False):
    ts = np.loadtxt(path_for(sub, fid))           # shape: T × R
    ts = (ts - ts.mean(0)) / ts.std(0, ddof=1)       # z-scale time x ROI

    if np.isnan(ts).any():
        print("Skipping subject due to NaNs after normalization")
        continue
    assert not np.isnan(ts).any(), "Input contains NaNs"

    C  = conn.fit_transform([ts])[0]
    Z  = np.arctanh(np.clip(C, -0.999, 0.999))
    Z  = np.abs(Z)                           # << magnitude only
    mask = np.argsort(Z[upper])[-int(0.2*len(upper[0])):]   # top-20 % edges

    edge_index = torch.tensor(
        np.vstack([upper[0][mask], upper[1][mask]]), dtype=torch.long)
    edge_index = torch.cat([edge_index, edge_index.flip(0)], 1)
    edge_attr  = torch.tensor(Z[upper][mask], dtype=torch.float32).repeat(2)

    assert edge_attr.shape[0] == edge_index.shape[1], "Edge attributes must match edge index size"

    g = Data(
        x=torch.ones((N_ROIS, 1)),   # trivial node feature
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor([1 if dx == 1 else 0], dtype=torch.long),
        site=site
    )
    graphs.append(g); labels.append(dx); sites.append(site)


class AbideGraphDataset(InMemoryDataset):
    def __init__(self, data_list):
        super().__init__('.')
        self.data, self.slices = self.collate(data_list)

dataset = AbideGraphDataset(graphs)

# ───────────────────────────────────────────────────────────────────────────────
# 3  Simple 2-layer GCN model
# ───────────────────────────────────────────────────────────────────────────────
class GCN(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.conv1 = GCNConv(1, hidden, add_self_loops=False)
        self.conv2 = GCNConv(hidden, hidden, add_self_loops=False)
        self.cls   = nn.Linear(hidden, 2)
    def forward(self, data):
        x, ei, ew, batch = data.x, data.edge_index, data.edge_attr, data.batch
        # print("edge_index shape:", ei.shape)
        # print("edge_weight shape:", ew.shape)
        # print("num_edges (edge_index):", ei.size(1))
        # print("num_edges (edge_weight):", ew.numel())
        x = self.conv1(x, ei, ew).relu()
        x = self.conv2(x, ei, ew).relu()
        x = global_mean_pool(x, batch)
        return self.cls(x)

# ───────────────────────────────────────────────────────────────────────────────
# 4  Leave-site-out training & evaluation
# ───────────────────────────────────────────────────────────────────────────────
logo = LeaveOneGroupOut()
groups = np.array(sites)

def run_fold(train_idx, test_idx, fold_site):
    # loaders
    train_loader = DataLoader(dataset[train_idx], batch_size=BATCH, shuffle=True)
    test_loader  = DataLoader(dataset[test_idx],  batch_size=BATCH)

    model = GCN().to('cpu')
    optim = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3) # AdamW is better for GNNs
    train_y = np.array([g.y.item() for g in dataset[train_idx]])
    class_weights = torch.tensor([
        (train_y == 1).sum() / len(train_y),   # weight for CTL (label 0)
        (train_y == 0).sum() / len(train_y)    # weight for ASD (label 1)
    ], dtype=torch.float32)

    crit  = nn.CrossEntropyLoss(weight=class_weights)

    for epoch in range(EPOCHS):
        print(f"Epoch {epoch+1}/{EPOCHS} - Training on {len(train_idx)} samples from site {fold_site}")
        if epoch % 10 == 0:
            print(f"Learning rate: {optim.param_groups[0]['lr']:.6f}")
        model.train()
        for batch in train_loader:
            optim.zero_grad() # reset gradients
            out = model(batch)
            loss = crit(out, batch.y)
            loss.backward(); 
            optim.step() # update weights

    # inference
    model.eval(); y_true, y_prob = [], []
    with torch.no_grad():
        for batch in test_loader:
            out = model(batch)                 # (n, 2)
            prob = out.softmax(1)[:, 1]
            y_true.extend(batch.y.cpu().numpy())
            y_prob.extend(prob.cpu().numpy())

    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    ba  = balanced_accuracy_score(y_true, y_pred)
    print(f"true labels: {np.unique(y_true, return_counts=True)}, predicted labels: {np.unique(y_pred, return_counts=True)}")
    mask = ~np.isnan(y_prob)


    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
  
    auc = roc_auc_score(y_true[mask], y_prob[mask])
    print(f"{fold_site:<10s}  BA={ba:.3f}  AUROC={auc:.3f}  n={len(test_idx)}")
    return ba, auc

all_ba, all_auc = [], []
for train_idx, test_idx in logo.split(np.arange(len(dataset)), labels, groups):
    fold_site = groups[test_idx][0]
    ba, auc = run_fold(train_idx, test_idx, fold_site)
    all_ba.append(ba); all_auc.append(auc)

print("\n=== Overall ===")
print(f"Balanced accuracy {np.mean(all_ba):.3f} ± {np.std(all_ba):.3f}")
print(f"AUROC           {np.mean(all_auc):.3f} ± {np.std(all_auc):.3f}")