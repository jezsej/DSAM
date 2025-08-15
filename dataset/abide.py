import numpy as np
import nilearn.datasets as datasets
import torch
from torch_geometric.data import Data
from .preprocess import StandardScaler
from .atlases.abide_ts_dataset import ABIDEDataset
from omegaconf import DictConfig, open_dict


def load_abide_data_dsam(cfg: DictConfig):
    
    dataset = ABIDEDataset(root=cfg.dataset.name,
                                time_series_path=cfg.dataset.timeseries,
                                fnc_path=cfg.dataset.fnc,
                                labels_path=cfg.dataset.labels,
                                subject_ids_path=cfg.dataset.subject_ids,
                                site_path=cfg.dataset.site,
                                ados_path=cfg.dataset.ados,
                                threshold=1000,
                                normalisation="roi",
                                time_length=124,
                                num_nodes=200,
                                include_edge_weights=True,
                                transform=None
                              )

    with open_dict(cfg):
        cfg.dataset.node_sz = 200
        cfg.dataset.node_feature_sz = 200
        cfg.dataset.timeseries_sz = dataset.data.x.shape[-1]
    
    print(f"Abide Dataset loaded: {dataset.data}")

    return [], [], [], dataset



def load_abide_data(cfg: DictConfig):

    data = np.load(cfg.dataset.path, allow_pickle=True).item()
    final_timeseires = data["timeseires"]
    final_pearson = data["corr"]
    labels = data["label"]
    site = data['site']

    scaler = StandardScaler(mean=np.mean(
        final_timeseires), std=np.std(final_timeseires))

    final_timeseires = scaler.transform(final_timeseires)

    final_timeseires, final_pearson, labels = [torch.from_numpy(
        data).float() for data in (final_timeseires, final_pearson, labels)]

    with open_dict(cfg):

        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
        cfg.dataset.timeseries_sz = final_timeseires.shape[2]

    return final_timeseires, final_pearson, labels, site