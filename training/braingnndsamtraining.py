from dsamcomponents.utils import EarlyStopping
from utils import accuracy, TotalMeter, count_params, isfloat
import torch
import numpy as np
from pathlib import Path
import torch.nn.functional as F
from sklearn.metrics import roc_curve, precision_recall_curve, f1_score
from sklearn.metrics import precision_recall_fscore_support, classification_report
from sklearn.metrics import roc_auc_score
from utils import continus_mixup_data
import wandb
from omegaconf import DictConfig
from typing import List
import torch.utils.data as utils
from components import LRScheduler
import logging
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, precision_recall_curve
from torch.cuda.amp import autocast, GradScaler
import copy
import os
import torch.nn as nn
import math

class BrainGNNDSAMTrain:

    def __init__(self, cfg: DictConfig,
                 model: torch.nn.Module,
                 optimizers: List[torch.optim.Optimizer],
                 lr_schedulers: List[LRScheduler],
                 dataloaders: List[utils.DataLoader],
                 logger: logging.Logger) -> None:

        EPS = 1e-10
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.config = cfg
        self.logger = logger
        self.model = model
        self.logger.info(f'#model params: {count_params(self.model)}')
        self.train_dataloader, self.val_dataloader, self.test_dataloader = dataloaders
        self.epochs = cfg.training.epochs
        self.total_steps = cfg.total_steps
        self.optimizers = optimizers
        self.lr_schedulers = lr_schedulers

        # task + site losses
        class_weights = torch.tensor([1.0, 1.2], dtype=torch.float32).to(self.device)
        # self.loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights, reduction="mean")
        self.loss_fn = torch.nn.CrossEntropyLoss(reduction="mean", label_smoothing=0.05)
        self.site_loss_fn = torch.nn.CrossEntropyLoss(reduction="mean")

        # inverse-frequency site weights with a safety cap
        w_site = self._compute_site_weights()
        if w_site is not None:
            w_cap = getattr(cfg.training, "site_weight_cap", 4.0)
            w_site = torch.clamp(w_site, max=w_cap)
            self.site_loss_fn = torch.nn.CrossEntropyLoss(weight=w_site, reduction="mean")
            try:
                wandb.log({
                    "site_w_min": w_site.min().item(),
                    "site_w_max": w_site.max().item(),
                    "site_w_mean": w_site.mean().item(),
                })
            except Exception:
                pass

        # gentler domain strength; warmup ~5–8
        self.lambda_max = getattr(cfg.training, "lambda_max", 0.02)
        self.warmup_epochs = getattr(cfg.training, "warmup_epochs", 6)
        self.domain_schedule = getattr(cfg.training, "domain_schedule", "cosine")  # "cosine" | "logistic"

        # threshold calibration knobs (bias toward recall)
        self.best_threshold = 0.5
        self.threshold_metric = getattr(cfg.training, "threshold_metric", "target_sens")  # "balanced_accuracy" | "target_sens" | "youden"
        self.target_sensitivity = getattr(cfg.training, "target_sensitivity", 0.80)

        # temperature for calibration (fitted on val)
        self.temperature = torch.tensor(1.0, device=self.device)

        self.save_path = Path(cfg.log_path) / cfg.unique_id
        self.save_learnable_graph = cfg.save_learnable_graph
        self.identity_matrix = torch.eye(self.config.model.num_nodes, device=device)
        self.save_model = True

        self.init_meters()

    def init_meters(self):
        self.train_loss, self.val_loss,\
            self.test_loss, self.train_accuracy,\
            self.val_accuracy, self.test_accuracy = [
                TotalMeter() for _ in range(6)]

    def reset_meters(self):
        for meter in [self.train_accuracy, self.val_accuracy,
                      self.test_accuracy, self.train_loss,
                      self.val_loss, self.test_loss]:
            meter.reset()

    # ---------- BrainGNN regularizers ----------

    def _get_reg_lambdas(self):
        m = getattr(self.config, "model", None)
        lamb0 = getattr(m, "lamb0", 1.0)
        # gentler defaults unless overridden in cfg
        lamb1 = getattr(m, "lamb1", 0.10)   
        lamb2 = getattr(m, "lamb2", 0.10)   
        lamb3 = getattr(m, "lamb3", 0.08)   
        lamb4 = getattr(m, "lamb4", 0.08)
        return lamb0, lamb1, lamb2, lamb3, lamb4

    def topk_loss(self, s, ratio):
        EPS = 1e-6
        s = s.clamp(EPS, 1 - EPS).sort(dim=1).values
        ratio = min(ratio, 1 - ratio)  # symmetry
        k = max(1, int(s.size(1) * ratio))
        pos = -torch.log(s[:, -k:]).mean()
        neg = -torch.log(1 - s[:, :k]).mean()
        return pos + neg

    def braingnn_loss(self, allpools, scores, loss_c, lambs, reg_scale: float = 1.0):
        """
        loss_c: scalar main CE loss
        scores: list of (B, N_l) tensors in [0,1] (already sigmoid'ed by Network.forward)
        allpools: [pool1, pool2]
        lambs: (lamb0..lamb4)
        reg_scale: ramp for regularizers (0->1)
        """
        lamb0, lamb1, lamb2, lamb3, lamb4 = lambs
        loss_pools, loss_tpks = [], []

        for i, module in enumerate(allpools):
            s_i = scores[i]                          # shape (B, N_l)
            # Unit loss on pooling weights
            module_params = [p for _, p in module.named_parameters() if p.requires_grad]
            loss_pools.append((torch.norm(module_params[0], p=2) - 1) ** 2)
            # Top-K regularizer on scores
            ratio = getattr(self.config.model, "bgnnratio", 0.5)
            loss_tpks.append(self.topk_loss(s_i, ratio))

        # Slow warm-up for regs (avoid dominating early)
        loss = (
            lamb0 * loss_c
            + (reg_scale * lamb1) * loss_pools[0]
            + (reg_scale * lamb2) * loss_pools[1]
            + (reg_scale * lamb3) * loss_tpks[0]
            + (reg_scale * lamb4) * loss_tpks[1]
        )

        components = {
            "loss_cls": loss_c.detach(),
            "loss_pool1": loss_pools[0].detach(),
            "loss_pool2": loss_pools[1].detach(),
            "loss_topk1": loss_tpks[0].detach(),
            "loss_topk2": loss_tpks[1].detach(),
        }
        return loss, components

    # ---------- Site weighting ----------

    def _compute_site_weights(self):
        if not getattr(self.model, "use_site_adv", False):
            return None
        n_sites = getattr(self.config.dataset, "n_sites", None)
        counts = None
        for batch in self.train_dataloader:
            if not hasattr(batch, "site"):
                continue
            s = batch.site.view(-1).cpu().numpy().astype(int)
            if counts is None:
                if n_sites is None:
                    n_sites = int(s.max()) + 1
                counts = np.zeros(n_sites, dtype=np.int64)
            if len(counts) < n_sites:
                counts = np.pad(counts, (0, n_sites - len(counts)))
            counts += np.bincount(s, minlength=n_sites)
        if counts is None:
            return None
        counts = np.maximum(counts, 1)
        weights = counts.sum() / (len(counts) * counts.astype(np.float32))
        return torch.tensor(weights, dtype=torch.float32, device=self.device)

    # ---------- Calibration helpers ----------

    @torch.no_grad()
    def _collect_probs_labels(self, dataloader):
        self.model.eval()
        probs, labels = [], []
        for data in dataloader:
            batch_size = len(data.y)
            pseudo = self.identity_matrix.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, self.identity_matrix.shape[-1])
            data.pos = pseudo
            logits, _, _, _, _, _, _ = self.model(
                data,
                data.x.to(self.device, non_blocking=True),
                data.edge_index.to(self.device, non_blocking=True),
                data.edge_attr.to(self.device, non_blocking=True) if data.edge_attr is not None else None,
                data.pearson_corr,
                data.pos,
                data.batch.to(self.device, non_blocking=True),
            )
            # apply temperature for evaluation probabilities
            logits = torch.nan_to_num(logits) / self.temperature.clamp(min=0.05, max=10.0)
            p = F.softmax(logits, dim=1)[:, 1]
            probs.append(p.detach().cpu())
            labels.append(data.y.view(-1).cpu().long())
        return torch.cat(probs).numpy(), torch.cat(labels).numpy()

    @torch.no_grad()
    def _collect_logits_labels(self, dataloader):
        self.model.eval()
        logits_all, labels_all = [], []
        for data in dataloader:
            bs = len(data.y)
            pseudo = self.identity_matrix.unsqueeze(0).expand(bs, -1, -1).reshape(-1, self.identity_matrix.shape[-1])
            data.pos = pseudo
            logits, _, _, _, _, _, _ = self.model(
                data,
                data.x.to(self.device, non_blocking=True),
                data.edge_index.to(self.device, non_blocking=True),
                data.edge_attr.to(self.device, non_blocking=True) if data.edge_attr is not None else None,
                data.pearson_corr,
                data.pos,
                data.batch.to(self.device, non_blocking=True),
            )
            logits_all.append(torch.nan_to_num(logits).detach())
            labels_all.append(data.y.view(-1).to(self.device).long())
        return torch.cat(logits_all, dim=0), torch.cat(labels_all, dim=0)

    def _fit_temperature(self):
        """Temperature scaling on validation logits via NLL."""
        logits, labels = self._collect_logits_labels(self.val_dataloader)
        T = torch.nn.Parameter(torch.ones(1, device=self.device))
        opt = torch.optim.LBFGS([T], lr=0.1, max_iter=50)
        nll = torch.nn.CrossEntropyLoss()

        def closure():
            opt.zero_grad()
            loss = nll(logits / T.clamp(min=0.05, max=10.0), labels)
            loss.backward()
            return loss

        opt.step(closure)
        self.temperature = T.detach().clamp(0.05, 10.0)
        try:
            wandb.log({"temperature": float(self.temperature.item())})
        except Exception:
            pass

    # ---------- Thresholding ----------

    def _find_best_threshold(self, probs, labels, metric=None, target_sens=None):
        """
        metric: "balanced_accuracy" | "target_sens" | "youden"
        """
        metric = metric or self.threshold_metric
        fpr, tpr, thr = roc_curve(labels, probs)

        if metric == "balanced_accuracy":
            ba = 0.5 * (tpr + (1.0 - fpr))
            return float(thr[np.argmax(ba)])

        if metric == "target_sens":
            ts = self.target_sensitivity if target_sens is None else float(target_sens)
            i = int(np.argmin(np.abs(tpr - ts)))
            return float(thr[i])

        # default: Youden J
        j = tpr - fpr
        return float(thr[np.argmax(j)])

    # ---------- Domain schedule ----------

    def dann_lambda(self, progress, gamma=10.0):
        # progress in [0,1]
        return float(2.0 / (1.0 + math.exp(-gamma * progress)) - 1.0)

    def _domain_weight(self, progress, gamma=10.0):
        progress = min(1.0, max(0.0, progress))
        if self.domain_schedule == "cosine":
            return float(0.5 * (1.0 - math.cos(math.pi * progress)))
        return self.dann_lambda(progress, gamma=gamma)

    # ---------- Train/Test loops ----------

    def train_per_epoch(self, optimizer, lr_scheduler, epoch):
        self.model.train()
        print("++++++++++++train_per_epoch++++++++++++++")

        # slow warm-up for BrainGNN regularizers (avoid overpowering early)
        reg_scale = min(1.0, epoch / 20.0)
        try:
            wandb.log({"reg_scale": reg_scale})
        except Exception:
            pass
        lambs = self._get_reg_lambdas()

        for data in self.train_dataloader:
            batch_size = len(data.y)

            # DANN schedule by global step
            self.current_step += 1
            if self.current_step < self.total_steps:
                lr_scheduler.update(optimizer=optimizer, step=self.current_step)
            progress = self.current_step / float(self.total_steps)
            dann_raw = self._domain_weight(progress)                 # ∈ [0,1]
            lambda_site = self.lambda_max * dann_raw                 # scaled CE weight
            if getattr(self.model, "use_site_adv", False):
                self.model.grl.lambd = dann_raw                      # GRL strength only
                try:
                    wandb.log({"lambda_site": lambda_site, "progress": progress, "epoch": epoch})
                except Exception:
                    pass

            # build pos on-device
            pseudo = self.identity_matrix.unsqueeze(0).expand(batch_size, -1, -1)\
                        .reshape(-1, self.identity_matrix.shape[-1])
            data.pos = pseudo

            # move tensors
            time_series = data.x.to(self.device, non_blocking=True)
            node_feature = data.pearson_corr.to(self.device, non_blocking=True)
            label       = data.y.to(self.device, non_blocking=True).long().squeeze()
            edge_index  = data.edge_index.to(self.device, non_blocking=True)
            edge_attr   = data.edge_attr.to(self.device, non_blocking=True) if data.edge_attr is not None else None
            batch       = data.batch.to(self.device, non_blocking=True)
            site_label  = data.site.to(self.device, non_blocking=True).long().squeeze()

            optimizer.zero_grad()

            # forward
            logits, site_logits, h, allpools, scores, sfnc_matrix, attention_weights = \
                self.model(data, time_series, edge_index, edge_attr, node_feature, data.pos, batch)
            logits = torch.nan_to_num(logits)

            # main loss (uncalibrated logits for training)
            loss_c = self.loss_fn(logits, label)

            # BrainGNN regs with warm-up
            loss_bgnn, comps = self.braingnn_loss(allpools, scores, loss_c, lambs, reg_scale=reg_scale)

            # stronger batch-quality check for site loss (≥ 4 unique sites) + warmup
            use_site = (
                getattr(self.model, "use_site_adv", False)
                and site_logits is not None
                and epoch >= self.warmup_epochs
                and torch.unique(site_label).numel() >= 4
            )
            if use_site:
                raw_site_loss = self.site_loss_fn(site_logits, site_label)
                # gradient balancing to keep domain grads in check
                with torch.no_grad():
                    alpha = (loss_c.detach() / (raw_site_loss.detach() + 1e-8)).clamp(0.2, 5.0)
                loss_site = alpha * raw_site_loss
            else:
                raw_site_loss = torch.tensor(0.0, device=self.device)
                loss_site = torch.tensor(0.0, device=self.device)
                alpha = torch.tensor(1.0, device=self.device)

            loss = loss_bgnn + lambda_site * loss_site
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5)
            optimizer.step()

            # logging
            self.train_loss.update_with_weight(loss.item(), label.shape[0])
            top1 = accuracy(logits, label)[0]
            self.train_accuracy.update_with_weight(top1, label.shape[0])

            # component logging + domain entropy
            try:
                if site_logits is not None:
                    p_site = F.softmax(site_logits.detach(), dim=1)
                    ent = -(p_site * (p_site.clamp_min(1e-8)).log()).sum(dim=1).mean()
                else:
                    ent = torch.tensor(float('nan'))
                wandb.log({
                    "loss_cls": comps["loss_cls"].item(),
                    "loss_pool1": comps["loss_pool1"].item(),
                    "loss_pool2": comps["loss_pool2"].item(),
                    "loss_topk1": comps["loss_topk1"].item(),
                    "loss_topk2": comps["loss_topk2"].item(),
                    "site_loss_raw": raw_site_loss.item() if use_site else 0.0,
                    "site_loss_bal": loss_site.item() if use_site else 0.0,
                    "site_entropy": ent.item() if torch.isfinite(ent) else None,
                })
            except Exception:
                pass

            if use_site:
                site_acc = accuracy(site_logits, site_label)[0]
                try:
                    wandb.log({"site_acc_train": site_acc})
                except Exception:
                    pass
                print(f"loss_task: {loss_c.item():.4f}  loss_site_raw: {raw_site_loss.item():.4f} "
                      f"alpha:{alpha:.3f}  lambda:{lambda_site:.3f}  "
                      f"loss_bgnn:{loss_bgnn.item():.4f}  total:{loss.item():.4f}  epoch:{epoch}")
            else:
                print(f"loss_task: {loss_c.item():.4f}  (no/skip site loss)  "
                      f"loss_bgnn:{loss_bgnn.item():.4f}  total:{loss.item():.4f}  epoch:{epoch}")

    def test_per_epoch(self, dataloader, loss_meter, acc_meter, threshold: float = 0.5):
        print(f"++++++++++++test_per_epoch++++++++++++++")
        labels = []
        result = []
        self.model.eval()

        metrics_dict = {'loss': [], 'f1': [], 'auc': 0, 'specificity': [], 'sensitivity': [], 'ACC': []}

        # site metrics (aggregated only when meaningful)
        track_site = getattr(self.model, "use_site_adv", False)
        site_acc_meter = TotalMeter() if track_site else None
        site_batches_used = 0

        for data in dataloader:
            batch_size = len(data.y)
            pseudo = self.identity_matrix.unsqueeze(0).expand(batch_size, -1, -1).reshape(
                -1, self.identity_matrix.shape[-1]
            )
            data.pos = pseudo

            time_series = data.x.to(self.device, non_blocking=True)
            node_feature = data.pearson_corr.to(self.device, non_blocking=True)
            label = data.y.to(self.device, non_blocking=True)
            edge_index = data.edge_index.to(self.device, non_blocking=True)
            edge_attr = data.edge_attr.to(self.device, non_blocking=True) if data.edge_attr is not None else None
            pseudo_torch = data.pos
            batch = data.batch.to(self.device, non_blocking=True)

            site_label = None
            if track_site and hasattr(data, "site"):
                site_label = data.site.to(self.device, non_blocking=True).long().squeeze()

            with torch.no_grad():
                logits, site_logits, h, _, _, sfnc_matrix, attention_weights = \
                    self.model(data, time_series, edge_index, edge_attr, node_feature, pseudo_torch, batch)

                logits = torch.nan_to_num(logits)
                label  = label.long().squeeze()

                # keep CE loss uncalibrated
                loss = self.loss_fn(logits, label)

            # argmax accuracy (legacy)
            loss_meter.update_with_weight(loss.item(), label.shape[0])
            top1 = accuracy(logits, label)[0]
            acc_meter.update_with_weight(top1, label.shape[0])

            # calibrated probabilities for thresholding metrics
            eval_logits = logits / self.temperature.clamp(min=0.05, max=10.0)
            probs = F.softmax(eval_logits, dim=1)[:, 1].tolist()
            result += probs
            labels += label.tolist()

            if track_site and (site_logits is not None) and (site_label is not None):
                unique_sites = torch.unique(site_label)
                if unique_sites.numel() >= 2:
                    site_logits = torch.nan_to_num(site_logits)
                    site_top1 = accuracy(site_logits, site_label)[0]
                    site_acc_meter.update_with_weight(site_top1, site_label.shape[0])
                    site_batches_used += 1

        # thresholded metrics
        auc = roc_auc_score(labels, result)
        labels_np = np.array(labels)
        preds_np  = (np.array(result) >= threshold).astype(np.int32)

        acc_thr = float((preds_np == labels_np).mean())

        tp = np.sum((preds_np == 1) & (labels_np == 1))
        fn = np.sum((preds_np == 0) & (labels_np == 1))
        tn = np.sum((preds_np == 0) & (labels_np == 0))
        fp = np.sum((preds_np == 1) & (labels_np == 0))

        sens = tp / (tp + fn + 1e-8)  # recall for class 1
        spec = tn / (tn + fp + 1e-8)  # recall for class 0
        ba   = 0.5 * (sens + spec)

        metric = precision_recall_fscore_support(labels_np, preds_np, average='micro')

        metrics_dict['auc'] = auc
        metrics_dict['loss'] = loss_meter.avg
        metrics_dict['f1'] = metric[2]
        metrics_dict['specificity'] = spec
        metrics_dict['sensitivity'] = sens
        metrics_dict['acc'] = acc_meter.avg            # argmax accuracy (legacy)
        metrics_dict['acc_thr'] = acc_thr              # thresholded accuracy
        metrics_dict['acc_balanced'] = ba              # balanced accuracy

        if track_site:
            metrics_dict['site_acc'] = site_acc_meter.avg if site_batches_used > 0 else None
            metrics_dict['site_batches_used'] = site_batches_used

        # Keep list shape; append BA at the end:
        # [auc] + [precision, recall, f1] + [spec, sens, ba]
        return [auc] + list(metric) + [spec, sens, ba], metrics_dict

    # ---------- Orchestration ----------

    def train(self):
        training_process = []
        self.current_step = 0
        self.model = self.model.to(self.device).float()
        self.logger.info(f"Training on device: {self.device}")
        
        model_name = str(self.config.dataset.name) + str(self.config.model.dynamic) + str(self.config.model.threshold)
        early_stopping = EarlyStopping(patience=40, model_saving_name=model_name)

        # save-by-AUC instead of loss
        best_model_wts = copy.deepcopy(self.model.state_dict())
        best_auc = -1.0

        self.logger.info(self.model)
        for epoch in range(self.epochs):
            self.reset_meters()
            self.train_per_epoch(self.optimizers[0], self.lr_schedulers[0], epoch)

            # evaluate on validation using current threshold
            val_result, val_metrics = self.test_per_epoch(
                self.val_dataloader, self.val_loss, self.val_accuracy, threshold=self.best_threshold
            )

            # per-epoch threshold calibration on validation
            try:
                v_probs, v_labels = self._collect_probs_labels(self.val_dataloader)
                metric = self.threshold_metric
                if metric not in ("target_sens", "balanced_accuracy", "youden"):
                    metric = "balanced_accuracy"
                self.best_threshold = self._find_best_threshold(v_probs, v_labels, metric=metric,target_sens=self.target_sensitivity)
                wandb.log({"best_threshold": self.best_threshold, "epoch": epoch})
            except Exception:
                pass

            early_stopping(val_metrics, self.model)
            if early_stopping.early_stop:
                print("EARLY STOPPING IT")
                break
            
            # save best by Val AUC
            if (epoch > 5) and (val_result[0] > best_auc):
                print("saving best model (by Val AUC)")
                best_auc = val_result[0]
                best_model_wts = copy.deepcopy(self.model.state_dict())
                if self.save_model:
                    torch.save(best_model_wts, os.path.join(Path(os.path.abspath("saved_models/")), model_name))

            self.logger.info(" | ".join([
                f'Epoch[{epoch}/{self.epochs}]',
                f'Train Loss:{self.train_loss.avg: .3f}',
                f'Train Accuracy:{self.train_accuracy.avg: .3f}%',
                f'Val Accuracy:{self.val_accuracy.avg: .3f}%',
                f'Val Loss:{self.val_loss.avg: .3f}',
                f'Val AUC:{val_result[0]:.4f}',
                f'LR:{self.lr_schedulers[0].lr:.4f}'
            ]))

            wandb.log({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy (argmax)": self.train_accuracy.avg,
                "Val Accuracy (argmax)": self.val_accuracy.avg,
                "Val Accuracy (thr)": val_metrics.get("acc_thr", None),
                "Val Balanced Acc": val_metrics.get("acc_balanced", None), 
                "Val Loss": self.val_loss.avg,
                "Val AUC": val_result[0],
                "Val Site Acc": val_metrics.get("site_acc", None),
            })

            training_process.append({
                "Epoch": epoch,
                "Train Loss": self.train_loss.avg,
                "Train Accuracy": self.train_accuracy.avg,
                "Val Accuracy": self.val_accuracy.avg,
                "Val AUC": val_result[0],
                "Val Loss": self.val_loss.avg,
            })

        # Load best model (by AUC)
        self.model.load_state_dict(best_model_wts)

        # Calibrate temperature on validation (after best weights)
        try:
            self._fit_temperature()
        except Exception as _e:
            print(f"[Temperature] skipped: {_e}")

        # Final threshold calibration on validation (with calibrated probs)
        try:
            val_probs, val_labels = self._collect_probs_labels(self.val_dataloader)
            metric = self.threshold_metric
            if metric not in ("target_sens", "balanced_accuracy", "youden"):
                metric = "balanced_accuracy"
            self.best_threshold = self._find_best_threshold(val_probs, val_labels, metric=metric,target_sens=self.target_sensitivity)
            print(f"[Calibration] Using best threshold from validation: {self.best_threshold:.3f}")
            try:
                wandb.log({"best_threshold": self.best_threshold})
            except Exception:
                pass
        except Exception as e:
            print(f"[Calibration] Fallback to 0.5 due to: {e}")
            self.best_threshold = 0.5

        self.reset_meters()
        train_result, train_metrics = self.test_per_epoch(self.train_dataloader, self.train_loss, self.train_accuracy, threshold=self.best_threshold)
        val_result, val_metrics = self.test_per_epoch(self.val_dataloader, self.val_loss, self.val_accuracy, threshold=self.best_threshold)
        test_result, test_metrics = self.test_per_epoch(self.test_dataloader, self.test_loss, self.test_accuracy, threshold=self.best_threshold)

        self.logger.info(" | ".join([
            f'Epoch[{epoch}/{self.epochs}]',
            f'Train Loss:{self.train_loss.avg: .3f}',
            f'Train Accuracy:{self.train_accuracy.avg: .3f}%',
            f'Test Loss:{self.test_loss.avg: .3f}',
            f'Test Accuracy:{self.test_accuracy.avg: .3f}%',
            f'Val AUC:{val_result[0]:.4f}',
            f'Test AUC:{test_result[0]:.4f}',
            f'Test Spec:{test_result[-3]:.4f}',
            f'Test Sen:{test_result[-2]:.4f}',
            f'Test BA:{test_result[-1]:.4f}',
            f'LR:{self.lr_schedulers[0].lr:.6f}'
        ]))

        try:
            wandb.log({
                "Train Loss": self.train_loss.avg,
                "kaiming_fnc": "Final",
                "Final Train Accuracy": self.train_accuracy.avg,
                "Final Test Loss": self.test_loss.avg,
                "Final Test Accuracy": self.test_accuracy.avg,
                "Final Val Acuracy": self.val_accuracy.avg,
                "Final Val AUC": val_result[0],
                "Final Test AUC": test_result[0],
                "Test Specificity":  test_result[-3],
                "Test Sensitivity":  test_result[-2],
                "Test Balanced Acc": test_result[-1],
                "micro F1":          test_result[-4],
                "micro recall":      test_result[-5],
                "micro precision":   test_result[-6],
            })
        except Exception:
            pass

        training_process.append({
            "Epoch": epoch,
            "Final Train Loss": self.train_loss.avg,
            "Final Train Accuracy": self.train_accuracy.avg,
            "Final Test Loss": self.test_loss.avg,
            "Final Test Accuracy": self.test_accuracy.avg,
            "Final Test AUC": test_result[0],
            "Final Test Specificity":  test_result[-3],
            "Final Test Sensitivity":  test_result[-2],
            "Final Test Balanced Acc": test_result[-1],
            "micro F1":          test_result[-4],
            "micro recall":      test_result[-5],
            "micro precision":   test_result[-6],
            "Final Val AUC": val_result[0],
            "Val Loss": self.val_loss.avg,
        })