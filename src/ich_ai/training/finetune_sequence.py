"""Fine-tune the Stage-1 BiGRU sequence head on cached study embeddings + labels.

Why fine-tuning the sequence head works so well on free Colab GPUs:
    1. First, we pass each CT examination ONCE through the pretrained MaxViT-Tiny 2.5D
       encoder and save its `(D, 512)` slice embeddings + `(D, 6)` base logits to a compact
       `.npz` file (~100 KB per study instead of 15–50 MB of DICOMs!).
    2. Then, we fine-tune the 2-layer BiGRU + ClassAttentionPool sequence head (initialized
       from `ianpan/ct-head-hemorrhage-detection/sequence/model.safetensors`) with weighted
       multi-label BCE loss (`[1, 1, 1, 1, 1, 2]`), AdamW, cosine decay, early stopping,
       fixed random seeds, and `.safetensors` checkpointing.
    3. Finally, we fit per-class temperature scaling on the validation set and evaluate once
       on the held-out patient-level test set.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from ich_ai import CLASS_NAMES
from ich_ai.evaluation.metrics import (
    evaluate_multilabel_classification,
    plot_roc_and_pr_curves,
    plot_training_curves,
)
from ich_ai.models.stage1_detector import (
    DEFAULT_BASE_REPO,
    MAX_SEQUENCE_LENGTH,
    SERIES_BLEND_ALPHAS,
    build_sequence_config,
)
from ich_ai.training.calibrate import fit_temperature_scaling

RSNA_CLASS_WEIGHTS = [1.0, 1.0, 1.0, 1.0, 1.0, 2.0]


def seed_everything(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SequenceFeatureDataset(Dataset):
    """Dataset of cached per-study `.npz` files containing Stage-1 embeddings & slice/exam labels."""

    def __init__(self, npz_paths: list[Path], max_len: int = MAX_SEQUENCE_LENGTH) -> None:
        self.paths = [Path(p) for p in npz_paths]
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        data = np.load(self.paths[idx], allow_pickle=True)
        feats = data["pooled_features"].astype(np.float32)       # (D, 512)
        base_logits = data["base_slice_logits"].astype(np.float32)  # (D, 6)
        slice_labels = data["slice_labels"].astype(np.float32)   # (D, 6)
        series_labels = data["series_labels"].astype(np.float32)  # (6,)
        patient_id = str(data["patient_id"]) if "patient_id" in data else self.paths[idx].stem

        orig_len = len(feats)
        if orig_len > self.max_len:
            sel = np.rint(np.linspace(0, orig_len - 1, self.max_len)).astype(np.int64)
            feats = feats[sel]
            base_logits = base_logits[sel]
            slice_labels = slice_labels[sel]
            pos = sel.astype(np.float32) / max(orig_len - 1, 1)
        else:
            pos = np.linspace(0.0, 1.0, num=orig_len, dtype=np.float32)

        return {
            "x": feats,
            "base_logits": base_logits,
            "slice_labels": slice_labels,
            "series_labels": series_labels,
            "position": pos,
            "length": len(feats),
            "patient_id": patient_id,
        }


def collate_sequence_batch(items: list[dict]) -> dict:
    """Pad variable-length CT studies cleanly into a batched dict for the BiGRU."""
    max_t = max(it["length"] for it in items)
    bsz = len(items)
    feat_dim = items[0]["x"].shape[-1]
    n_cls = items[0]["slice_labels"].shape[-1]

    x = torch.zeros((bsz, max_t, feat_dim), dtype=torch.float32)
    base_logits = torch.full((bsz, max_t, n_cls), -20.0, dtype=torch.float32)
    slice_y = torch.zeros((bsz, max_t, n_cls), dtype=torch.float32)
    series_y = torch.zeros((bsz, n_cls), dtype=torch.float32)
    pos = torch.zeros((bsz, max_t), dtype=torch.float32)
    valid_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    lengths = torch.zeros((bsz,), dtype=torch.long)
    patient_ids: list[str] = []

    for i, it in enumerate(items):
        L = it["length"]
        x[i, :L] = torch.from_numpy(it["x"])
        base_logits[i, :L] = torch.from_numpy(it["base_logits"])
        slice_y[i, :L] = torch.from_numpy(it["slice_labels"])
        series_y[i] = torch.from_numpy(it["series_labels"])
        pos[i, :L] = torch.from_numpy(it["position"])
        valid_mask[i, :L] = True
        lengths[i] = L
        patient_ids.append(it["patient_id"])

    return {
        "x": x,
        "base_logits": base_logits,
        "slice_labels": slice_y,
        "series_labels": series_y,
        "position": pos,
        "valid_mask": valid_mask,
        "length": lengths,
        "patient_ids": patient_ids,
    }


@dataclass
class FineTuneConfig:
    epochs: int = 15
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-2
    early_stopping_patience: int = 5
    seed: int = 42
    slice_loss_weight: float = 1.0
    series_loss_weight: float = 0.25
    mil_loss_weight: float = 0.10
    base_repo: str = DEFAULT_BASE_REPO


def finetune_sequence_head(
    train_npz: list[Path],
    val_npz: list[Path],
    output_dir: str | Path,
    *,
    test_npz: list[Path] | None = None,
    config: FineTuneConfig | None = None,
    init_checkpoint: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """Fine-tune the Stage-1 BiGRU sequence head, fit temperature scaling, and save artifacts."""
    from skp.models.classification.ich_sequence import Net as SequenceModel

    cfg = config or FineTuneConfig()
    seed_everything(cfg.seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = SequenceModel(build_sequence_config())
    if init_checkpoint is not None:
        ckpt_path = str(init_checkpoint)
    else:
        ckpt_path = hf_hub_download(repo_id=cfg.base_repo, filename="sequence/model.safetensors")
    model.load_state_dict(load_file(ckpt_path, device="cpu"), strict=True)
    model.to(dev)

    train_loader = DataLoader(
        SequenceFeatureDataset(train_npz),
        batch_size=min(cfg.batch_size, max(len(train_npz), 1)),
        shuffle=True,
        collate_fn=collate_sequence_batch,
    )
    val_loader = DataLoader(
        SequenceFeatureDataset(val_npz),
        batch_size=min(cfg.batch_size, max(len(val_npz), 1)),
        shuffle=False,
        collate_fn=collate_sequence_batch,
    )

    class_w = torch.tensor(RSNA_CLASS_WEIGHTS, dtype=torch.float32, device=dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=1e-6)
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    def _compute_loss(out: dict, batch: dict) -> torch.Tensor:
        vmask = batch["valid_mask"].to(dev)
        slice_y = batch["slice_labels"].to(dev)
        series_y = batch["series_labels"].to(dev)

        s_loss_raw = bce_none(out["slice_logits"], slice_y) * class_w
        s_loss = (s_loss_raw * vmask.unsqueeze(-1)).sum() / (vmask.sum() * class_w.sum()).clamp(min=1.0)
        e_loss = (bce_none(out["series_logits"], series_y) * class_w).mean()
        m_loss = (bce_none(out["mil_logits"], series_y) * class_w).mean()
        return (
            cfg.slice_loss_weight * s_loss
            + cfg.series_loss_weight * e_loss
            + cfg.mil_loss_weight * m_loss
        )

    @torch.inference_mode()
    def _collect_eval(loader: DataLoader) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        model.eval()
        losses, all_logits, all_targets, all_pats = [], [], [], []
        series_alpha = SERIES_BLEND_ALPHAS.to(dev)
        for batch in loader:
            dev_batch = {
                k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
            out = model(dev_batch)
            losses.append(float(_compute_loss(out, batch).item()))
            base_p = dev_batch["base_logits"].sigmoid().amax(dim=1).clamp(1e-6, 1.0 - 1e-6)
            blended_logits = (1.0 - series_alpha) * torch.logit(base_p) + series_alpha * out["series_logits"]
            all_logits.append(blended_logits.cpu().numpy())
            all_targets.append(batch["series_labels"].numpy())
            all_pats.extend(batch["patient_ids"])
        return (
            float(np.mean(losses)) if losses else float("nan"),
            np.concatenate(all_logits, axis=0),
            np.concatenate(all_targets, axis=0),
            np.asarray(all_pats),
        )

    best_score = -1.0
    best_val_loss = float("inf")
    bad_epochs = 0
    best_ckpt = out_dir / "sequence_finetuned.safetensors"
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            dev_batch = {
                k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)
            out = model(dev_batch)
            loss = _compute_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        scheduler.step()

        val_loss, val_logits, val_targets, _ = _collect_eval(val_loader)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_metrics = evaluate_multilabel_classification(val_targets, val_probs)
        val_auc = val_metrics["macro_roc_auc"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(train_losses)), 5),
                "val_loss": round(val_loss, 5),
                "val_macro_roc_auc": None if np.isnan(val_auc) else round(float(val_auc), 5),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )

        # Prefer higher macro ROC-AUC when defined; fall back to lower validation loss on tiny sets.
        improved = (not np.isnan(val_auc) and val_auc > best_score) or (
            np.isnan(val_auc) and val_loss < best_val_loss
        )
        if improved:
            best_score = val_auc if not np.isnan(val_auc) else best_score
            best_val_loss = min(best_val_loss, val_loss)
            bad_epochs = 0
            save_file(model.state_dict(), str(best_ckpt))
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                break

    # Reload best weights, fit temperature scaling on validation set, evaluate on test set if given.
    model.load_state_dict(load_file(str(best_ckpt), device="cpu"), strict=True)
    model.to(dev)
    _, best_val_logits, best_val_targets, best_val_pats = _collect_eval(val_loader)
    cal_cfg, cal_report = fit_temperature_scaling(
        best_val_logits,
        best_val_targets,
        source_label=f"rsna_val_n={len(val_npz)}",
    )
    cal_path = cal_cfg.save(out_dir / "calibration.json")

    temps = np.array([cal_cfg.temperatures[c] for c in CLASS_NAMES], dtype=np.float32)
    val_cal_probs = 1.0 / (1.0 + np.exp(-(best_val_logits / temps)))
    val_summary = evaluate_multilabel_classification(
        best_val_targets,
        val_cal_probs,
        thresholds=cal_cfg.thresholds,
        patient_ids=best_val_pats,
    )

    test_summary = None
    if test_npz:
        test_loader = DataLoader(
            SequenceFeatureDataset(test_npz),
            batch_size=min(cfg.batch_size, max(len(test_npz), 1)),
            shuffle=False,
            collate_fn=collate_sequence_batch,
        )
        _, test_logits, test_targets, test_pats = _collect_eval(test_loader)
        test_cal_probs = 1.0 / (1.0 + np.exp(-(test_logits / temps)))
        test_summary = evaluate_multilabel_classification(
            test_targets,
            test_cal_probs,
            thresholds=cal_cfg.thresholds,
            patient_ids=test_pats,
            n_bootstrap=200 if len(test_npz) >= 20 else 0,
        )

    curves_path = plot_training_curves(
        history, out_dir / "training_curves.png", title="Stage-1 BiGRU Fine-Tuning"
    )
    roc_pr_path = None
    if test_npz:
        roc_pr_path = str(
            plot_roc_and_pr_curves(
                test_targets,
                test_cal_probs,
                out_dir / "test_roc_pr.png",
                title_prefix="Stage-1 Held-Out Test",
            )
        )

    result = {
        "config": asdict(cfg),
        "n_train": len(train_npz),
        "n_val": len(val_npz),
        "n_test": len(test_npz) if test_npz else 0,
        "checkpoint": str(best_ckpt),
        "calibration_path": str(cal_path),
        "training_curves_plot": str(curves_path),
        "test_roc_pr_plot": roc_pr_path,
        "calibration_report": cal_report,
        "val_metrics": val_summary,
        "test_metrics": test_summary,
        "history": history,
    }
    (out_dir / "finetune_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
