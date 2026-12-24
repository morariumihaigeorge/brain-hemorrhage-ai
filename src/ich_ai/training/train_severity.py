"""Train and evaluate the Stage-2 `SeveritySequenceHead` on real radiological severity labels.

Supported multi-task ground truth (missing targets per scan are masked automatically):
    1. Real 3D hematoma volume in mL (computed from radiologist NIfTI masks in RSNA MIRA
       Dataset 11, PhysioNet CT-ICH, HemSeg-500, or Seg-CQ500) ->
       - Continuous volume regression: Huber loss on `log1p(volume_ml)`
       - Ordinal volumetric severity tier: Cross-Entropy on `0 (<10 mL) / 1 (10-30 mL) / 2 (>=30 mL)`
    2. Radiological mass effect & midline shift (from CQ500 3-radiologist consensus `reads.csv`) ->
       - Multi-label BCE on `[mass_effect, midline_shift]`.

Never train on fabricated severity labels! Every label must originate from real radiologist
masks or consensus reads.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file
from torch.utils.data import DataLoader, Dataset

from ich_ai.evaluation.metrics import (
    binary_classification_metrics,
    evaluate_severity_predictions,
)
from ich_ai.models.stage2_severity import SeveritySequenceHead
from ich_ai.training.finetune_sequence import seed_everything


def compute_ground_truth_volume_ml(
    mask_3d: np.ndarray,
    spacing_mm: tuple[float, float, float],
    *,
    positive_labels: tuple[int, ...] | None = None,
) -> float:
    """Compute exact physical hemorrhage volume (mL) from a 3D radiologist segmentation mask."""
    arr = np.asarray(mask_3d)
    if positive_labels is not None:
        bin_mask = np.isin(arr, positive_labels)
    else:
        bin_mask = arr > 0
    dz, dy, dx = spacing_mm
    return float(bin_mask.sum() * (dz * dy * dx) / 1000.0)


def volume_ml_to_tier(volume_ml: float, mild_max_ml: float = 10.0, severe_min_ml: float = 30.0) -> int:
    """Map physical hematoma volume (mL) to clinical tier: 0=Mild, 1=Moderate, 2=Severe."""
    if volume_ml >= severe_min_ml:
        return 2
    if volume_ml >= mild_max_ml:
        return 1
    return 0


class SeverityFeatureDataset(Dataset):
    """Dataset of `.npz` study bundles with Stage-1 embeddings + optional severity ground truth."""

    def __init__(self, npz_paths: list[Path], max_len: int = 64) -> None:
        self.paths = [Path(p) for p in npz_paths]
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict:
        d = np.load(self.paths[idx], allow_pickle=True)
        emb = d["pooled_features"].astype(np.float32)
        s_log = d["slice_logits"].astype(np.float32)
        orig_len = len(emb)
        if orig_len > self.max_len:
            sel = np.rint(np.linspace(0, orig_len - 1, self.max_len)).astype(np.int64)
            emb = emb[sel]
            s_log = s_log[sel]
            pos = sel.astype(np.float32) / max(orig_len - 1, 1)
        else:
            pos = np.linspace(0.0, 1.0, num=orig_len, dtype=np.float32)

        voxel_vol_ml = float(d["voxel_volume_ml"]) if "voxel_volume_ml" in d else 0.00125
        volume_ml = float(d["gt_volume_ml"]) if "gt_volume_ml" in d else -1.0
        tier = int(d["gt_severity_tier"]) if "gt_severity_tier" in d else (
            volume_ml_to_tier(volume_ml) if volume_ml >= 0.0 else -1
        )
        mass_effect = float(d["gt_mass_effect"]) if "gt_mass_effect" in d else -1.0
        midline_shift = float(d["gt_midline_shift"]) if "gt_midline_shift" in d else -1.0

        return {
            "emb": emb,
            "s_log": s_log,
            "pos": pos,
            "length": len(emb),
            "log_voxel_vol": float(np.log1p(voxel_vol_ml * 1000.0)),
            "volume_ml": volume_ml,
            "tier": tier,
            "critical": np.array([mass_effect, midline_shift], dtype=np.float32),
        }


def collate_severity_batch(items: list[dict]) -> dict:
    max_t = max(it["length"] for it in items)
    bsz = len(items)
    emb = torch.zeros((bsz, max_t, 512), dtype=torch.float32)
    s_log = torch.zeros((bsz, max_t, 6), dtype=torch.float32)
    pos = torch.zeros((bsz, max_t), dtype=torch.float32)
    vmask = torch.zeros((bsz, max_t), dtype=torch.bool)
    lv = torch.zeros((bsz, 1), dtype=torch.float32)
    vol = torch.zeros((bsz,), dtype=torch.float32)
    tier = torch.full((bsz,), -1, dtype=torch.long)
    crit = torch.full((bsz, 2), -1.0, dtype=torch.float32)

    for i, it in enumerate(items):
        L = it["length"]
        emb[i, :L] = torch.from_numpy(it["emb"])
        s_log[i, :L] = torch.from_numpy(it["s_log"])
        pos[i, :L] = torch.from_numpy(it["pos"])
        vmask[i, :L] = True
        lv[i, 0] = it["log_voxel_vol"]
        vol[i] = it["volume_ml"]
        tier[i] = it["tier"]
        crit[i] = torch.from_numpy(it["critical"])

    return {
        "emb": emb,
        "s_log": s_log,
        "pos": pos,
        "vmask": vmask,
        "lv": lv,
        "vol": vol,
        "tier": tier,
        "crit": crit,
    }


@dataclass
class SeverityTrainConfig:
    epochs: int = 30
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-2
    early_stopping_patience: int = 7
    seed: int = 42


def train_severity_head(
    train_npz: list[Path],
    val_npz: list[Path],
    output_dir: str | Path,
    *,
    config: SeverityTrainConfig | None = None,
    device: str | None = None,
) -> dict:
    """Train the Stage-2 multi-task severity head and save the best `.safetensors` checkpoint."""
    cfg = config or SeverityTrainConfig()
    seed_everything(cfg.seed)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    model = SeveritySequenceHead().to(dev)
    train_loader = DataLoader(
        SeverityFeatureDataset(train_npz),
        batch_size=min(cfg.batch_size, max(len(train_npz), 1)),
        shuffle=True,
        collate_fn=collate_severity_batch,
    )
    val_loader = DataLoader(
        SeverityFeatureDataset(val_npz),
        batch_size=min(cfg.batch_size, max(len(val_npz), 1)),
        shuffle=False,
        collate_fn=collate_severity_batch,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(cfg.epochs, 1), eta_min=1e-6)
    ce_loss = nn.CrossEntropyLoss()
    huber_loss = nn.SmoothL1Loss()
    bce_none = nn.BCEWithLogitsLoss(reduction="none")

    def _masked_loss(out: dict, batch: dict) -> torch.Tensor:
        total = torch.tensor(0.0, device=dev)
        active = 0

        tier_y = batch["tier"].to(dev)
        tier_mask = tier_y >= 0
        if torch.any(tier_mask):
            total = total + ce_loss(out["severity_tier_logits"][tier_mask], tier_y[tier_mask])
            active += 1

        vol_y = batch["vol"].to(dev)
        vol_mask = vol_y >= 0.0
        if torch.any(vol_mask):
            total = total + huber_loss(out["log_volume_ml"][vol_mask], torch.log1p(vol_y[vol_mask]))
            active += 1

        crit_y = batch["crit"].to(dev)
        crit_mask = crit_y >= 0.0
        if torch.any(crit_mask):
            raw_bce = bce_none(out["critical_logits"], crit_y.clamp(min=0.0))
            total = total + (raw_bce * crit_mask.float()).sum() / crit_mask.float().sum().clamp(min=1.0)
            active += 1

        if active == 0:
            raise ValueError("Batch contained no valid severity targets (tier, volume_ml, or critical).")
        return total

    best_val_loss = float("inf")
    bad_epochs = 0
    best_ckpt = out_dir / "stage2_severity.safetensors"
    history: list[dict] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            out = model(
                batch["emb"].to(dev),
                batch["s_log"].to(dev),
                batch["pos"].to(dev),
                batch["vmask"].to(dev),
                batch["lv"].to(dev),
            )
            loss = _masked_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.inference_mode():
            for batch in val_loader:
                out = model(
                    batch["emb"].to(dev),
                    batch["s_log"].to(dev),
                    batch["pos"].to(dev),
                    batch["vmask"].to(dev),
                    batch["lv"].to(dev),
                )
                val_losses.append(float(_masked_loss(out, batch).item()))
        v_loss = float(np.mean(val_losses))
        history.append(
            {"epoch": epoch, "train_loss": round(float(np.mean(tr_losses)), 5), "val_loss": round(v_loss, 5)}
        )
        if v_loss < best_val_loss:
            best_val_loss = v_loss
            bad_epochs = 0
            save_file(model.state_dict(), str(best_ckpt))
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stopping_patience:
                break

    # Final validation evaluation using best checkpoint.
    model.load_state_dict(load_file(str(best_ckpt), device="cpu"), strict=True)
    model.eval().to(dev)
    tier_t, tier_p, vol_t, vol_p = [], [], [], []
    crit_t, crit_p = [], []
    with torch.inference_mode():
        for batch in val_loader:
            out = model(
                batch["emb"].to(dev),
                batch["s_log"].to(dev),
                batch["pos"].to(dev),
                batch["vmask"].to(dev),
                batch["lv"].to(dev),
            )
            t_mask = batch["tier"] >= 0
            if torch.any(t_mask):
                tier_t.append(batch["tier"][t_mask].numpy())
                tier_p.append(out["severity_tier_logits"].cpu()[t_mask].argmax(dim=-1).numpy())
            v_mask = batch["vol"] >= 0.0
            if torch.any(v_mask):
                vol_t.append(batch["vol"][v_mask].numpy())
                vol_p.append(np.expm1(np.maximum(out["log_volume_ml"].cpu()[v_mask].numpy(), 0.0)))
            crit_t.append(batch["crit"].numpy())
            crit_p.append(torch.sigmoid(out["critical_logits"]).cpu().numpy())

    val_report: dict = {}
    if tier_t:
        val_report["volumetric_severity"] = evaluate_severity_predictions(
            np.concatenate(tier_t),
            np.concatenate(tier_p),
            vol_true_ml=np.concatenate(vol_t) if vol_t else None,
            vol_pred_ml=np.concatenate(vol_p) if vol_p else None,
        )
    if crit_t:
        ct = np.concatenate(crit_t, axis=0)
        cp = np.concatenate(crit_p, axis=0)
        for j, name in enumerate(("mass_effect", "midline_shift")):
            m = ct[:, j] >= 0.0
            if np.any(m):
                val_report[name] = binary_classification_metrics(ct[m, j].astype(int), cp[m, j])

    report = {
        "config": asdict(cfg),
        "checkpoint": str(best_ckpt),
        "best_val_loss": round(best_val_loss, 5),
        "val_metrics": val_report,
        "history": history,
    }
    (out_dir / "severity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
