"""Comprehensive evaluation metrics and plots for classification, calibration, severity, and segmentation.

Never rely on accuracy alone — intracranial hemorrhage datasets are heavily imbalanced
(for example, epidural hemorrhage appears in <1% of slices). Every subtype is evaluated
independently with ROC-AUC, PR-AUC, sensitivity, specificity, precision, F1, confusion
matrices, and patient-level bootstrap 95% confidence intervals.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ich_ai import CLASS_NAMES, SUBTYPES


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob <= hi if hi == 1.0 else y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def binary_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict:
    """Compute full medical binary classification metrics for one class."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else float("nan")
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))

    has_both = len(np.unique(y_true)) == 2
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both else float("nan")
    pr_auc = float(average_precision_score(y_true, y_prob)) if np.any(y_true == 1) else float("nan")
    ece = expected_calibration_error(y_true, y_prob)
    brier = float(brier_score_loss(y_true, y_prob))

    return {
        "n_samples": int(len(y_true)),
        "n_positive": int(np.sum(y_true == 1)),
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": acc,
        "ece": ece,
        "brier": brier,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def evaluate_multilabel_classification(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    thresholds: dict[str, float] | None = None,
    patient_ids: np.ndarray | None = None,
    n_bootstrap: int = 0,
    seed: int = 42,
) -> dict:
    """Evaluate all 6 ICH classes independently, plus macro averages and optional bootstrap CIs."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    thresholds = thresholds or {c: 0.5 for c in class_names}

    per_class: dict[str, dict] = {}
    aucs, pr_aucs, f1s = [], [], []
    for i, name in enumerate(class_names):
        m = binary_classification_metrics(
            y_true[:, i], y_prob[:, i], threshold=float(thresholds.get(name, 0.5))
        )
        per_class[name] = m
        if not np.isnan(m["roc_auc"]):
            aucs.append(m["roc_auc"])
        if not np.isnan(m["pr_auc"]):
            pr_aucs.append(m["pr_auc"])
        f1s.append(m["f1"])

    summary: dict = {
        "macro_roc_auc": float(np.mean(aucs)) if aucs else float("nan"),
        "macro_pr_auc": float(np.mean(pr_aucs)) if pr_aucs else float("nan"),
        "macro_f1": float(np.mean(f1s)) if f1s else float("nan"),
        "per_class": per_class,
    }

    if n_bootstrap > 0:
        rng = np.random.RandomState(seed)
        if patient_ids is not None:
            unique_pats = np.unique(patient_ids)
            pat_to_idx = {p: np.where(patient_ids == p)[0] for p in unique_pats}
        else:
            unique_pats = None
            pat_to_idx = {}

        boot_aucs: dict[str, list[float]] = {c: [] for c in class_names}
        for _ in range(n_bootstrap):
            if unique_pats is not None:
                sampled_pats = rng.choice(unique_pats, size=len(unique_pats), replace=True)
                idx = np.concatenate([pat_to_idx[p] for p in sampled_pats])
            else:
                idx = rng.choice(len(y_true), size=len(y_true), replace=True)
            for i, name in enumerate(class_names):
                yt = y_true[idx, i]
                if len(np.unique(yt)) == 2:
                    boot_aucs[name].append(float(roc_auc_score(yt, y_prob[idx, i])))

        for name in class_names:
            vals = boot_aucs[name]
            if len(vals) >= 10:
                lo, hi = np.percentile(vals, [2.5, 97.5])
                per_class[name]["roc_auc_ci95"] = [round(float(lo), 4), round(float(hi), 4)]

    return summary


def segmentation_metrics_3d(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    spacing_mm: tuple[float, float, float] = (5.0, 0.5, 0.5),
) -> dict:
    """Compute Dice, IoU, Sensitivity, Precision, and 95th-percentile Hausdorff Distance (mm)."""
    pred = np.asarray(pred_mask, dtype=bool)
    gt = np.asarray(gt_mask, dtype=bool)

    tp = int(np.logical_and(pred, gt).sum())
    fp = int(np.logical_and(pred, ~gt).sum())
    fn = int(np.logical_and(~pred, gt).sum())

    denom_dice = 2 * tp + fp + fn
    dice = float(2 * tp / denom_dice) if denom_dice > 0 else 1.0
    denom_iou = tp + fp + fn
    iou = float(tp / denom_iou) if denom_iou > 0 else 1.0
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)

    hd95 = float("nan")
    if np.any(pred) and np.any(gt):
        pred_border = np.logical_xor(pred, binary_erosion(pred))
        gt_border = np.logical_xor(gt, binary_erosion(gt))
        if not np.any(pred_border):
            pred_border = pred
        if not np.any(gt_border):
            gt_border = gt
        dt_gt = distance_transform_edt(~gt_border, sampling=spacing_mm)
        dt_pred = distance_transform_edt(~pred_border, sampling=spacing_mm)
        dists = np.concatenate([dt_gt[pred_border], dt_pred[gt_border]])
        hd95 = float(np.percentile(dists, 95))
    elif (not np.any(pred)) and (not np.any(gt)):
        hd95 = 0.0

    voxel_ml = (spacing_mm[0] * spacing_mm[1] * spacing_mm[2]) / 1000.0
    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sens,
        "precision": prec,
        "hd95_mm": hd95,
        "pred_volume_ml": float(pred.sum() * voxel_ml),
        "gt_volume_ml": float(gt.sum() * voxel_ml),
    }


def evaluate_severity_predictions(
    y_tier_true: np.ndarray,
    y_tier_pred: np.ndarray,
    *,
    vol_true_ml: np.ndarray | None = None,
    vol_pred_ml: np.ndarray | None = None,
) -> dict:
    """Evaluate ordinal severity grading (Macro-F1, Quadratic Weighted Kappa) + volume error."""
    y_tier_true = np.asarray(y_tier_true, dtype=int)
    y_tier_pred = np.asarray(y_tier_pred, dtype=int)
    out: dict = {
        "n_samples": int(len(y_tier_true)),
        "accuracy": float(accuracy_score(y_tier_true, y_tier_pred)),
        "macro_f1": float(f1_score(y_tier_true, y_tier_pred, average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_tier_true, y_tier_pred, weights="quadratic")
        )
        if len(np.unique(y_tier_true)) > 1
        else float("nan"),
        "confusion_matrix": confusion_matrix(y_tier_true, y_tier_pred, labels=[0, 1, 2]).tolist(),
    }
    if vol_true_ml is not None and vol_pred_ml is not None:
        vt = np.asarray(vol_true_ml, dtype=np.float64)
        vp = np.asarray(vol_pred_ml, dtype=np.float64)
        out["volume_mae_ml"] = float(np.mean(np.abs(vt - vp)))
        out["volume_rmse_ml"] = float(np.sqrt(np.mean((vt - vp) ** 2)))
        if len(vt) >= 2 and np.std(vt) > 0 and np.std(vp) > 0:
            out["volume_pearson_r"] = float(np.corrcoef(vt, vp)[0, 1])
    return out


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str | Path,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    title_prefix: str = "Stage-1 Classification",
) -> Path:
    """Save side-by-side ROC and Precision-Recall curves for all 6 classes."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=140)

    for i, name in enumerate(class_names):
        yt, yp = y_true[:, i], y_prob[:, i]
        if len(np.unique(yt)) == 2:
            fpr, tpr, _ = roc_curve(yt, yp)
            auc = roc_auc_score(yt, yp)
            ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
        if np.any(yt == 1):
            prec, rec, _ = precision_recall_curve(yt, yp)
            ap = average_precision_score(yt, yp)
            ax_pr.plot(rec, prec, lw=2, label=f"{name} (AP={ap:.3f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax_roc.set(xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Sensitivity)",
               title=f"{title_prefix} — ROC Curves")
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    ax_pr.set(xlabel="Recall (Sensitivity)", ylabel="Precision",
              title=f"{title_prefix} — Precision-Recall Curves")
    ax_pr.legend(loc="lower left", fontsize=8)
    ax_pr.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path


def plot_slice_timeline(
    slice_probs: np.ndarray,
    *,
    selected_slice: int | None = None,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> plt.Figure:
    """Create a clean per-slice hemorrhage probability timeline chart across the CT volume."""
    n_slices = len(slice_probs)
    xs = np.arange(n_slices)
    fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=120)

    colors = {
        "any": "#dc2626",
        "intraparenchymal": "#2563eb",
        "intraventricular": "#7c3aed",
        "subdural": "#ea580c",
        "subarachnoid": "#0891b2",
        "epidural": "#16a34a",
    }
    for i, name in enumerate(class_names):
        lw = 2.4 if name == "any" else 1.4
        alpha = 0.95 if name == "any" else 0.78
        ax.plot(xs, slice_probs[:, i] * 100.0, label=name, color=colors.get(name), lw=lw, alpha=alpha)

    if selected_slice is not None and 0 <= selected_slice < n_slices:
        ax.axvline(selected_slice, color="#111827", linestyle="--", lw=1.4, label=f"Slice {selected_slice}")

    ax.axhline(50.0, color="#9ca3af", linestyle=":", lw=1.0)
    ax.set_xlim(0, max(n_slices - 1, 1))
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Axial CT Slice Index (Inferior → Superior)")
    ax.set_ylabel("Score (%)")
    ax.set_title("Per-Slice Hemorrhage Profile Across the Brain CT Examination")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", ncol=3, fontsize=7.5, framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_training_curves(
    history: list[dict],
    save_path: str | Path,
    *,
    title: str = "Training & Validation Performance",
) -> Path:
    """Save loss and validation Macro ROC-AUC curves from a fine-tuning history list."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_auc = [h.get("val_macro_roc_auc") for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=140)
    ax1.plot(epochs, tr_loss, marker="o", ms=3, lw=2, label="Train loss")
    ax1.plot(epochs, val_loss, marker="s", ms=3, lw=2, label="Val loss")
    ax1.set(xlabel="Epoch", ylabel="Weighted BCE Loss", title=f"{title} — Loss")
    ax1.grid(alpha=0.25)
    ax1.legend()

    valid_pairs = [(e, a) for e, a in zip(epochs, val_auc) if a is not None]
    if valid_pairs:
        ax2.plot(
            [p[0] for p in valid_pairs],
            [p[1] for p in valid_pairs],
            marker="o",
            ms=4,
            lw=2,
            color="#16a34a",
            label="Val Macro ROC-AUC",
        )
        ax2.set_ylim(0.45, 1.02)
    ax2.set(xlabel="Epoch", ylabel="Macro ROC-AUC", title=f"{title} — Validation AUC")
    ax2.grid(alpha=0.25)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
    return save_path

