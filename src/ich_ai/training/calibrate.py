"""Temperature scaling calibration and validation-set operating-threshold selection.

Why this matters:
    Deep neural networks often output overconfident numbers (e.g., 98% when the true error
    rate is 15%). Temperature scaling divides each class logit by a learned positive scalar
    T_c fitted on the VALIDATION set (never the test set!). It preserves ROC-AUC ranking
    exactly while making probabilities better calibrated.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_curve

from ich_ai import CLASS_NAMES
from ich_ai.evaluation.metrics import expected_calibration_error
from ich_ai.models.stage1_detector import CalibrationConfig


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_targets: np.ndarray,
    *,
    class_names: tuple[str, ...] = CLASS_NAMES,
    source_label: str = "validation_set",
    uncertainty_margin: float = 0.15,
    max_iter: int = 200,
) -> tuple[CalibrationConfig, dict]:
    """Fit per-class temperature scaling T_c and Youden-optimal thresholds on validation logits.

    Returns:
        (CalibrationConfig, report_dict comparing ECE before vs. after calibration).
    """
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    targets_t = torch.tensor(val_targets, dtype=torch.float32)
    n_classes = logits_t.shape[1]

    temperatures: dict[str, float] = {}
    thresholds: dict[str, float] = {}
    report_per_class: dict[str, dict] = {}

    bce = nn.BCEWithLogitsLoss()

    for c_idx, name in enumerate(class_names[:n_classes]):
        l_c = logits_t[:, c_idx]
        y_c = targets_t[:, c_idx]
        y_np = y_c.numpy().astype(int)

        raw_prob = torch.sigmoid(l_c).numpy()
        ece_before = expected_calibration_error(y_np, raw_prob)

        # Need both positive and negative examples to fit a meaningful temperature & threshold.
        if len(np.unique(y_np)) < 2 or len(y_np) < 6:
            temperatures[name] = 1.0
            thresholds[name] = 0.5
            report_per_class[name] = {
                "temperature": 1.0,
                "threshold": 0.5,
                "ece_before": ece_before,
                "ece_after": ece_before,
                "note": "Skipped fitting (too few samples or single class in validation split).",
            }
            continue

        log_temp = nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.LBFGS([log_temp], lr=0.25, max_iter=max_iter)

        def _closure():
            optimizer.zero_grad()
            temp = torch.exp(log_temp).clamp(0.1, 10.0)
            loss = bce(l_c / temp, y_c)
            loss.backward()
            return loss

        optimizer.step(_closure)
        t_val = float(torch.exp(log_temp).clamp(0.1, 10.0).item())
        cal_prob = torch.sigmoid(l_c / t_val).detach().numpy()
        ece_after = expected_calibration_error(y_np, cal_prob)

        # Select threshold via Youden's J = sensitivity + specificity - 1 on calibrated probs.
        fpr, tpr, thr = roc_curve(y_np, cal_prob)
        j_scores = tpr - fpr
        best_i = int(np.argmax(j_scores))
        best_thr = float(np.clip(thr[best_i], 0.05, 0.95))

        temperatures[name] = round(t_val, 4)
        thresholds[name] = round(best_thr, 4)
        report_per_class[name] = {
            "temperature": round(t_val, 4),
            "threshold": round(best_thr, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
        }

    any_fitted = any("note" not in v for v in report_per_class.values())
    cfg = CalibrationConfig(
        temperatures=temperatures,
        thresholds=thresholds,
        uncertainty_margin=uncertainty_margin,
        is_calibrated=any_fitted,
        calibration_source=source_label if any_fitted else "uncalibrated (insufficient validation data)",
    )
    return cfg, {"source": source_label, "n_val": int(len(val_targets)), "per_class": report_per_class}
