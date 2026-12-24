#!/usr/bin/env python3
"""Fine-tune the Stage-1 BiGRU sequence head & fit temperature calibration from cached .npz features."""

from __future__ import annotations

import argparse
from pathlib import Path

from ich_ai.training.finetune_sequence import FineTuneConfig, finetune_sequence_head


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Stage-1 BiGRU sequence head & calibrate")
    parser.add_argument("--features-dir", required=True, help="Directory with train_*.npz, val_*.npz, test_*.npz")
    parser.add_argument("--out-dir", required=True, help="Directory to save checkpoints & reports")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    fdir = Path(args.features_dir)
    train_npz = sorted(fdir.glob("train_*.npz"))
    val_npz = sorted(fdir.glob("val_*.npz"))
    test_npz = sorted(fdir.glob("test_*.npz"))
    if not train_npz or not val_npz:
        raise FileNotFoundError(f"Expected train_*.npz and val_*.npz in {fdir}")

    cfg = FineTuneConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    report = finetune_sequence_head(
        train_npz,
        val_npz,
        args.out_dir,
        test_npz=test_npz or None,
        config=cfg,
    )
    print("Fine-tuning complete!")
    print("  Checkpoint: ", report["checkpoint"])
    print("  Calibration:", report["calibration_path"])
    print("  Val Macro ROC-AUC:", report["val_metrics"]["macro_roc_auc"])
    if report["test_metrics"]:
        print("  Test Macro ROC-AUC:", report["test_metrics"]["macro_roc_auc"])


if __name__ == "__main__":
    main()
