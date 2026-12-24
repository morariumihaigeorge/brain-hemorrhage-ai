# Notebooks

Notebooks are thin Google Colab drivers: they mount Google Drive, install `ich_ai`, and call
the tested Python modules in `src/ich_ai/` and `scripts/`. No core logic lives inside notebooks,
so the project remains permanently runnable without Colab.

| Notebook | Purpose | Where Data Lives |
|---|---|---|
| [`01_s3_subset_and_exploration.ipynb`](01_s3_subset_and_exploration.ipynb) | Read 124.7 MB S3 ZIP index via `RSNA_S3_URL` Colab Secret, inspect RSNA labels, selectively extract a study subset, build patient-level splits & cache Stage-1 embeddings | Stays on S3; only compact `.npz` features saved to Drive |
| [`02_finetune_stage1_and_calibrate.ipynb`](02_finetune_stage1_and_calibrate.ipynb) | Fine-tune Stage-1 BiGRU sequence head, fit per-class temperature scaling & thresholds, evaluate held-out test split | Google Drive (`checkpoints/stage1_finetuned/`) |
| [`03_train_severity_and_external_val.ipynb`](03_train_severity_and_external_val.ipynb) | Train Stage-2 `SeveritySequenceHead` on real MIRA / PhysioNet 3D volumes & CQ500 complications; external validation | Google Drive (`external/` + `checkpoints/stage2_severity/`) |
| [`04_launch_or_deploy_app.ipynb`](04_launch_or_deploy_app.ipynb) | Launch the Gradio web app with a live public link (`--share`), automatically attaching fine-tuned checkpoints | Weights loaded from Drive / HF Hub |
