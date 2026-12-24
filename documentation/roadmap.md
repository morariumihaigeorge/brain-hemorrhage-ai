# Development Roadmap

Each phase ends with a **checkpoint**: you review results, and nothing proceeds without your approval.
Time estimates assume a few hours per week and free compute; they will be revised.

| Phase | Goal | Main outputs | Cost / download | Exit criterion |
|---|---|---|---|---|
| **0** Planning & audit | Verify datasets, design, structure | This repository skeleton, docs | None | Plan approved |
| **1** Access & exploration | Accounts, Kaggle notebook, label/metadata analysis | `00_environment_check`, `01_dataset_exploration`, metadata table, class-balance report | Free; reads RSNA *inside Kaggle*, saves < 0.5 GB | Metadata table + patient IDs for all studies |
| **2** Preprocessing | One tested pipeline for DICOM/NIfTI → HU → windows → 2.5D stacks | `ich_ai.preprocessing` + unit tests, split file, 1,000-study pilot cache | Free; ~3–7 GB private Kaggle dataset | Visual QA grid passes; tests pass |
| **3** Baseline classifiers | 2D vs 2.5D EfficientNet-B0 on the pilot | Trained checkpoints, metrics JSON, curves, H1 answer | Free GPU (~2–6 GPU-h, estimate) | Reproducible run from config + seed |
| **4** Exam-level + calibration + scale-up | BiGRU aggregator, temperature scaling, larger subset (≥5,000 studies) | Exam-level metrics, reliability diagrams, thresholds | Free GPU (~10–25 GPU-h, estimate) | Exam-level internal test report |
| **5** External validation | CQ500 + PhysioNet | External metrics with CIs, error analysis | CQ500 selected series (≤ 28.7 GB, in Colab, not on your PC) | Honest generalisation report (H2) |
| **6** Segmentation | 2D U-Net/ResNet34 on PhysioNet + MIRA; test on Seg-CQ500 | Seg checkpoints, Dice/IoU/HD95 | MIRA + PhysioNet sizes TBD; Seg-CQ500 2.5 GB | Segmentation report |
| **7** Application | Gradio app, DICOM-series + NIfTI upload, overlays, uncertainty | `app/app.py`, Hugging Face Space | Free CPU Space | Public demo link works |
| **8** Preservation & publication | Releases, model hub, DOI, Docker, report | GitHub release `v1.0.0`, HF model repo, Zenodo DOI, Dockerfile, technical report | Free | Someone else can reproduce from README |

## Preservation strategy (applies from Phase 1 onward)
- **Code:** GitHub (private until you decide to make it public), tagged releases.
- **Archive:** Zenodo–GitHub integration → every release gets a permanent DOI (survives GitHub).
- **Weights:** Hugging Face Hub (versioned) + attached to the Zenodo record; Google Drive as backup.
- **Environment:** pinned `requirements-lock.txt` + `Dockerfile` (Phase 8) so the code runs without Colab.
- **Never overwrite working code:** every change is a git commit; experiments get new config files.
