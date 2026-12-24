# Brain Hemorrhage AI

An AI system that analyses non-contrast **brain CT examinations** to:

1. **Detect** acute intracranial hemorrhage (ICH).
2. **Classify** the hemorrhage subtype(s): epidural (EDH), intraparenchymal (IPH),
   intraventricular (IVH), subarachnoid (SAH), subdural (SDH).
3. **Segment** (highlight) the suspected hemorrhage region where annotated training data allows.

> [!CAUTION]
> **Research and education only.** This software is not a medical device, has not been
> clinically validated, and must not be used for diagnosis or patient management.

## Project status

| Phase | Description | Status |
|---|---|---|
| 0 | Planning, dataset audit, project structure | ✅ Done (awaiting review) |
| 1 | Accounts, data access, dataset exploration | ⏳ Next |
| 2 | Preprocessing pipeline (DICOM/NIfTI → model input) | Pending |
| 3 | Baseline 2.5D classifier | Pending |
| 4 | Examination-level model + calibration | Pending |
| 5 | External validation (CQ500, PhysioNet) | Pending |
| 6 | Segmentation model | Pending |
| 7 | Web application (Gradio) | Pending |
| 8 | Publication, archiving (GitHub, Hugging Face, Zenodo) | Pending |

See [`documentation/roadmap.md`](documentation/roadmap.md) for details and
[`documentation/progress_log.md`](documentation/progress_log.md) for the running log.

## Repository layout

```
brain-hemorrhage-ai/
├── app/                 # Web application (Gradio), no model weights inside
├── configs/             # YAML experiment configurations (one per experiment)
├── documentation/       # Datasets, architecture, methodology, limitations, model card
├── notebooks/           # Thin Colab/Kaggle notebooks that call code in src/
├── reports/             # Metrics (JSON/CSV) and figures produced by experiments
├── scripts/             # Command-line entry points (preprocess, train, evaluate)
├── src/ich_ai/          # The actual Python package (importable, tested)
│   ├── data/            # Dataset indexing, patient-level splits, PyTorch datasets
│   ├── preprocessing/   # DICOM/NIfTI loading, HU conversion, windowing, resizing
│   ├── models/          # Network definitions (classification, segmentation)
│   ├── training/        # Training loops, losses, schedulers, checkpointing
│   ├── evaluation/      # Metrics, calibration, plots, external validation
│   └── inference/       # End-to-end prediction used by both scripts and the app
└── tests/               # Automated tests (pytest)
```

**Design rule:** notebooks contain *no* important logic. All logic lives in `src/ich_ai`, so
the project does not depend on Google Colab, Kaggle, or any specific cloud service.

## What is NOT in this repository (by design)

- Medical images (DICOM / NIfTI) from any dataset — licences forbid redistribution.
- Derived image caches, model checkpoints, logs from training runs.
- API keys, tokens, `kaggle.json`, or any credentials.

Datasets live in their original cloud locations (Kaggle, RSNA MIRA, PhysioNet, Academic
Torrents). Model weights will be published separately (Hugging Face Hub + Zenodo).
See [`documentation/datasets.md`](documentation/datasets.md).

## Installation (development)

```bash
git clone <repository-url>
cd brain-hemorrhage-ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

Exact, pinned versions will be recorded after the first successful training run
(see `documentation/progress_log.md`).

## Citation

A `CITATION.cff` file and Zenodo DOI will be added at the first tagged release.
