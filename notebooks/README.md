# Notebooks

Notebooks are thin "drivers": they install the package, mount storage, and call functions
from `src/ich_ai`. They contain no important logic, so the project never depends on one
cloud provider.

| Notebook | Runs on | Purpose | Status |
|---|---|---|---|
| `00_environment_check.ipynb` | Colab + Kaggle | Verify GPU, disk, RAM, Drive, Kaggle API | Phase 1 |
| `01_dataset_exploration.ipynb` | Kaggle | RSNA labels + DICOM header metadata, class balance | Phase 1 |
| `02_preprocessing.ipynb` | Kaggle | Build patient-level splits and the pilot image cache | Phase 2 |
| `03_classification_training.ipynb` | Kaggle / Colab | Train the 2.5D baseline | Phase 3 |
| `04_segmentation_training.ipynb` | Colab | Train the segmentation model | Phase 6 |
| `05_external_validation.ipynb` | Colab | Evaluate on CQ500 and PhysioNet | Phase 5 |
