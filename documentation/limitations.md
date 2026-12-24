# Limitations and Intended Use

## Intended use
Research, education and technical demonstration of AI methods for brain CT. **Not** for clinical
diagnosis, triage or any decision about a real patient.

## Known limitations (to be expanded with measured evidence)
- **Training data:** RSNA 2019 comes from a small number of institutions (North America / Brazil).
  Performance elsewhere is unknown until external validation is done.
- **Not independent:** MIRA and HemSeg-500 are re-annotations of RSNA scans; they cannot serve as
  external validation.
- **External sets are small and specific:** PhysioNet = 75 trauma scans of a young population (Iraq);
  CQ500 = 491 scans from India, scan-level labels only.
- **Segmentation scope:** public masks focus on intraparenchymal/intraventricular blood (MIRA, HemSeg)
  or a single "hemorrhage" class (PhysioNet). The segmentation model will not reliably delineate
  every subtype.
- **Confidence scores are not probabilities** unless calibration has been measured; the app will
  state which applies.
- **Input assumptions:** non-contrast axial head CT. Contrast scans, MRI, children, post-operative
  heads, heavy motion or metal artefacts are out of scope and may give misleading outputs.
- **Label noise:** slice labels come from volunteer radiologists, partly single-read.
