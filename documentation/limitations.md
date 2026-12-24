# Limitations, Clinical Safety & Intended Use

## Intended Use
Research, education, and technical demonstration of two-stage medical AI methods for brain CT
(hemorrhage detection, 5-subtype classification, localization, and radiological severity grading).
**NOT a medical device.** Must **never** be used for clinical diagnosis, triage, ruling out
hemorrhage, or any decision about a real patient.

## Measured & Structural Limitations
1. **Training cohort bias:** The pretrained Stage-1 backbone (`ianpan/ct-head-hemorrhage-detection`)
   was trained on RSNA 2019 (~19,102 studies from 3–4 institutions). Generalization across other
   countries, scanners, reconstruction kernels, and demographics is unproven until external
   validation on CQ500 and PhysioNet CT-ICH is completed (Notebook 03).
2. **Probability calibration:** Until you fit and attach `calibration.json` on a validation split
   (Notebook 02), raw Stage-1 sigmoid outputs are **uncalibrated** and must not be interpreted as
   true clinical probabilities. The web app displays this status explicitly.
3. **Localization vs. calibrated volumetric segmentation:** Stage-1's 5-fold DeepLabV3+ maps were
   trained on BHSD (which has indirect pseudolabel leakage documented by the upstream author) and
   serve as qualitative localization heatmaps and *approximate* volumetric estimates. For calibrated
   milliliter volumes and Mass Effect / Midline Shift detection, train and attach the Stage-2
   `SeveritySequenceHead` checkpoint on RSNA MIRA Dataset 11 + PhysioNet + CQ500 (Notebook 03).
4. **Radiological CT severity ≠ full clinical severity:** Even accurate hematoma volume (mL), IVH,
   and midline shift do not constitute a complete clinical prognosis. Validated clinical scores
   (e.g., Hemphill ICH Score) also require patient age, Glasgow Coma Scale (GCS), infratentorial
   location, and neurologic examination, none of which are fully available from an image alone.
5. **Small high-risk bleeds:** Subarachnoid hemorrhage (SAH) from a ruptured aneurysm or an acute
   epidural hemorrhage (EDH) can be acutely fatal despite a small volume (< 10 mL). The app always
   emits a safety callout whenever SAH or EDH is detected.
6. **Dataset overlap:** RSNA MIRA Dataset 11 (359 exams) and HemSeg-500 (525 exams) are derived
   from RSNA 2019; their patients must NEVER be used as "independent external validation." Only
   CQ500 and PhysioNet CT-ICH are true external datasets.
7. **Out-of-scope inputs:** Contrast-enhanced CT, MRI, pediatric scans, post-operative anatomy,
   heavy metal/motion artifacts, and pre-windowed 8-bit PNGs (instead of raw Hounsfield Units)
   are out of scope.
