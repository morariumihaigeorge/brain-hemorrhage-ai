"""Image loading and preprocessing shared by training AND inference.

Planned modules: dicom_io (single files and series), nifti_io, hounsfield (raw -> HU),
windowing (brain/subdural/bone), resize, slice_ordering (sort by z-position for 2.5D)."""
