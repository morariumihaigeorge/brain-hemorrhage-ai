"""ich_ai: Intracranial Hemorrhage Detection, Subtype Classification & Severity Assessment.

Research and educational software only. Not a medical device.
"""

__version__ = "0.2.0"

# Canonical class order matching the pretrained RSNA Stage-1 backbone and our pipelines.
SUBTYPES: tuple[str, ...] = (
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
)

CLASS_NAMES: tuple[str, ...] = SUBTYPES + ("any",)

SUBTYPE_DISPLAY_NAMES: dict[str, str] = {
    "epidural": "Epidural Hemorrhage (EDH)",
    "intraparenchymal": "Intraparenchymal Hemorrhage (IPH)",
    "intraventricular": "Intraventricular Hemorrhage (IVH)",
    "subarachnoid": "Subarachnoid Hemorrhage (SAH)",
    "subdural": "Subdural Hemorrhage (SDH)",
    "any": "Any Intracranial Hemorrhage",
}

SEVERITY_GRADES: tuple[str, ...] = (
    "NONE",
    "MILD",
    "MODERATE",
    "SEVERE / CRITICAL",
)
