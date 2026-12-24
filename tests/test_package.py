"""Smoke test: the package and all sub-packages import, and the label order is fixed."""

import importlib

import ich_ai


def test_subpackages_import():
    for name in ["data", "preprocessing", "models", "training", "evaluation", "inference"]:
        importlib.import_module(f"ich_ai.{name}")


def test_subtype_order_is_stable():
    assert ich_ai.SUBTYPES == (
        "epidural",
        "intraparenchymal",
        "intraventricular",
        "subarachnoid",
        "subdural",
    )
