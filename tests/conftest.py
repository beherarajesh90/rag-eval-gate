"""Shared test setup: tests marked `model` need the real embedding model and run only
when RUN_MODEL_TESTS=1 (they may download it once into the fastembed cache)."""

import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("RUN_MODEL_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs the embedding model; set RUN_MODEL_TESTS=1")
    for item in items:
        if item.get_closest_marker("model"):
            item.add_marker(skip)
