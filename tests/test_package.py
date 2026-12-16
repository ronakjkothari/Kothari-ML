"""Check that the package installs and every subpackage imports."""

import importlib

import pytest

SUBPACKAGES = [
    "linear_models",
    "neural_networks",
    "neighbors",
    "trees",
    "ensembles",
    "decomposition",
    "clustering",
]


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports_and_is_documented(name):
    module = importlib.import_module(f"kothari_ml.{name}")
    assert module.__doc__


def test_not_fitted_error_is_public_and_a_runtime_error():
    from kothari_ml import NotFittedError

    assert issubclass(NotFittedError, RuntimeError)
