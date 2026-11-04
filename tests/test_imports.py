import importlib

import pytest


@pytest.mark.parametrize(
    "module",
    ["params", "grids", "vehicles", "individual", "aggregate", "costs", "scenarios"],
)
def test_module_imports(module):
    importlib.import_module(f"thesis.{module}")
