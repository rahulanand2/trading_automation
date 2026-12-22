"""Keep the test suite from writing tracked files under data/ (issue #14)."""

import importlib
import inspect

import pytest

# Module-level path constants that production code writes through. Tests
# redirect them into tmp_path so a test run never dirties the working tree.
_DATA_PATHS = {
    "risk.kill_switch": ("KILL_FILE", "SNAPSHOT_FILE"),
    "forecasting.ensemble": ("WEIGHTS_FILE",),
}


@pytest.fixture(autouse=True)
def isolate_data_files(tmp_path, monkeypatch):
    for module_name, attributes in _DATA_PATHS.items():
        try:
            module = importlib.import_module(module_name)
        except Exception:
            # Optional dependencies for this module are not installed; the
            # tests that need it will skip or fail on their own import.
            continue
        for attribute in attributes:
            if hasattr(module, attribute):
                monkeypatch.setattr(
                    module, attribute, str(tmp_path / f"{module_name}.{attribute}")
                )


@pytest.fixture(autouse=True)
def isolate_polymarket_dbs(tmp_path, monkeypatch):
    # The executor takes db_path/paper_db_path constructor arguments whose
    # defaults point at tracked files under data/; redirect those defaults
    # into tmp_path while leaving explicit paths from tests untouched.
    try:
        module = importlib.import_module("connectors.polymarket.executor")
    except Exception:
        return
    defaults = {
        "db_path": ("data/polymarket_trades.db", tmp_path / "polymarket_trades.db"),
        "paper_db_path": ("data/paper_positions.db", tmp_path / "paper_positions.db"),
    }
    for cls in vars(module).values():
        if not (inspect.isclass(cls) and cls.__module__ == module.__name__):
            continue
        params = inspect.signature(cls.__init__).parameters
        if not any(name in params for name in defaults):
            continue
        original_init = cls.__init__

        def __init__(self, *args, _original=original_init, **kwargs):
            bound = inspect.signature(_original).bind_partial(self, *args, **kwargs)
            bound.apply_defaults()
            for name, (tracked, isolated) in defaults.items():
                if bound.arguments.get(name) == tracked:
                    bound.arguments[name] = str(isolated)
            _original(*bound.args, **bound.kwargs)

        monkeypatch.setattr(cls, "__init__", __init__)
