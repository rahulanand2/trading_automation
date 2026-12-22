"""Regression tests for issue #14: tests must not write tracked data/ files."""

from pathlib import Path

import pytest


def test_kill_switch_paths_are_isolated(tmp_path):
    kill_switch = pytest.importorskip("risk.kill_switch")
    assert Path(kill_switch.KILL_FILE).parent == tmp_path
    assert Path(kill_switch.SNAPSHOT_FILE).parent == tmp_path


def test_ensemble_weights_path_is_isolated(tmp_path):
    ensemble = pytest.importorskip("forecasting.ensemble")
    assert Path(ensemble.WEIGHTS_FILE).parent == tmp_path
