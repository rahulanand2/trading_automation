"""
BaseStrategy — abstract base class all trading strategies must inherit.

Contract:
  - generate_signals(df) adds 'signal' (1/0/-1) and 'signal_strength' (0.0–1.0) columns
  - get_parameters() returns current param dict
  - get_parameter_ranges() returns ranges for walk-forward optimiser
  - No future data leakage: signals at bar N must only use data up to bar N
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SIGNAL_BUY = 1
SIGNAL_SELL = -1
SIGNAL_HOLD = 0


class BaseStrategy(ABC):
    name: str = "base"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add 'signal' and 'signal_strength' columns to df.

        signal:          1=buy, -1=sell, 0=hold
        signal_strength: 0.0–1.0, used for position sizing scaling
        """

    @abstractmethod
    def get_parameters(self) -> dict:
        """Return current strategy parameters as a dict."""

    @abstractmethod
    def get_parameter_ranges(self) -> dict[str, list]:
        """
        Return parameter ranges for walk-forward grid search.
        Format: {'param_name': [value1, value2, ...]}
        """

    def set_parameters(self, params: dict) -> None:
        """Apply a parameter dict (used by optimiser)."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                logger.warning(f"Unknown parameter '{key}' for strategy '{self.name}'")

    def validate_signal(self, row: pd.Series) -> bool:
        """
        Sanity-check a signal row before it reaches the risk manager.
        Returns False if anything looks wrong.
        """
        signal = row.get("signal", SIGNAL_HOLD)
        strength = row.get("signal_strength", 0.0)

        if signal not in (SIGNAL_BUY, SIGNAL_SELL, SIGNAL_HOLD):
            logger.error(f"Invalid signal value: {signal}")
            return False
        if not (0.0 <= strength <= 1.0):
            logger.error(f"signal_strength out of range: {strength}")
            return False
        return True

    def _assert_no_lookahead(self, df: pd.DataFrame) -> None:
        """
        Sanity check used in tests: confirms signals don't reference future close prices.
        Not called in production — only in test suites.
        """
        if "signal" not in df.columns:
            raise ValueError("generate_signals() must add a 'signal' column")
        # Shifting signal by 1 and checking correlation with next close
        # is handled in test_strategies.py — this is just a placeholder hook.
        pass

    @staticmethod
    def _crossover(series_a: pd.Series, series_b: pd.Series) -> pd.Series:
        """Returns True on bars where series_a crosses above series_b."""
        return (series_a > series_b) & (series_a.shift(1) <= series_b.shift(1))

    @staticmethod
    def _crossunder(series_a: pd.Series, series_b: pd.Series) -> pd.Series:
        """Returns True on bars where series_a crosses below series_b."""
        return (series_a < series_b) & (series_a.shift(1) >= series_b.shift(1))
