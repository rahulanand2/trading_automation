"""Universal strategy data model — a declarative spec for any trading strategy.

Provides dataclasses for defining entry rules, exit rules, sizing rules, and
full strategy specifications in a serialisable, storage-friendly format.
No external dependencies beyond the standard library.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import ClassVar


@dataclass
class EntryRule:
    """A single entry condition that contributes to the overall entry score."""

    indicator: str  # rsi, macd_hist, ema_cross, bb_position, supertrend, adx,
                    # stoch_rsi, cci, obv_trend, rvol, atr_pct, vwap_position
    condition: str  # gt, lt, gte, lte, eq, cross_above, cross_below
    value: float
    weight: float = 1.0

    VALID_INDICATORS: ClassVar[set[str]] = {
        "rsi", "macd_hist", "ema_cross", "bb_position", "supertrend",
        "adx", "stoch_rsi", "cci", "obv_trend", "rvol", "atr_pct",
        "vwap_position",
    }

    VALID_CONDITIONS: ClassVar[set[str]] = {
        "gt", "lt", "gte", "lte", "eq", "cross_above", "cross_below",
    }


@dataclass
class ExitRule:
    """A single exit condition that triggers position closure or trailing stop."""

    indicator: str
    condition: str
    value: float
    exit_type: str = "close"  # "close" or "trailing"

    VALID_EXIT_TYPES: ClassVar[set[str]] = {"close", "trailing"}


@dataclass
class SizingRule:
    """Position sizing configuration."""

    base_pct: float = 0.01   # % of portfolio per trade
    scale_with: str = "fixed"  # "fixed", "atr", "confidence"
    max_pct: float = 0.05

    VALID_SCALE_METHODS: ClassVar[set[str]] = {"fixed", "atr", "confidence"}


@dataclass
class StrategySpec:
    """Complete declarative specification of a trading strategy.

    Designed for serialisation to JSON / SQLite and for use in strategy
    harvesting, evolution, and backtesting pipelines.
    """

    id: str
    name: str
    regime_targets: list[str]
    entry_rules: list[EntryRule]
    exit_rules: list[ExitRule]
    sizing: SizingRule
    description: str = ""
    source: str = "builtin"      # "builtin", "harvested", "evolved"
    source_url: str = ""
    direction: str = "long"      # "long", "short", "both"
    min_score_pct: float = 0.55  # minimum % of entry rules that must pass
    generation: int = 0          # for evolved strategies
    parent_ids: list[str] = field(default_factory=list)
    created_at: str = ""         # ISO timestamp
    tags: list[str] = field(default_factory=list)

    VALID_REGIMES: ClassVar[set[str]] = {
        "BULL_TREND", "BEAR_TREND", "TRANSITIONING",
        "LOW_VOL_RANGE", "HIGH_VOL_CHOP",
    }

    VALID_DIRECTIONS: ClassVar[set[str]] = {"long", "short", "both"}

    VALID_SOURCES: ClassVar[set[str]] = {"builtin", "harvested", "evolved"}

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat()

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize the full strategy spec to a plain dict (JSON-safe)."""
        d = asdict(self)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> StrategySpec:
        """Deserialize a dict (e.g. from JSON / SQLite) into a StrategySpec."""
        data = dict(d)  # shallow copy to avoid mutating the input

        # Reconstruct nested dataclasses
        data["entry_rules"] = [
            EntryRule(**r) if isinstance(r, dict) else r
            for r in data.get("entry_rules", [])
        ]
        data["exit_rules"] = [
            ExitRule(**r) if isinstance(r, dict) else r
            for r in data.get("exit_rules", [])
        ]
        sizing_raw = data.get("sizing", {})
        data["sizing"] = (
            SizingRule(**sizing_raw) if isinstance(sizing_raw, dict) else sizing_raw
        )

        return cls(**data)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @classmethod
    def new_id(cls) -> str:
        """Generate a new UUID string suitable for the ``id`` field."""
        return str(uuid.uuid4())
