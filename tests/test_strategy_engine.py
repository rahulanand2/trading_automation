"""Tests for v9 Strategy Engine — strategy_spec through strategy_pipeline."""
from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import time
import pytest

# ── strategy_spec ────────────────────────────────────────────────────
from strategies.strategy_spec import (
    EntryRule, ExitRule, SizingRule, StrategySpec,
)


class TestStrategySpec:
    """Tests for the declarative strategy data model."""

    def test_new_id(self):
        id1 = StrategySpec.new_id()
        id2 = StrategySpec.new_id()
        assert id1 != id2
        assert len(id1) == 36  # UUID format

    def test_entry_rule_creation(self):
        rule = EntryRule(indicator="rsi", condition="lt", value=30.0, weight=1.5)
        assert rule.indicator == "rsi"
        assert rule.condition == "lt"
        assert rule.value == 30.0
        assert rule.weight == 1.5

    def test_strategy_spec_serialisation_roundtrip(self):
        spec = StrategySpec(
            id=StrategySpec.new_id(),
            name="Test Strategy",
            regime_targets=["BULL_TREND", "LOW_VOL_RANGE"],
            entry_rules=[
                EntryRule(indicator="rsi", condition="lt", value=35.0),
                EntryRule(indicator="macd_hist", condition="gt", value=0.0),
            ],
            exit_rules=[
                ExitRule(indicator="rsi", condition="gt", value=70.0),
            ],
            sizing=SizingRule(base_pct=0.02, scale_with="confidence", max_pct=0.05),
            direction="long",
            source="builtin",
            tags=["momentum", "test"],
        )
        d = spec.to_dict()
        assert isinstance(d, dict)
        assert d["name"] == "Test Strategy"
        assert len(d["entry_rules"]) == 2

        restored = StrategySpec.from_dict(d)
        assert restored.name == spec.name
        assert restored.id == spec.id
        assert len(restored.entry_rules) == 2
        assert isinstance(restored.entry_rules[0], EntryRule)
        assert isinstance(restored.sizing, SizingRule)
        assert restored.sizing.scale_with == "confidence"

    def test_created_at_auto_populated(self):
        spec = StrategySpec(
            id="test-id", name="Auto Date",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        assert spec.created_at != ""
        assert "T" in spec.created_at  # ISO format

    def test_json_serialisation(self):
        spec = StrategySpec(
            id="json-test", name="JSON",
            regime_targets=["BEAR_TREND"],
            entry_rules=[EntryRule("adx", "gt", 25.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        json_str = json.dumps(spec.to_dict())
        restored = StrategySpec.from_dict(json.loads(json_str))
        assert restored.id == "json-test"


# ── strategy_library ────────────────────────────────────────────────
from strategies.strategy_library import StrategyLibrary, seed_builtin_strategies


class TestStrategyLibrary:
    """Tests for the SQLite-backed strategy store."""

    def test_save_and_get(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test.db"))
        spec = StrategySpec(
            id=StrategySpec.new_id(), name="SaveTest",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec)
        retrieved = lib.get(spec.id)
        assert retrieved is not None
        assert retrieved.name == "SaveTest"
        lib.close()

    def test_get_all(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test2.db"))
        for i in range(3):
            spec = StrategySpec(
                id=StrategySpec.new_id(), name=f"Strat{i}",
                regime_targets=["BULL_TREND"],
                entry_rules=[EntryRule("rsi", "lt", 30.0)],
                exit_rules=[], sizing=SizingRule(),
            )
            lib.save(spec)
        assert len(lib.get_all()) == 3
        lib.close()

    def test_get_for_regime(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test3.db"))
        spec_bull = StrategySpec(
            id=StrategySpec.new_id(), name="BullOnly",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        spec_bear = StrategySpec(
            id=StrategySpec.new_id(), name="BearOnly",
            regime_targets=["BEAR_TREND"],
            entry_rules=[EntryRule("rsi", "gt", 70.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec_bull)
        lib.save(spec_bear)
        bull_strats = lib.get_for_regime("BULL_TREND")
        assert len(bull_strats) == 1
        assert bull_strats[0].name == "BullOnly"
        lib.close()

    def test_update_stats(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test4.db"))
        spec = StrategySpec(
            id="stats-test", name="StatsTest",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec)
        lib.update_stats("stats-test", sharpe=1.5, wr=0.55, live_pnl=12.5, live_trades=10)
        # Stats should be persisted (verify via direct SQL)
        conn = lib._conn()
        row = conn.execute(
            "SELECT backtest_sharpe, backtest_wr, live_pnl, live_trades FROM strategies WHERE id=?",
            ("stats-test",)
        ).fetchone()
        assert row[0] == 1.5
        assert row[1] == 0.55
        assert row[2] == 12.5
        assert row[3] == 10
        lib.close()

    def test_set_status(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test5.db"))
        spec = StrategySpec(
            id="status-test", name="StatusTest",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec)
        lib.set_status("status-test", "retired")
        # Should not appear in active list
        assert len(lib.get_all("active")) == 0
        assert len(lib.get_all("retired")) == 1
        lib.close()

    def test_seed_builtin_strategies(self):
        builtins = seed_builtin_strategies()
        assert len(builtins) == 15
        for spec in builtins:
            assert len(spec.entry_rules) >= 2
            assert len(spec.regime_targets) >= 1
            assert spec.source == "builtin"

    def test_count(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "test6.db"))
        assert lib.count() == 0
        spec = StrategySpec(
            id="count-test", name="CountTest",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec)
        assert lib.count() == 1
        lib.close()


# ── strategy_executor ───────────────────────────────────────────────
from strategies.strategy_executor import StrategyExecutor, ExecutionDecision
from market.technical_suite import IndicatorSnapshot


def _make_snapshot(**overrides) -> IndicatorSnapshot:
    """Create an IndicatorSnapshot with sensible defaults and overrides."""
    defaults = {
        "close": 100.0, "ema9": 101.0, "ema20": 100.0, "ema50": 99.0,
        "ema200": 95.0, "rsi": 45.0, "macd_hist": 0.01,
        "macd_line": 0.5, "macd_signal": 0.4,
        "supertrend_direction": 1, "adx": 30.0,
        "di_plus": 25.0, "di_minus": 15.0,
        "stoch_rsi_k": 40.0, "stoch_rsi_d": 35.0,
        "cci": 50.0, "obv": 1000.0, "obv_ema": 950.0, "rvol": 1.2,
        "atr": 2.0, "bb_upper": 105.0, "bb_mid": 100.0, "bb_lower": 95.0,
        "kc_upper": 104.0, "kc_mid": 100.0, "kc_lower": 96.0,
        "vwap": 99.5,
        "trend_score": 2.0, "momentum_score": 1.0, "exit_score": 1.5,
        "regime_vote": {"bullish": 5, "bearish": 2, "total_signals": 7, "signals": {}},
    }
    defaults.update(overrides)
    return IndicatorSnapshot(**defaults)


class TestStrategyExecutor:
    """Tests for the live rule evaluation engine."""

    def test_entry_signal_fires(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-1", name="Test Entry",
            regime_targets=["BULL_TREND"],
            entry_rules=[
                EntryRule("rsi", "lt", 50.0, weight=1.0),      # 45 < 50 → pass
                EntryRule("macd_hist", "gt", 0.0, weight=1.0),  # 0.01 > 0 → pass
            ],
            exit_rules=[], sizing=SizingRule(),
            direction="long", min_score_pct=0.5,
        )
        snap = _make_snapshot()
        decision = executor.evaluate(spec, snap)
        assert decision.should_enter is True
        assert decision.direction == 1
        assert decision.confidence == 1.0

    def test_entry_below_threshold(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-2", name="Test Reject",
            regime_targets=["BULL_TREND"],
            entry_rules=[
                EntryRule("rsi", "lt", 30.0, weight=1.0),   # 45 < 30 → FAIL
                EntryRule("adx", "gt", 50.0, weight=1.0),   # 30 > 50 → FAIL
            ],
            exit_rules=[], sizing=SizingRule(),
            direction="long", min_score_pct=0.5,
        )
        snap = _make_snapshot()
        decision = executor.evaluate(spec, snap)
        assert decision.should_enter is False
        assert decision.confidence == 0.0

    def test_direction_both_uses_trend_score(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-3", name="Both Dir",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 50.0)],
            exit_rules=[], sizing=SizingRule(),
            direction="both", min_score_pct=0.5,
        )
        # Positive trend_score → long
        snap = _make_snapshot(trend_score=2.0)
        d1 = executor.evaluate(spec, snap)
        assert d1.direction == 1

        # Negative trend_score → short
        snap2 = _make_snapshot(trend_score=-2.0)
        d2 = executor.evaluate(spec, snap2)
        assert d2.direction == -1

    def test_exit_rule_fires(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-4", name="Exit Test",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 50.0)],
            exit_rules=[ExitRule("rsi", "gt", 70.0)],
            sizing=SizingRule(),
        )
        # RSI = 75 → exit rule fires
        snap = _make_snapshot(rsi=75.0)
        assert executor.check_exit(spec, snap, direction=1) is True

        # RSI = 45 → exit rule doesn't fire
        snap2 = _make_snapshot(rsi=45.0)
        assert executor.check_exit(spec, snap2, direction=1) is False

    def test_bb_squeeze_indicator(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-5", name="BB Squeeze",
            regime_targets=["LOW_VOL_RANGE"],
            entry_rules=[EntryRule("bb_squeeze", "gt", 0.5)],
            exit_rules=[], sizing=SizingRule(),
            min_score_pct=0.5,
        )
        # BB inside KC = squeeze
        snap = _make_snapshot(
            bb_upper=103.0, bb_lower=97.0,
            kc_upper=104.0, kc_lower=96.0,
        )
        decision = executor.evaluate(spec, snap)
        assert decision.should_enter is True

    def test_supertrend_indicator(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-6", name="SuperTrend",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("supertrend", "gt", 0.0)],
            exit_rules=[], sizing=SizingRule(),
            min_score_pct=0.5,
        )
        snap = _make_snapshot(supertrend_direction=1)
        decision = executor.evaluate(spec, snap)
        assert decision.should_enter is True

        snap2 = _make_snapshot(supertrend_direction=-1)
        decision2 = executor.evaluate(spec, snap2)
        assert decision2.should_enter is False

    def test_confidence_scaling(self):
        executor = StrategyExecutor()
        spec = StrategySpec(
            id="exec-7", name="Confidence Scale",
            regime_targets=["BULL_TREND"],
            entry_rules=[
                EntryRule("rsi", "lt", 50.0, weight=1.0),
                EntryRule("adx", "gt", 25.0, weight=1.0),
            ],
            exit_rules=[],
            sizing=SizingRule(base_pct=0.01, scale_with="confidence", max_pct=0.05),
            min_score_pct=0.5,
        )
        snap = _make_snapshot()  # both pass → confidence = 1.0
        decision = executor.evaluate(spec, snap)
        assert decision.should_enter is True
        assert decision.size_pct == 0.05  # max because confidence is max


# ── strategy_selector ──────────────────────────────────────────────
from strategies.strategy_selector import StrategySelector


class TestStrategySelector:
    """Tests for the per-pair strategy picker."""

    def test_select_returns_best_match(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "sel.db"))
        spec1 = StrategySpec(
            id="s1", name="Good Strategy",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0), EntryRule("adx", "gt", 25.0)],
            exit_rules=[], sizing=SizingRule(), direction="long",
        )
        spec2 = StrategySpec(
            id="s2", name="Bad Strategy",
            regime_targets=["BEAR_TREND"],  # wrong regime
            entry_rules=[EntryRule("rsi", "gt", 70.0)],
            exit_rules=[], sizing=SizingRule(), direction="short",
        )
        lib.save(spec1)
        lib.save(spec2)
        selector = StrategySelector(lib)
        selected = selector.select("ETH-USD", "BULL_TREND", direction=1)
        assert selected is not None
        assert selected.name == "Good Strategy"
        lib.close()

    def test_select_filters_by_direction(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "sel2.db"))
        spec = StrategySpec(
            id="s3", name="Short Only",
            regime_targets=["BEAR_TREND"],
            entry_rules=[EntryRule("rsi", "gt", 70.0), EntryRule("supertrend", "lt", 0.0)],
            exit_rules=[], sizing=SizingRule(), direction="short",
        )
        lib.save(spec)
        selector = StrategySelector(lib)
        # Looking for long → should not match
        selected = selector.select("ETH-USD", "BEAR_TREND", direction=1)
        assert selected is None
        # Looking for short → should match
        selected2 = selector.select("ETH-USD", "BEAR_TREND", direction=-1)
        assert selected2 is not None
        lib.close()

    def test_select_top_n(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "sel3.db"))
        for i in range(5):
            spec = StrategySpec(
                id=f"top-{i}", name=f"Strat{i}",
                regime_targets=["BULL_TREND"],
                entry_rules=[EntryRule("rsi", "lt", 30.0), EntryRule("adx", "gt", 20.0)],
                exit_rules=[], sizing=SizingRule(), direction="long",
            )
            lib.save(spec)
        selector = StrategySelector(lib)
        top = selector.select_top_n("ETH-USD", "BULL_TREND", n=3)
        assert len(top) == 3
        assert all(isinstance(t, tuple) and len(t) == 2 for t in top)
        lib.close()


# ── strategy_parser ─────────────────────────────────────────────────
from strategies.strategy_parser import StrategyParser


class TestStrategyParser:
    """Tests for the text-to-spec parser."""

    def test_parse_rsi_macd_text(self):
        parser = StrategyParser(use_llm=False)
        text = """
        I use a simple strategy: buy when RSI below 30 and MACD bullish
        histogram turns positive. Works great in bull markets. I go long only.
        """
        spec = parser.parse(text, source_url="https://reddit.com/r/test")
        assert spec is not None
        assert len(spec.entry_rules) >= 2
        assert spec.source == "harvested"

    def test_parse_ema_bb_text(self):
        parser = StrategyParser(use_llm=False)
        text = """
        Golden cross strategy: when golden cross happens and there is a
        BB breakout, enter long. Range-bound market.
        """
        spec = parser.parse(text)
        assert spec is not None
        assert any(r.indicator in ("ema_cross", "bb_position") for r in spec.entry_rules)

    def test_parse_insufficient_info(self):
        parser = StrategyParser(use_llm=False)
        text = "I just buy when the market feels right."
        spec = parser.parse(text)
        assert spec is None  # not enough indicators detected

    def test_parse_detects_direction(self):
        parser = StrategyParser(use_llm=False)
        text = "Short when RSI is overbought above 70 and MACD is negative in bear markets."
        spec = parser.parse(text)
        if spec is not None:
            assert spec.direction in ("short", "both")


# ── strategy_evolver ────────────────────────────────────────────────
from strategies.strategy_evolver import StrategyEvolver


class TestStrategyEvolver:
    """Tests for post-session strategy evolution."""

    def test_post_session_update(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "evo.db"))
        spec = StrategySpec(
            id="evo-1", name="Evolve Test",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0), EntryRule("adx", "gt", 25.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec, status="testing")
        evolver = StrategyEvolver(lib)

        results = [
            {"strategy_id": "evo-1", "pair": "ETH-USD", "pnl_gbp": 2.0, "win": True, "regime": "BULL_TREND"},
            {"strategy_id": "evo-1", "pair": "SOL-USD", "pnl_gbp": 1.5, "win": True, "regime": "BULL_TREND"},
            {"strategy_id": "evo-1", "pair": "ETH-USD", "pnl_gbp": -0.5, "win": False, "regime": "BULL_TREND"},
            {"strategy_id": "evo-1", "pair": "ETH-USD", "pnl_gbp": 1.0, "win": True, "regime": "BULL_TREND"},
            {"strategy_id": "evo-1", "pair": "SOL-USD", "pnl_gbp": 0.5, "win": True, "regime": "BULL_TREND"},
        ]
        summary = evolver.post_session_update(results)
        # 4/5 wins = 80% WR over 5 trades → should promote
        assert "evo-1" in summary.get("promoted", [])
        lib.close()

    def test_post_session_demotion(self, tmp_path):
        lib = StrategyLibrary(str(tmp_path / "evo2.db"))
        spec = StrategySpec(
            id="evo-2", name="Bad Strat",
            regime_targets=["BULL_TREND"],
            entry_rules=[EntryRule("rsi", "lt", 30.0), EntryRule("adx", "gt", 25.0)],
            exit_rules=[], sizing=SizingRule(),
        )
        lib.save(spec, status="active")
        evolver = StrategyEvolver(lib)

        # 10+ trades with <25% WR → demote
        results = [
            {"strategy_id": "evo-2", "pair": "ETH-USD", "pnl_gbp": -1.0, "win": False, "regime": "BULL_TREND"}
            for _ in range(10)
        ]
        results.append({"strategy_id": "evo-2", "pair": "ETH-USD", "pnl_gbp": 1.0, "win": True, "regime": "BULL_TREND"})
        summary = evolver.post_session_update(results)
        assert "evo-2" in summary.get("demoted", [])
        lib.close()


# ── strategy_pipeline ──────────────────────────────────────────────
from strategies.strategy_pipeline import StrategyPipeline


class TestStrategyPipeline:
    """Tests for the master orchestrator."""

    def test_startup_seeds_library(self, tmp_path):
        db = str(tmp_path / "pipe.db")
        pipeline = StrategyPipeline(db_path=db, use_harvester=False, use_llm=False)
        # Should have seeded 15 builtin strategies
        assert pipeline._library.count() == 15
        pipeline.shutdown()

    def test_get_decision(self, tmp_path):
        db = str(tmp_path / "pipe2.db")
        pipeline = StrategyPipeline(db_path=db, use_harvester=False, use_llm=False)
        snap = _make_snapshot(rsi=25.0, macd_hist=0.05, adx=35.0)
        decision, name = pipeline.get_decision("ETH-USD", "BULL_TREND", snap, direction=1)
        # Should find at least one strategy for BULL_TREND
        assert name != "no_strategy"
        pipeline.shutdown()

    def test_stats(self, tmp_path):
        db = str(tmp_path / "pipe3.db")
        pipeline = StrategyPipeline(db_path=db, use_harvester=False, use_llm=False)
        stats = pipeline.stats()
        assert "library_count" in stats
        assert stats["library_count"] == 15
        pipeline.shutdown()

    def test_post_session(self, tmp_path):
        db = str(tmp_path / "pipe4.db")
        pipeline = StrategyPipeline(db_path=db, use_harvester=False, use_llm=False)
        # Get one strategy to use in results
        strats = pipeline._library.get_all()
        if strats:
            results = [
                {"strategy_id": strats[0].id, "pair": "ETH-USD",
                 "pnl_gbp": 2.0, "win": True, "regime": "BULL_TREND"},
            ]
            pipeline.post_session(results)
        pipeline.shutdown()


# ── strategy_backtester (unit tests with mock snapshot) ─────────────
from strategies.strategy_backtester import evaluate_rule


class TestEvaluateRule:
    """Test the rule evaluator with real IndicatorSnapshot."""

    def test_rsi_lt(self):
        snap = _make_snapshot(rsi=25.0)
        rule = EntryRule("rsi", "lt", 30.0)
        assert evaluate_rule(rule, snap) is True

    def test_rsi_gt_fails(self):
        snap = _make_snapshot(rsi=45.0)
        rule = EntryRule("rsi", "lt", 30.0)
        assert evaluate_rule(rule, snap) is False

    def test_adx_gte(self):
        snap = _make_snapshot(adx=30.0)
        rule = EntryRule("adx", "gte", 25.0)
        assert evaluate_rule(rule, snap) is True

    def test_bb_position(self):
        snap = _make_snapshot(close=103.0, bb_upper=105.0, bb_lower=95.0)
        rule = EntryRule("bb_position", "gt", 0.7)
        assert evaluate_rule(rule, snap) is True  # (103-95)/(105-95) = 0.8

    def test_bb_squeeze(self):
        snap = _make_snapshot(
            bb_upper=103.0, bb_lower=97.0,
            kc_upper=104.0, kc_lower=96.0,
        )
        rule = EntryRule("bb_squeeze", "gt", 0.5)
        assert evaluate_rule(rule, snap) is True

    def test_supertrend_direction(self):
        snap = _make_snapshot(supertrend_direction=1)
        rule = EntryRule("supertrend", "gt", 0.0)
        assert evaluate_rule(rule, snap) is True

    def test_ema_cross(self):
        snap = _make_snapshot(ema9=101.0, ema20=100.0)
        rule = EntryRule("ema_cross", "gt", 0.0)
        assert evaluate_rule(rule, snap) is True

    def test_obv_trend(self):
        snap = _make_snapshot(obv=1000.0, obv_ema=950.0)
        rule = EntryRule("obv_trend", "gt", 0.0)
        assert evaluate_rule(rule, snap) is True

    def test_vwap_position(self):
        snap = _make_snapshot(close=100.0, vwap=99.5)
        rule = EntryRule("vwap_position", "gt", 0.0)
        assert evaluate_rule(rule, snap) is True

    def test_atr_pct(self):
        snap = _make_snapshot(atr=2.0, close=100.0)
        rule = EntryRule("atr_pct", "gt", 0.01)
        assert evaluate_rule(rule, snap) is True  # 2/100 = 0.02

    def test_stoch_rsi(self):
        snap = _make_snapshot(stoch_rsi_k=80.0)
        rule = EntryRule("stoch_rsi", "gt", 70.0)
        assert evaluate_rule(rule, snap) is True

    def test_unknown_indicator(self):
        snap = _make_snapshot()
        rule = EntryRule("nonexistent", "gt", 0.0)
        assert evaluate_rule(rule, snap) is False
