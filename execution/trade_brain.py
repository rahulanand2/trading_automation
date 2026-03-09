"""
Trade Brain — the bot's learning engine.
Tracks every trade outcome, learns what works, adapts parameters.

Persists learning to disk so the bot improves across sessions.
On each trade close:
  1. Records full context (pair, regime, strategy, breakout type, spread, time)
  2. Updates performance profiles (by pair, regime, strategy, hour)
  3. Adjusts breakout thresholds dynamically
  4. Adjusts position sizing based on confidence
  5. Quarantines consistently losing pairs (auto-expires after 4h)

ZERO real orders. Learning engine only.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

log = logging.getLogger("trade_brain")

BRAIN_FILE = "data/trade_brain.json"

# Quarantine expiry: 4 hours
QUARANTINE_DURATION_H = 4


class TradeBrain:
    """
    Usage:
        brain = TradeBrain()
        brain.load()  # Load previous learning
        brain.record_trade(trade_summary)  # After each trade close
        brain.get_pair_confidence("ETH-USD")  # → 0.0 to 1.0
        brain.get_adjusted_breakout_thresh("ETH-USD")  # → adaptive threshold
        brain.should_skip_pair("ETH-USD")  # → True if pair is quarantined
        brain.is_quarantined("ETH-USD")  # → (bool, reason)
        brain.get_sizing_multiplier("ETH-USD")  # → 0.5 to 1.5
        brain.save()  # Persist learning
    """

    # After this many losing trades on a pair, quarantine it
    QUARANTINE_LOSS_STREAK = 3
    # EV-based quarantine thresholds
    EV_QUARANTINE_MIN_TRADES = 5
    EV_QUARANTINE_MAX_EV = -0.30     # GBP — quarantine if EV worse than this
    EV_QUARANTINE_MAX_WR = 0.35      # AND win rate below this
    # Minimum trades before adjusting thresholds
    MIN_TRADES_FOR_ADAPTATION = 3
    # How much to adjust breakout threshold per losing trade
    THRESH_ADJUST_STEP = 0.0002  # 0.02% per losing trade (slower tightening)

    def __init__(self, ledger=None):
        self._lock = threading.Lock()
        self._ledger = ledger
        self._learner = None  # Set externally if StatisticalLearner available

        # All trades recorded this session + loaded from disk
        self._trades: list[dict] = []

        # Per-pair stats
        self._pair_stats: dict[str, dict] = defaultdict(lambda: {
            "wins": 0, "losses": 0, "total_pnl": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0,
            "last_5": [],  # last 5 trade results (True=win, False=loss)
            "consecutive_losses": 0,
            "best_regime": None,
            "best_strategy": None,
        })

        # Per-strategy stats
        self._strategy_stats: dict[str, dict] = defaultdict(lambda: {
            "wins": 0, "losses": 0, "total_pnl": 0.0,
        })

        # Per-regime stats
        self._regime_stats: dict[str, dict] = defaultdict(lambda: {
            "wins": 0, "losses": 0, "total_pnl": 0.0,
        })

        # Per-hour stats (which hours are most profitable)
        self._hour_stats: dict[int, dict] = defaultdict(lambda: {
            "wins": 0, "losses": 0, "total_pnl": 0.0,
        })

        # Quarantine system (replaces blacklist)
        # {pair: {"reason": str, "until": ISO8601 str, "losses": int}}
        self._quarantine: dict[str, dict] = {}

        # Adaptive thresholds per pair
        self._breakout_thresh: dict[str, float] = {}

        # Trade counter
        self.total_trades = 0
        self.total_wins = 0
        self.total_pnl = 0.0

    # ── Record a completed trade ──────────────────────────────────────

    def record_trade(self, t: dict):
        """
        Called after every trade close. Updates all learning profiles.
        t must have: pair, pnl_gbp, pnl_pct, strategy, regime, reason,
                     duration_min, entry_price, exit_price
        """
        with self._lock:
            self._trades.append(t)
            pair = t["pair"]
            pnl = t.get("pnl_gbp", 0)
            is_win = pnl > 0
            strategy = t.get("strategy", "unknown")
            regime = t.get("regime", "unknown")

            self.total_trades += 1
            self.total_pnl += pnl
            if is_win:
                self.total_wins += 1

            # ── Update pair stats ─────────────────────────────────
            ps = self._pair_stats[pair]
            if is_win:
                ps["wins"] += 1
                ps["consecutive_losses"] = 0
                win_total = ps["avg_win"] * (ps["wins"] - 1) + pnl
                ps["avg_win"] = win_total / ps["wins"]
            else:
                ps["losses"] += 1
                ps["consecutive_losses"] += 1
                if ps["losses"] > 0:
                    loss_total = ps["avg_loss"] * (ps["losses"] - 1) + abs(pnl)
                    ps["avg_loss"] = loss_total / ps["losses"]

            ps["total_pnl"] += pnl
            ps["last_5"].append(is_win)
            if len(ps["last_5"]) > 5:
                ps["last_5"] = ps["last_5"][-5:]

            # Quarantine check: consecutive losses
            if ps["consecutive_losses"] >= self.QUARANTINE_LOSS_STREAK:
                self._quarantine_pair(
                    pair,
                    f"{ps['consecutive_losses']} consecutive losses",
                    ps["consecutive_losses"],
                )

            # EV-based quarantine: poor EV AND low win rate over sufficient trades
            total_trades = ps["wins"] + ps["losses"]
            if total_trades >= self.EV_QUARANTINE_MIN_TRADES:
                pair_ev = ps["total_pnl"] / total_trades
                pair_wr = ps["wins"] / total_trades
                if pair_ev < self.EV_QUARANTINE_MAX_EV and pair_wr < self.EV_QUARANTINE_MAX_WR:
                    self._quarantine_pair(
                        pair,
                        f"EV={pair_ev:+.2f} < {self.EV_QUARANTINE_MAX_EV:+.2f} AND "
                        f"WR={pair_wr:.0%} < {self.EV_QUARANTINE_MAX_WR:.0%}",
                        ps["consecutive_losses"],
                    )

            # ── Update strategy stats ─────────────────────────────
            ss = self._strategy_stats[strategy]
            ss["wins" if is_win else "losses"] += 1
            ss["total_pnl"] += pnl

            # ── Update regime stats ───────────────────────────────
            rs = self._regime_stats[regime]
            rs["wins" if is_win else "losses"] += 1
            rs["total_pnl"] += pnl

            # ── Update hour stats ─────────────────────────────────
            try:
                hour = datetime.fromisoformat(t.get("opened_at", "")).hour
            except Exception:
                hour = datetime.now(timezone.utc).hour
            hs = self._hour_stats[hour]
            hs["wins" if is_win else "losses"] += 1
            hs["total_pnl"] += pnl

            # ── Adapt breakout threshold ──────────────────────────
            self._adapt_threshold(pair, is_win)

        log.info(
            f"BRAIN: Recorded {pair} {'WIN' if is_win else 'LOSS'} "
            f"GBP{pnl:+.2f} | Total: {self.total_trades} trades, "
            f"{self.total_wins}W/{self.total_trades - self.total_wins}L, "
            f"GBP{self.total_pnl:+.2f}"
        )

    def _adapt_threshold(self, pair: str, is_win: bool):
        """Tighten breakout threshold after losses, loosen after wins."""
        base = 0.007  # Default BREAKOUT_THRESH (raised from 0.004 after Session #3)
        current = self._breakout_thresh.get(pair, base)

        if not is_win:
            # Lost → require bigger breakout next time
            current = min(current + self.THRESH_ADJUST_STEP, 0.015)
        else:
            # Won → can slightly loosen
            current = max(current - self.THRESH_ADJUST_STEP * 0.5, 0.004)

        self._breakout_thresh[pair] = current

    # ── Quarantine helpers ─────────────────────────────────────────────

    def _quarantine_pair(self, pair: str, reason: str, losses: int):
        """Put a pair in quarantine for QUARANTINE_DURATION_H hours."""
        if pair in self._quarantine:
            return  # Already quarantined
        until = (datetime.now(timezone.utc) +
                 timedelta(hours=QUARANTINE_DURATION_H)).isoformat()
        self._quarantine[pair] = {
            "reason": reason,
            "until": until,
            "losses": losses,
        }
        log.warning(f"BRAIN: Quarantined {pair} for {QUARANTINE_DURATION_H}h — {reason}")
        if self._ledger:
            self._ledger.record("quarantine", pair=pair, data={
                "reason": reason, "until": until, "losses": losses,
            })

    def _clear_expired_quarantines(self):
        """Remove expired quarantine entries."""
        now = datetime.now(timezone.utc)
        expired = []
        for pair, q in self._quarantine.items():
            try:
                until = datetime.fromisoformat(q["until"])
                if until.tzinfo is None:
                    until = until.replace(tzinfo=timezone.utc)
                if now >= until:
                    expired.append(pair)
            except (ValueError, KeyError):
                expired.append(pair)
        for pair in expired:
            log.info(f"BRAIN: Quarantine expired for {pair}")
            del self._quarantine[pair]

    # ── Query methods ─────────────────────────────────────────────────

    def should_skip_pair(self, pair: str) -> bool:
        """True if pair is currently quarantined (with auto-expiry check)."""
        with self._lock:
            self._clear_expired_quarantines()
            return pair in self._quarantine

    def is_quarantined(self, pair: str) -> tuple[bool, str]:
        """Returns (is_quarantined, reason). Auto-clears expired."""
        with self._lock:
            self._clear_expired_quarantines()
            if pair in self._quarantine:
                return True, self._quarantine[pair]["reason"]
            return False, ""

    def should_skip_regime(self, regime: str) -> bool:
        """True if this regime has 0 wins with 3+ trades (learned to be unprofitable)."""
        with self._lock:
            rs = self._regime_stats.get(regime)
            if not rs:
                return False
            total = rs["wins"] + rs["losses"]
            return total >= 3 and rs["wins"] == 0

    def get_pair_confidence(self, pair: str) -> float:
        """0.0 (no confidence) to 1.0 (high confidence). Based on recent results."""
        with self._lock:
            ps = self._pair_stats.get(pair)
            if not ps:
                return 0.5  # Neutral for unknown pairs

            total = ps["wins"] + ps["losses"]
            if total < self.MIN_TRADES_FOR_ADAPTATION:
                return 0.5  # Not enough data

            win_rate = ps["wins"] / total
            # Weight recent performance more heavily
            recent = ps["last_5"]
            if recent:
                recent_wr = sum(recent) / len(recent)
                confidence = 0.4 * win_rate + 0.6 * recent_wr
            else:
                confidence = win_rate

            return max(0.1, min(1.0, confidence))

    def get_adjusted_breakout_thresh(self, pair: str) -> float:
        """Adaptive breakout threshold for this pair."""
        with self._lock:
            return self._breakout_thresh.get(pair, 0.007)

    def get_sizing_multiplier(self, pair: str, regime: str = "unknown") -> float:
        """
        Position size multiplier based on confidence.
        Delegates to StatisticalLearner (Wilson score CI) when available.
        Falls back to simple confidence-based multiplier.
        0.5x for low confidence, 1.0x for neutral, 1.5x for high confidence.
        """
        if self.should_skip_pair(pair):
            return 0.0
        if self._learner:
            return self._learner.get_sizing_multiplier(pair, regime)
        confidence = self.get_pair_confidence(pair)
        return 0.5 + confidence  # Range: 0.5 to 1.5

    def get_best_regime(self) -> str:
        """Which regime has the highest win rate?"""
        with self._lock:
            best = None
            best_wr = 0
            for regime, stats in self._regime_stats.items():
                total = stats["wins"] + stats["losses"]
                if total >= 3:
                    wr = stats["wins"] / total
                    if wr > best_wr:
                        best_wr = wr
                        best = regime
            return best or "unknown"

    def get_best_hours(self) -> list[int]:
        """Which hours have positive P&L?"""
        with self._lock:
            return [h for h, s in self._hour_stats.items() if s["total_pnl"] > 0]

    # ── Summary ───────────────────────────────────────────────────────

    def summary(self) -> dict:
        with self._lock:
            wr = (self.total_wins / self.total_trades * 100) if self.total_trades > 0 else 0
            ev = (self.total_pnl / self.total_trades) if self.total_trades > 0 else 0

            self._clear_expired_quarantines()
            pair_rankings = []
            for pair, ps in sorted(self._pair_stats.items(),
                                   key=lambda x: x[1]["total_pnl"], reverse=True):
                total = ps["wins"] + ps["losses"]
                pair_wr = ps["wins"] / total * 100 if total > 0 else 0
                quarantined, q_reason = False, ""
                if pair in self._quarantine:
                    quarantined = True
                    q_reason = self._quarantine[pair]["reason"]
                pair_rankings.append({
                    "pair": pair, "trades": total,
                    "win_rate": pair_wr, "pnl": ps["total_pnl"],
                    "quarantined": quarantined,
                    "quarantine_reason": q_reason,
                })

            return {
                "total_trades": self.total_trades,
                "wins": self.total_wins,
                "losses": self.total_trades - self.total_wins,
                "win_rate": wr,
                "total_pnl": self.total_pnl,
                "ev_per_trade": ev,
                "quarantined_pairs": {p: q["reason"] for p, q in self._quarantine.items()},
                "pair_rankings": pair_rankings,
                "adapted_thresholds": dict(self._breakout_thresh),
            }

    # ── Persistence ───────────────────────────────────────────────────

    def save(self):
        """Persist learning to disk."""
        with self._lock:
            self._clear_expired_quarantines()
            data = {
                "trades": self._trades[-500:],  # Keep last 500 trades
                "pair_stats": {k: dict(v) for k, v in self._pair_stats.items()},
                "strategy_stats": {k: dict(v) for k, v in self._strategy_stats.items()},
                "regime_stats": {k: dict(v) for k, v in self._regime_stats.items()},
                "hour_stats": {str(k): dict(v) for k, v in self._hour_stats.items()},
                "breakout_thresh": self._breakout_thresh,
                "quarantine": dict(self._quarantine),
                "total_trades": self.total_trades,
                "total_wins": self.total_wins,
                "total_pnl": self.total_pnl,
                "saved_at": datetime.now(timezone.utc).isoformat(),
            }
        os.makedirs(os.path.dirname(BRAIN_FILE), exist_ok=True)
        with open(BRAIN_FILE, "w") as f:
            json.dump(data, f, indent=2, default=str)
        log.info(f"BRAIN: Saved learning ({self.total_trades} trades) -> {BRAIN_FILE}")

    def load(self):
        """Load previous learning from disk."""
        if not Path(BRAIN_FILE).exists():
            log.info("BRAIN: No previous learning found — starting fresh")
            return

        try:
            with open(BRAIN_FILE) as f:
                data = json.load(f)

            self._trades = data.get("trades", [])
            self.total_trades = data.get("total_trades", 0)
            self.total_wins = data.get("total_wins", 0)
            self.total_pnl = data.get("total_pnl", 0.0)
            self._breakout_thresh = data.get("breakout_thresh", {})

            # Load quarantine (new format) or migrate from blacklist (old format)
            quarantine_data = data.get("quarantine", {})
            if quarantine_data:
                self._quarantine = quarantine_data
            else:
                # Migrate old blacklist format → quarantine with 4h expiry
                old_blacklist = data.get("blacklist", [])
                for pair in old_blacklist:
                    until = (datetime.now(timezone.utc) +
                             timedelta(hours=QUARANTINE_DURATION_H)).isoformat()
                    self._quarantine[pair] = {
                        "reason": "migrated from blacklist",
                        "until": until,
                        "losses": 0,
                    }

            # Clear any expired quarantines on load
            self._clear_expired_quarantines()

            for pair, stats in data.get("pair_stats", {}).items():
                self._pair_stats[pair].update(stats)
            for strat, stats in data.get("strategy_stats", {}).items():
                self._strategy_stats[strat].update(stats)
            for regime, stats in data.get("regime_stats", {}).items():
                self._regime_stats[regime].update(stats)
            for hour, stats in data.get("hour_stats", {}).items():
                self._hour_stats[int(hour)].update(stats)

            log.info(
                f"BRAIN: Loaded learning from {data.get('saved_at', '?')} — "
                f"{self.total_trades} trades, GBP{self.total_pnl:+.2f}, "
                f"{len(self._quarantine)} quarantined"
            )
        except Exception as e:
            log.error(f"BRAIN: Failed to load learning: {e}")
