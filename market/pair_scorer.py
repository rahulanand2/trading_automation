"""
Intelligent multi-factor pair scoring system.

Scores every coin on 12 quantitative criteria and produces a ranked
watchlist of the best trading opportunities in current market conditions.

Scoring philosophy:
  We want coins that are:
  1. Moving with clear direction (not random noise)
  2. Liquid enough to enter/exit cleanly
  3. Not overextended (room to continue the move)
  4. Uncorrelated with each other (portfolio diversification)
  5. In the right volatility band (not too quiet, not too chaotic)
  6. Showing genuine momentum (not just one spike)
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import pandas_ta as ta

log = logging.getLogger("pair_scorer")


@dataclass
class PairScore:
    """Complete intelligence profile for a single coin."""
    symbol:              str
    total_score:         float = 0.0
    rank:                int   = 0
    quote_currency:      str   = "USD"

    # Individual dimension scores (0-10 each)
    trend_score:         float = 0.0
    momentum_score:      float = 0.0
    volatility_score:    float = 0.0
    volume_score:        float = 0.0
    spread_score:        float = 0.0
    breakout_score:      float = 0.0
    regime_score:        float = 0.0
    rsi_score:           float = 0.0
    structure_score:     float = 0.0
    relative_strength:   float = 0.0
    liquidity_score:     float = 0.0
    pattern_score:       float = 0.0

    # Raw analytics
    price:               float = 0.0
    volume_24h_usd:      float = 0.0
    price_change_24h:    float = 0.0
    spread_bps:          float = 0.0
    atr_pct:             float = 0.0
    rsi_14:              float = 50.0
    adx:                 float = 20.0
    trend_direction:     str   = "NEUTRAL"
    market_regime:       str   = "UNKNOWN"
    recommended_strategy:str   = ""
    reason:              str   = ""

    # Risk classification
    risk_tier:           str   = "MEDIUM"
    max_position_pct:    float = 0.20


# Score dimension weights — tune the bot's trading personality
SCORE_WEIGHTS = {
    "trend_score":       0.20,
    "momentum_score":    0.18,
    "volatility_score":  0.12,
    "volume_score":      0.12,
    "spread_score":      0.10,
    "breakout_score":    0.08,
    "regime_score":      0.07,
    "rsi_score":         0.05,
    "structure_score":   0.03,
    "relative_strength": 0.03,
    "liquidity_score":   0.01,
    "pattern_score":     0.01,
}

assert abs(sum(SCORE_WEIGHTS.values()) - 1.0) < 0.001, "Weights must sum to 1.0"


class PairScorer:
    """
    Scores all candidate pairs and returns a ranked watchlist.

    Usage:
        scorer = PairScorer()
        watchlist = scorer.score_and_rank(candidates, top_n=15)
    """

    CANDLES_NEEDED = 300
    GRANULARITY    = "ONE_HOUR"

    def __init__(self):
        from market.pair_universe import _make_rest_client
        self._client = _make_rest_client()
        self._local = threading.local()

    def score_and_rank(self,
                       candidates: list,
                       top_n: int = 15) -> list[PairScore]:
        """Score all candidates and return top_n by composite score."""
        scores = []
        log.info(f"Scoring {len(candidates)} candidates...")

        if len(candidates) > 50:
            scores = self._score_parallel(candidates)
        else:
            for i, pair in enumerate(candidates):
                try:
                    score = self._score_pair(pair)
                    if score:
                        scores.append(score)
                    if (i + 1) % 5 == 0:
                        log.info(f"  Scored {i+1}/{len(candidates)}")
                        time.sleep(0.5)  # Rate limit
                except Exception as e:
                    log.debug(f"  Scoring failed for {pair.symbol}: {e}")

        scores.sort(key=lambda s: s.total_score, reverse=True)
        for rank, score in enumerate(scores, 1):
            score.rank = rank

        selected = self._apply_correlation_filter(scores, top_n)

        log.info(
            f"Scoring complete. Top {len(selected)} pairs:\n" +
            "\n".join(f"  #{s.rank:>2} {s.symbol:<15} score={s.total_score:.1f} "
                      f"regime={s.market_regime} strategy={s.recommended_strategy}"
                      for s in selected)
        )
        return selected

    def _score_parallel(self, candidates: list, workers: int = 4) -> list[PairScore]:
        """Score candidates in parallel using a thread pool."""
        scores = []
        lock = threading.Lock()
        done = [0]
        total = len(candidates)

        def _worker(pair):
            try:
                score = self._score_pair(pair)
                if score:
                    with lock:
                        scores.append(score)
                with lock:
                    done[0] += 1
                    if done[0] % 20 == 0:
                        log.info(f"  Scored {done[0]}/{total}")
            except Exception as e:
                log.debug(f"  Scoring failed for {pair.symbol}: {e}")

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker, p) for p in candidates]
            for f in as_completed(futures):
                pass  # Errors handled inside _worker

        log.info(f"  Parallel scoring complete: {len(scores)}/{total} scored")
        return scores

    def _score_pair(self, pair) -> Optional[PairScore]:
        """Score a single pair across all 12 dimensions."""
        df = self._fetch_candles(pair.symbol)
        if df is None or len(df) < 50:
            return None

        df = self._compute_indicators(df)
        if df is None or len(df) < 20:
            return None

        last = df.iloc[-1]
        price = float(last["close"])

        score = PairScore(
            symbol         = pair.symbol,
            quote_currency = getattr(pair, "quote_currency", "USD"),
            price          = pair.price or price,
            volume_24h_usd = pair.volume_24h_usd,
            price_change_24h = pair.price_change_24h,
            spread_bps     = pair.spread_bps,
        )

        # ── DIMENSION 1: Trend Score ──────────────────────────────
        ema20  = self._safe_float(last, "EMA_20")
        ema50  = self._safe_float(last, "EMA_50")
        ema200 = self._safe_float(last, "EMA_200")
        adx    = self._safe_float(last, "ADX_14", default=20.0)
        score.adx = adx

        trend_points = 0.0
        if ema200 and price > ema200:
            trend_points += 3.0
            score.trend_direction = "BULL"
        elif ema200 and price < ema200:
            trend_points += 2.0
            score.trend_direction = "BEAR"

        if ema20 and ema50:
            if ema20 > ema50:
                trend_points += 2.0
            else:
                trend_points += 1.0

        if adx >= 40:
            trend_points += 5.0
        elif adx >= 30:
            trend_points += 3.5
        elif adx >= 25:
            trend_points += 2.0
        elif adx >= 20:
            trend_points += 1.0

        score.trend_score = min(10.0, trend_points)

        # ── DIMENSION 2: Momentum Score ───────────────────────────
        roc5  = self._safe_float(last, "ROC_5", default=0.0)
        roc10 = self._safe_float(last, "ROC_10", default=0.0)
        roc20 = self._safe_float(last, "ROC_20", default=0.0)

        closes = df["close"].tail(5).values
        up_bars = sum(1 for i in range(1, len(closes)) if closes[i] > closes[i-1])

        momentum_points = 0.0
        if score.trend_direction == "BULL":
            momentum_points += min(5.0, max(0, roc5) * 2)
            momentum_points += 1.0 if roc10 > 0 else 0
            momentum_points += 1.0 if roc20 > 0 else 0
            momentum_points += (up_bars / 4) * 3.0
        else:
            momentum_points += min(5.0, max(0, -roc5) * 2)
            momentum_points += 1.0 if roc10 < 0 else 0
            down_bars = 4 - up_bars
            momentum_points += (down_bars / 4) * 3.0

        score.momentum_score = min(10.0, momentum_points)

        # ── DIMENSION 3: Volatility Score ─────────────────────────
        natr_col = [c for c in df.columns if c.startswith("NATR_")]
        if natr_col:
            natr = float(df[natr_col[0]].tail(5).mean())
        else:
            natr = float((df["high"] - df["low"]).tail(5).mean() / df["close"].tail(5).mean() * 100)

        score.atr_pct = natr

        if   natr > 8.0:   score.volatility_score = 2.0
        elif natr > 5.0:   score.volatility_score = 5.0
        elif natr > 3.0:   score.volatility_score = 9.0
        elif natr > 1.5:   score.volatility_score = 10.0
        elif natr > 0.8:   score.volatility_score = 7.0
        elif natr > 0.5:   score.volatility_score = 4.0
        else:              score.volatility_score = 1.0

        # ── DIMENSION 4: Volume Score ─────────────────────────────
        vol_ma20 = df["volume"].tail(20).mean()
        vol_last = df["volume"].tail(3).mean()
        vol_ratio = vol_last / vol_ma20 if vol_ma20 > 0 else 1.0

        if   vol_ratio >= 3.0: score.volume_score = 10.0
        elif vol_ratio >= 2.0: score.volume_score = 8.0
        elif vol_ratio >= 1.5: score.volume_score = 7.0
        elif vol_ratio >= 1.2: score.volume_score = 6.0
        elif vol_ratio >= 1.0: score.volume_score = 5.0
        elif vol_ratio >= 0.8: score.volume_score = 3.0
        else:                  score.volume_score = 1.0

        # ── DIMENSION 5: Spread Score ─────────────────────────────
        spr = pair.spread_bps
        if   spr <= 5:   score.spread_score = 10.0
        elif spr <= 10:  score.spread_score = 9.0
        elif spr <= 15:  score.spread_score = 8.0
        elif spr <= 20:  score.spread_score = 7.0
        elif spr <= 30:  score.spread_score = 5.0
        elif spr <= 40:  score.spread_score = 3.0
        elif spr <= 50:  score.spread_score = 1.0
        else:            score.spread_score = 0.0

        # ── DIMENSION 6: Breakout Score ───────────────────────────
        high_20  = float(df["high"].tail(20).max())
        low_20   = float(df["low"].tail(20).min())
        range_20 = high_20 - low_20

        if range_20 > 0:
            pct_from_high = abs(price - high_20) / range_20
            pct_from_low  = abs(price - low_20)  / range_20

            if pct_from_high < 0.05 and score.trend_direction == "BULL":
                score.breakout_score = 10.0
            elif pct_from_low < 0.10 and score.trend_direction == "BULL":
                score.breakout_score = 7.0
            elif pct_from_high < 0.05:
                score.breakout_score = 5.0
            else:
                score.breakout_score = 3.0

        # ── DIMENSION 7: Regime Score ─────────────────────────────
        if adx > 25 and score.trend_direction == "BULL":
            score.market_regime = "BULL_TREND"
            score.regime_score  = 10.0
        elif adx > 25 and score.trend_direction == "BEAR":
            score.market_regime = "BEAR_TREND"
            score.regime_score  = 7.0
        elif adx < 20 and natr < 2.0:
            score.market_regime = "LOW_VOL_RANGE"
            score.regime_score  = 6.0
        elif adx < 20 and natr > 3.0:
            score.market_regime = "HIGH_VOL_CHOP"
            score.regime_score  = 4.0
        else:
            score.market_regime = "TRANSITIONING"
            score.regime_score  = 5.0

        # ── DIMENSION 8: RSI Score ────────────────────────────────
        rsi_col = [c for c in df.columns if c.startswith("RSI_")]
        rsi = float(df[rsi_col[0]].iloc[-1]) if rsi_col else 50.0
        score.rsi_14 = rsi

        if score.trend_direction == "BULL":
            if   40 <= rsi <= 60:  score.rsi_score = 10.0
            elif 60 < rsi <= 70:   score.rsi_score = 7.0
            elif 30 <= rsi < 40:   score.rsi_score = 9.0
            elif rsi > 70:         score.rsi_score = 3.0
            elif rsi < 30:         score.rsi_score = 5.0
        else:
            if   40 <= rsi <= 60:  score.rsi_score = 10.0
            elif 30 <= rsi < 40:   score.rsi_score = 7.0
            elif 60 < rsi <= 70:   score.rsi_score = 9.0
            elif rsi < 30:         score.rsi_score = 3.0
            else:                  score.rsi_score = 5.0

        # ── DIMENSION 9: Structure Score ──────────────────────────
        recent = df.tail(10)
        avg_body  = abs(recent["close"] - recent["open"]).mean()
        avg_range = (recent["high"] - recent["low"]).mean()
        wick_ratio = 1 - (avg_body / avg_range) if avg_range > 0 else 0.5
        score.structure_score = 10.0 * (1 - wick_ratio)

        # ── DIMENSION 10: Relative Strength ───────────────────────
        coin_change = pair.price_change_24h
        if   coin_change > 5:   score.relative_strength = 10.0
        elif coin_change > 2:   score.relative_strength = 8.0
        elif coin_change > 0:   score.relative_strength = 6.0
        elif coin_change > -2:  score.relative_strength = 4.0
        else:                   score.relative_strength = 2.0

        # ── DIMENSION 11: Liquidity Score ─────────────────────────
        vol = pair.volume_24h_usd
        if   vol >= 1_000_000_000: score.liquidity_score = 10.0
        elif vol >= 100_000_000:   score.liquidity_score = 9.0
        elif vol >= 50_000_000:    score.liquidity_score = 8.0
        elif vol >= 20_000_000:    score.liquidity_score = 7.0
        elif vol >= 10_000_000:    score.liquidity_score = 6.0
        elif vol >= 5_000_000:     score.liquidity_score = 5.0
        elif vol >= 1_000_000:     score.liquidity_score = 3.0
        else:                      score.liquidity_score = 0.0

        # ── DIMENSION 12: Pattern Score ───────────────────────────
        macd_col  = [c for c in df.columns if "MACD_" in c and "s_" not in c and "h_" not in c]
        macds_col = [c for c in df.columns if "MACDs_" in c]

        if macd_col and macds_col and len(df) >= 3:
            macd_val  = float(df[macd_col[0]].iloc[-1])
            macd_sig  = float(df[macds_col[0]].iloc[-1])
            macd_prev = float(df[macd_col[0]].iloc[-2])
            sig_prev  = float(df[macds_col[0]].iloc[-2])

            if macd_prev < sig_prev and macd_val > macd_sig:
                score.pattern_score = 10.0
            elif macd_prev > sig_prev and macd_val < macd_sig:
                score.pattern_score = 8.0
            elif macd_val > macd_sig:
                score.pattern_score = 5.0
            else:
                score.pattern_score = 3.0

        # ── COMPOSITE SCORE ───────────────────────────────────────
        raw = sum(
            SCORE_WEIGHTS[dim] * getattr(score, dim)
            for dim in SCORE_WEIGHTS
        )
        score.total_score = round(raw * 10, 2)  # Scale to 0-100

        # ── STRATEGY RECOMMENDATION ──────────────────────────────
        # Use multi_strategy for ALL regimes — it's the only strategy
        # with proven positive EV at real fees. rsi_mean_reversion
        # generates ~0 signals on 1h candles in range/chop markets.
        score.recommended_strategy = "multi_strategy"

        # ── RISK TIER ─────────────────────────────────────────────
        # v15: Increased position sizes — larger trades reduce fee drag
        if pair.volume_24h_usd >= 100_000_000 and pair.spread_bps <= 10:
            score.risk_tier        = "LOW"
            score.max_position_pct = 0.35
        elif pair.volume_24h_usd >= 20_000_000 and pair.spread_bps <= 25:
            score.risk_tier        = "MEDIUM"
            score.max_position_pct = 0.30
        elif pair.volume_24h_usd >= 5_000_000:
            score.risk_tier        = "MEDIUM_HIGH"
            score.max_position_pct = 0.25
        else:
            score.risk_tier        = "HIGH"
            score.max_position_pct = 0.20

        if getattr(pair, "is_high_risk", False):
            score.risk_tier        = "HIGH"
            score.max_position_pct = 0.15

        score.reason = (
            f"Score {score.total_score:.0f}/100 | "
            f"Regime={score.market_regime} | "
            f"Trend={score.trend_direction} ADX={adx:.0f} | "
            f"RSI={rsi:.0f} | "
            f"Vol=${pair.volume_24h_usd/1e6:.0f}M | "
            f"Spread={pair.spread_bps:.0f}bps"
        )
        return score

    def _apply_correlation_filter(self, scores: list, top_n: int) -> list:
        """Select top N pairs while enforcing:
        1. One pair per base currency (BTC-USD and BTC-EUR are duplicates)
        2. Category diversification (max 2 per sector)
        """
        # Categories by BASE currency (works for any quote currency)
        _BASE_CATEGORIES = {
            "BTC":  {"BTC"},
            "ETH":  {"ETH"},
            "L1":   {"SOL", "AVAX", "ADA", "DOT", "ATOM", "NEAR", "ALGO",
                     "ICP", "HBAR", "APT", "SUI", "SEI", "TIA"},
            "L2":   {"MATIC", "ARB", "OP", "IMX", "METIS", "STRK", "MANTA"},
            "DEFI": {"UNI", "AAVE", "CRV", "SNX", "COMP", "MKR", "SUSHI",
                     "YFI", "BAL", "LINK", "GRT", "DYDX"},
            "AI":   {"FET", "AGIX", "OCEAN", "RLC", "NMR", "RNDR", "TAO"},
            "MEME": {"DOGE", "SHIB", "PEPE", "BONK", "WIF", "FLOKI"},
        }
        _base_to_cat = {}
        for cat, bases in _BASE_CATEGORIES.items():
            for b in bases:
                _base_to_cat[b] = cat

        def get_base(symbol):
            return symbol.rsplit("-", 1)[0] if "-" in symbol else symbol

        def get_category(symbol):
            return _base_to_cat.get(get_base(symbol), "OTHER")

        selected   = []
        cat_counts = {}
        seen_bases = set()  # Only one quote variant per base currency
        MAX_PER_CAT = 2 if top_n <= 50 else 999

        for score in scores:
            if len(selected) >= top_n:
                break
            base = get_base(score.symbol)
            if base in seen_bases:
                continue  # Already have this coin in a different quote currency
            cat = get_category(score.symbol)
            if cat_counts.get(cat, 0) >= MAX_PER_CAT:
                continue
            selected.append(score)
            cat_counts[cat] = cat_counts.get(cat, 0) + 1
            seen_bases.add(base)

        return selected

    def _get_client(self):
        """Return a thread-local REST client for safe parallel use."""
        client = getattr(self._local, "client", None)
        if client is None:
            from market.pair_universe import _make_rest_client
            client = _make_rest_client()
            self._local.client = client
        return client

    def _fetch_candles(self, symbol: str) -> Optional[pd.DataFrame]:
        """Fetch historical candles from Coinbase REST API."""
        try:
            now = int(time.time())
            start = str(now - self.CANDLES_NEEDED * 3600)
            end = str(now)

            resp = self._get_client().get_candles(
                product_id  = symbol,
                start       = start,
                end         = end,
                granularity = self.GRANULARITY,
            )
            candles = getattr(resp, "candles", None) or resp.get("candles", [])
            if not candles:
                return None

            rows = []
            for c in candles:
                rows.append({
                    "timestamp": int(getattr(c, "start", 0) or c.get("start", 0)),
                    "open":   float(getattr(c, "open", 0) or c.get("open", 0)),
                    "high":   float(getattr(c, "high", 0) or c.get("high", 0)),
                    "low":    float(getattr(c, "low", 0) or c.get("low", 0)),
                    "close":  float(getattr(c, "close", 0) or c.get("close", 0)),
                    "volume": float(getattr(c, "volume", 0) or c.get("volume", 0)),
                })

            df = pd.DataFrame(rows)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
            df = df.set_index("timestamp").sort_index()
            df = df[~df.index.duplicated(keep="last")]
            return df

        except Exception as e:
            log.debug(f"Candle fetch failed for {symbol}: {e}")
            return None

    def _compute_indicators(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """Compute all indicators needed for scoring."""
        try:
            df = df.copy()
            df.ta.ema(length=20,  append=True)
            df.ta.ema(length=50,  append=True)
            df.ta.ema(length=200, append=True)
            df.ta.rsi(length=14,  append=True)
            df.ta.macd(fast=12, slow=26, signal=9, append=True)
            df.ta.adx(length=14,  append=True)
            df.ta.natr(length=14, append=True)
            df.ta.roc(length=5,   append=True)
            df.ta.roc(length=10,  append=True)
            df.ta.roc(length=20,  append=True)
            # Only drop rows where core indicators are NaN (not EMA_200)
            core_cols = [c for c in df.columns if c.startswith(("RSI_", "MACD_", "ADX_", "NATR_"))]
            if core_cols:
                df.dropna(subset=core_cols, inplace=True)
            return df
        except Exception as e:
            log.debug(f"Indicator compute error: {e}")
            return None

    @staticmethod
    def _safe_float(row, col_pattern: str, default: float = 0.0) -> float:
        try:
            cols = [c for c in row.index if col_pattern in c]
            return float(row[cols[0]]) if cols else default
        except Exception:
            return default
