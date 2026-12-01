"""
brain/information_edge/regime_detector.py — Market regime detection.

Combines deterministic market signals with Claude API reasoning to
classify the current macro regime. Broadcasts hourly to state store.

Deterministic inputs:
  - VIX level and term structure
  - DXY (dollar strength)
  - UK gilt yields
  - FTSE 100 momentum
  - Betfair political market volatility
  - Crypto Fear & Greed index

Claude API: synthesizes inputs into regime classification.

Output: RISK_ON | RISK_OFF | TRANSITIONING | CRISIS

V2 module — part of the Information Edge layer.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from config.settings import settings
from brain.information_edge.prompts import REGIME_DETECTION_PROMPT

log = logging.getLogger("regime_detector")

# ── Regime thresholds (deterministic scoring) ─────────────────────────
VIX_LOW = 15.0       # Below = RISK_ON signal
VIX_HIGH = 25.0      # Above = RISK_OFF signal
VIX_CRISIS = 35.0    # Above = CRISIS signal

DXY_STRONG = 105.0   # Dollar strength → RISK_OFF signal
DXY_WEAK = 100.0     # Dollar weakness → RISK_ON signal

FEAR_GREED_FEAR = 25       # Below = RISK_OFF
FEAR_GREED_GREED = 75      # Above = RISK_ON

BROADCAST_INTERVAL_S = 3600  # 1 hour


@dataclass
class RegimeClassification:
    """Result of a regime detection run."""

    regime: str                           # RISK_ON, RISK_OFF, TRANSITIONING, CRISIS
    confidence: float                     # 0.0-1.0
    primary_driver: str                   # What's driving classification
    risk_factors: list[str] = field(default_factory=list)
    recommended_exposure: float = 1.0     # 0.0 = fully hedged, 1.0 = full
    deterministic_score: float = 0.0      # Score from deterministic inputs
    claude_regime: str = ""               # Claude's classification
    reasoning: str = ""
    timestamp: str = ""

    def to_dict(self) -> dict:
        return {
            "regime": self.regime,
            "confidence": round(self.confidence, 3),
            "primary_driver": self.primary_driver,
            "risk_factors": self.risk_factors,
            "recommended_exposure": round(self.recommended_exposure, 2),
            "deterministic_score": round(self.deterministic_score, 3),
            "claude_regime": self.claude_regime,
            "reasoning": self.reasoning,
            "timestamp": self.timestamp,
        }


@dataclass
class MarketInputs:
    """Deterministic market inputs for regime scoring."""

    vix: float = 20.0
    vix_direction: str = "flat"           # "rising", "falling", "flat"
    dxy: float = 103.0
    dxy_direction: str = "flat"
    uk_gilt_10y: float = 4.0
    uk_gilt_direction: str = "flat"
    ftse_100_change_pct: float = 0.0      # 24h change
    betfair_political_vol: float = 0.0    # Implied volatility of political markets
    crypto_fear_greed: int = 50           # 0-100 index
    sp500_change_pct: float = 0.0         # 24h change

    def to_dict(self) -> dict:
        return {
            "vix": self.vix,
            "vix_direction": self.vix_direction,
            "dxy": self.dxy,
            "dxy_direction": self.dxy_direction,
            "uk_gilt_10y": self.uk_gilt_10y,
            "uk_gilt_direction": self.uk_gilt_direction,
            "ftse_100_change_pct": self.ftse_100_change_pct,
            "betfair_political_vol": self.betfair_political_vol,
            "crypto_fear_greed": self.crypto_fear_greed,
            "sp500_change_pct": self.sp500_change_pct,
        }


class RegimeDetector:
    """Market regime classifier using deterministic signals + Claude API.

    Usage:
        detector = RegimeDetector()
        inputs = MarketInputs(vix=28.5, vix_direction="rising", ...)
        regime = await detector.classify(inputs)
        print(regime.regime)  # "RISK_OFF"
    """

    def __init__(self, model: str | None = None, use_claude: bool = True):
        self._model = model if model is not None else settings.llm_model_default
        self._use_claude = use_claude
        self._client = None
        # -inf means "never broadcast", so the first should_broadcast() is True.
        # time.monotonic() counts from boot, so 0.0 would suppress the first
        # broadcast on any host that booted less than BROADCAST_INTERVAL_S ago.
        self._last_broadcast = float("-inf")
        self._last_regime: Optional[RegimeClassification] = None

    def _get_client(self):
        if self._client is None and self._use_claude:
            try:
                import anthropic
                self._client = anthropic.Anthropic()
            except (ImportError, Exception) as e:
                log.warning(f"Claude API not available for regime detection: {e}")
                self._use_claude = False
        return self._client

    def score_deterministic(self, inputs: MarketInputs) -> tuple[float, str, list[str]]:
        """Score regime from deterministic market data.

        Returns:
            (score, primary_driver, risk_factors)
            Score: -1.0 (CRISIS) to +1.0 (RISK_ON)
        """
        score = 0.0
        risk_factors = []
        drivers = []

        # VIX scoring (most important)
        if inputs.vix >= VIX_CRISIS:
            score -= 0.40
            risk_factors.append(f"VIX at crisis level ({inputs.vix:.1f})")
            drivers.append("VIX_CRISIS")
        elif inputs.vix >= VIX_HIGH:
            score -= 0.20
            risk_factors.append(f"VIX elevated ({inputs.vix:.1f})")
            drivers.append("VIX_HIGH")
        elif inputs.vix <= VIX_LOW:
            score += 0.20
            drivers.append("VIX_LOW")

        # VIX direction
        if inputs.vix_direction == "rising":
            score -= 0.10
        elif inputs.vix_direction == "falling":
            score += 0.10

        # DXY scoring
        if inputs.dxy >= DXY_STRONG:
            score -= 0.10
            risk_factors.append(f"Strong dollar ({inputs.dxy:.1f})")
        elif inputs.dxy <= DXY_WEAK:
            score += 0.10

        # Equity momentum
        if inputs.sp500_change_pct < -2.0:
            score -= 0.15
            risk_factors.append(f"S&P500 down {inputs.sp500_change_pct:.1f}%")
        elif inputs.sp500_change_pct > 1.0:
            score += 0.10

        if inputs.ftse_100_change_pct < -2.0:
            score -= 0.10
            risk_factors.append(f"FTSE100 down {inputs.ftse_100_change_pct:.1f}%")
        elif inputs.ftse_100_change_pct > 1.0:
            score += 0.05

        # Crypto Fear & Greed
        if inputs.crypto_fear_greed <= FEAR_GREED_FEAR:
            score -= 0.10
            risk_factors.append(f"Crypto Fear index at {inputs.crypto_fear_greed}")
        elif inputs.crypto_fear_greed >= FEAR_GREED_GREED:
            score += 0.10

        # UK gilts — rising yields = risk-off for bonds
        if inputs.uk_gilt_direction == "rising" and inputs.uk_gilt_10y > 4.5:
            score -= 0.05
            risk_factors.append(f"UK gilts under pressure ({inputs.uk_gilt_10y:.2f}%)")

        # Determine primary driver
        primary = drivers[0] if drivers else "MIXED_SIGNALS"
        if score < -0.30:
            primary = f"VIX={inputs.vix:.0f}" if inputs.vix > VIX_HIGH else primary

        return (max(-1.0, min(1.0, score)), primary, risk_factors)

    def deterministic_to_regime(self, score: float) -> tuple[str, float]:
        """Convert deterministic score to regime label and confidence.

        Returns:
            (regime, confidence)
        """
        if score <= -0.35:
            return ("CRISIS", min(0.90, abs(score)))
        if score <= -0.15:
            return ("RISK_OFF", min(0.85, 0.5 + abs(score)))
        if score >= 0.15:
            return ("RISK_ON", min(0.85, 0.5 + score))
        return ("TRANSITIONING", 0.50)

    async def _claude_classify(self, inputs: MarketInputs) -> dict:
        """Ask Claude to classify regime given market inputs."""
        client = self._get_client()
        if not client:
            return {}

        user_msg = (
            f"Current market data:\n{json.dumps(inputs.to_dict(), indent=2)}\n\n"
            f"Classify the current macro regime. Respond ONLY with JSON."
        )

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=1000,
                system=REGIME_DETECTION_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = response.content[0].text.strip()
            if text.startswith("```"):
                lines = text.split("\n")
                lines = [l for l in lines if not l.strip().startswith("```")]
                text = "\n".join(lines)
            return json.loads(text)
        except Exception as e:
            log.warning(f"Claude regime classification failed: {e}")
            return {}

    async def classify(self, inputs: MarketInputs) -> RegimeClassification:
        """Classify current regime using deterministic + Claude analysis.

        The deterministic score provides the baseline. Claude adds nuance
        and can override if its reasoning is compelling (high confidence).

        Args:
            inputs: Current market data.

        Returns:
            RegimeClassification with final regime.
        """
        # Deterministic scoring
        det_score, primary_driver, risk_factors = self.score_deterministic(inputs)
        det_regime, det_confidence = self.deterministic_to_regime(det_score)

        # Claude analysis (optional)
        claude_regime = ""
        claude_reasoning = ""
        claude_exposure = det_confidence

        if self._use_claude:
            claude_result = await self._claude_classify(inputs)
            if claude_result and "regime" in claude_result:
                claude_regime = claude_result["regime"]
                claude_reasoning = claude_result.get("reasoning", "")
                claude_confidence = claude_result.get("confidence", 0.5)
                claude_exposure = claude_result.get("recommended_exposure", 0.5)

                # If Claude and deterministic agree, boost confidence
                if claude_regime == det_regime:
                    det_confidence = min(0.95, det_confidence + 0.15)
                # If Claude disagrees with high confidence, consider override
                elif claude_confidence > 0.80 and det_confidence < 0.60:
                    det_regime = claude_regime
                    det_confidence = claude_confidence * 0.8
                    primary_driver = f"Claude override: {claude_reasoning[:80]}"

        # Calculate recommended exposure
        if det_regime == "CRISIS":
            exposure = 0.10
        elif det_regime == "RISK_OFF":
            exposure = 0.40
        elif det_regime == "TRANSITIONING":
            exposure = 0.60
        else:
            exposure = 1.0

        result = RegimeClassification(
            regime=det_regime,
            confidence=round(det_confidence, 3),
            primary_driver=primary_driver,
            risk_factors=risk_factors,
            recommended_exposure=exposure,
            deterministic_score=det_score,
            claude_regime=claude_regime,
            reasoning=claude_reasoning,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )

        self._last_regime = result
        return result

    def should_broadcast(self) -> bool:
        """Check if enough time has passed for a broadcast."""
        return time.monotonic() - self._last_broadcast >= BROADCAST_INTERVAL_S

    def mark_broadcast(self) -> None:
        """Mark that a broadcast was sent."""
        self._last_broadcast = time.monotonic()

    @property
    def last_regime(self) -> Optional[RegimeClassification]:
        return self._last_regime
