"""Converts raw text descriptions of trading strategies into StrategySpec objects.

Two parsing modes:
  1. Rule-based (always available) — regex extraction of indicator patterns.
  2. LLM-based (optional) — uses Claude API via the anthropic SDK.

The parser is intentionally conservative: it returns None rather than producing a
low-quality spec.  At least 2 entry rules must be detected for a valid parse.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Optional

from strategies.strategy_spec import EntryRule, ExitRule, SizingRule, StrategySpec

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns for rule-based indicator detection
# ---------------------------------------------------------------------------

_RSI_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"rsi\s*(?:below|<|under)\s*(\d+)", re.I),
     None),  # sentinel — value extracted dynamically
    (re.compile(r"rsi\s*(?:above|>|over)\s*(\d+)", re.I),
     None),
    (re.compile(r"\boversold\b", re.I),
     EntryRule(indicator="rsi", condition="lt", value=30, weight=1.0)),
    (re.compile(r"\boverbought\b", re.I),
     EntryRule(indicator="rsi", condition="gt", value=70, weight=1.0)),
]

_MACD_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"macd\s*(?:cross(?:es)?(?:\s*(?:above|over|up)))", re.I),
     EntryRule(indicator="macd_hist", condition="cross_above", value=0, weight=1.0)),
    (re.compile(r"macd\s*(?:cross(?:es)?(?:\s*(?:below|under|down)))", re.I),
     EntryRule(indicator="macd_hist", condition="cross_below", value=0, weight=1.0)),
    (re.compile(r"macd\s*(?:bullish|positive)", re.I),
     EntryRule(indicator="macd_hist", condition="gt", value=0, weight=1.0)),
    (re.compile(r"macd\s*(?:bearish|negative)", re.I),
     EntryRule(indicator="macd_hist", condition="lt", value=0, weight=1.0)),
    (re.compile(r"macd\s*histogram", re.I),
     EntryRule(indicator="macd_hist", condition="gt", value=0, weight=0.8)),
]

_EMA_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"(?:price\s+)?above\s+ema", re.I),
     EntryRule(indicator="ema_cross", condition="gt", value=0, weight=1.0)),
    (re.compile(r"(?:price\s+)?below\s+ema", re.I),
     EntryRule(indicator="ema_cross", condition="lt", value=0, weight=1.0)),
    (re.compile(r"golden\s*cross", re.I),
     EntryRule(indicator="ema_cross", condition="cross_above", value=0, weight=1.2)),
    (re.compile(r"death\s*cross", re.I),
     EntryRule(indicator="ema_cross", condition="cross_below", value=0, weight=1.2)),
    (re.compile(r"ema\s*(?:9|20|50)\b", re.I),
     EntryRule(indicator="ema_cross", condition="gt", value=0, weight=0.8)),
]

_BB_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"bollinger\s*squeeze", re.I),
     EntryRule(indicator="bb_position", condition="lt", value=0.2, weight=1.0)),
    (re.compile(r"bb\s*breakout", re.I),
     EntryRule(indicator="bb_position", condition="gt", value=1.0, weight=1.0)),
    (re.compile(r"price\s+above\s+upper\s+band", re.I),
     EntryRule(indicator="bb_position", condition="gt", value=1.0, weight=1.0)),
    (re.compile(r"price\s+below\s+lower\s+band", re.I),
     EntryRule(indicator="bb_position", condition="lt", value=0.0, weight=1.0)),
]

_SUPERTREND_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"supertrend\s*bullish", re.I),
     EntryRule(indicator="supertrend", condition="gt", value=0, weight=1.0)),
    (re.compile(r"supertrend\s*bearish", re.I),
     EntryRule(indicator="supertrend", condition="lt", value=0, weight=1.0)),
]

_ADX_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"adx\s*(?:above|>|over)\s*(\d+)", re.I),
     None),  # value extracted dynamically
    (re.compile(r"strong\s*trend", re.I),
     EntryRule(indicator="adx", condition="gt", value=25, weight=0.8)),
]

_VOLUME_PATTERNS: list[tuple[re.Pattern, EntryRule]] = [
    (re.compile(r"high\s*volume", re.I),
     EntryRule(indicator="rvol", condition="gt", value=1.5, weight=0.8)),
    (re.compile(r"volume\s*spike", re.I),
     EntryRule(indicator="rvol", condition="gt", value=2.0, weight=1.0)),
    (re.compile(r"\brvol\b", re.I),
     EntryRule(indicator="rvol", condition="gt", value=1.5, weight=0.8)),
]

# Mapping from indicator name to a short label used when generating strategy names.
_INDICATOR_LABELS: dict[str, str] = {
    "rsi": "RSI",
    "macd_hist": "MACD",
    "ema_cross": "EMA",
    "bb_position": "BB",
    "supertrend": "SuperTrend",
    "adx": "ADX",
    "rvol": "Volume",
}

# Regime-detection patterns
_REGIME_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bbull(?:ish)?\b|\buptrend\b", re.I), "BULL_TREND"),
    (re.compile(r"\bbear(?:ish)?\b|\bdowntrend\b", re.I), "BEAR_TREND"),
    (re.compile(r"\brange\b|\bsideways\b|\branging\b", re.I), "LOW_VOL_RANGE"),
]

# Direction-detection patterns
_DIRECTION_HINTS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\blong\b|\bbuy\b", re.I), "long"),
    (re.compile(r"\bshort\b|\bsell\b", re.I), "short"),
]

# ---------------------------------------------------------------------------
# LLM system prompt
# ---------------------------------------------------------------------------

_LLM_SYSTEM_PROMPT = """You are a trading strategy parser.  Given a raw text description
of a trading strategy, extract it into the following JSON structure.

Available indicators for entry rules:
  rsi, macd_hist, ema_cross, bb_position, supertrend, adx, stoch_rsi, cci,
  obv_trend, rvol, atr_pct, vwap_position

Available conditions: gt, lt, gte, lte, eq, cross_above, cross_below

Available regimes: BULL_TREND, BEAR_TREND, TRANSITIONING, LOW_VOL_RANGE, HIGH_VOL_CHOP

Available directions: long, short, both

Return ONLY valid JSON (no markdown, no explanation) with this schema:
{
  "name": "<short descriptive name>",
  "description": "<1-2 sentence summary>",
  "regime_targets": ["<regime>", ...],
  "direction": "long" | "short" | "both",
  "entry_rules": [
    {"indicator": "<indicator>", "condition": "<condition>", "value": <number>, "weight": <number>}
  ],
  "exit_rules": [
    {"indicator": "<indicator>", "condition": "<condition>", "value": <number>, "exit_type": "close" | "trailing"}
  ],
  "sizing": {"base_pct": <number>, "scale_with": "fixed" | "atr" | "confidence", "max_pct": <number>},
  "min_score_pct": <number between 0 and 1>,
  "tags": ["<tag>", ...]
}

Be conservative.  Only include rules that are clearly stated in the text.
If the text is too vague to extract at least 2 entry rules, return {"error": "insufficient detail"}.
"""


class StrategyParser:
    """Converts raw text descriptions of trading strategies into StrategySpec objects.

    Parameters
    ----------
    use_llm : bool
        If True, attempt to import the ``anthropic`` SDK and use the Claude API
        for parsing.  Falls back to rule-based parsing when the SDK is missing
        or the API call fails.
    """

    def __init__(self, use_llm: bool = False) -> None:
        self._has_anthropic: bool = False
        self._client = None

        if use_llm:
            try:
                import anthropic  # type: ignore[import-untyped]

                self._client = anthropic.Anthropic()
                self._has_anthropic = True
                logger.info("Anthropic SDK available — LLM parsing enabled")
            except (ImportError, Exception) as exc:
                logger.warning(
                    "Anthropic SDK not available (%s) — falling back to rule-based parsing",
                    exc,
                )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def parse(self, text: str, source_url: str = "") -> Optional[StrategySpec]:
        """Parse *text* into a :class:`StrategySpec`.

        Tries LLM parsing first (if available), then rule-based parsing.
        Returns ``None`` when no valid strategy can be extracted.
        """
        if not text or not text.strip():
            return None

        # Try LLM first when available.
        if self._has_anthropic and self._client is not None:
            result = self._parse_with_llm(text, source_url)
            if result is not None:
                return result
            logger.info("LLM parse returned None — falling back to rule-based")

        return self._parse_rule_based(text, source_url)

    # ------------------------------------------------------------------
    # Rule-based parsing
    # ------------------------------------------------------------------

    def _parse_rule_based(self, text: str, source_url: str) -> Optional[StrategySpec]:
        """Extract a strategy spec from *text* using regex pattern matching.

        Returns ``None`` if fewer than 2 entry rules are detected.
        """
        entry_rules: list[EntryRule] = []
        seen_indicators: list[str] = []  # preserve insertion order for naming

        # --- Scan all pattern groups ---
        for patterns in (
            _RSI_PATTERNS,
            _MACD_PATTERNS,
            _EMA_PATTERNS,
            _BB_PATTERNS,
            _SUPERTREND_PATTERNS,
            _ADX_PATTERNS,
            _VOLUME_PATTERNS,
        ):
            for regex, static_rule in patterns:
                match = regex.search(text)
                if match is None:
                    continue

                if static_rule is not None:
                    rule = EntryRule(
                        indicator=static_rule.indicator,
                        condition=static_rule.condition,
                        value=static_rule.value,
                        weight=static_rule.weight,
                    )
                else:
                    # Dynamic value extraction — the first capture group holds the number.
                    rule = self._build_dynamic_rule(regex, match)
                    if rule is None:
                        continue

                # Avoid duplicate indicators (keep the first match per indicator).
                if rule.indicator not in seen_indicators:
                    seen_indicators.append(rule.indicator)
                    entry_rules.append(rule)
                break  # one match per pattern group is enough

        # --- Minimum quality gate ---
        if len(entry_rules) < 2:
            logger.debug(
                "Rule-based parse found only %d entry rule(s) — rejecting",
                len(entry_rules),
            )
            return None

        # --- Detect regime hints ---
        regime_targets: list[str] = []
        for regex, regime in _REGIME_HINTS:
            if regex.search(text):
                regime_targets.append(regime)
        if not regime_targets:
            # Default: usable in bull and transitioning regimes (conservative).
            regime_targets = ["BULL_TREND", "TRANSITIONING"]

        # --- Detect direction ---
        direction = "both"
        for regex, dir_label in _DIRECTION_HINTS:
            if regex.search(text):
                direction = dir_label
                break

        # --- Generate a readable name ---
        label_parts = [
            _INDICATOR_LABELS.get(ind, ind) for ind in seen_indicators[:2]
        ]
        name = "_".join(label_parts).lower() + "_parsed"

        # --- Default exit rules: RSI-based close + trailing ---
        exit_rules: list[ExitRule] = [
            ExitRule(indicator="rsi", condition="gt", value=75, exit_type="close"),
            ExitRule(indicator="atr_pct", condition="gt", value=0.03, exit_type="trailing"),
        ]

        spec = StrategySpec(
            id=StrategySpec.new_id(),
            name=name,
            description=f"Auto-parsed strategy with {len(entry_rules)} entry rules",
            regime_targets=regime_targets,
            entry_rules=entry_rules,
            exit_rules=exit_rules,
            sizing=SizingRule(),
            source="harvested",
            source_url=source_url,
            direction=direction,
            min_score_pct=0.55,
            tags=["parsed", "rule-based"],
        )

        logger.info(
            "Rule-based parse succeeded: %s (%d rules, direction=%s)",
            name,
            len(entry_rules),
            direction,
        )
        return spec

    # ------------------------------------------------------------------
    # LLM-based parsing
    # ------------------------------------------------------------------

    def _parse_with_llm(self, text: str, source_url: str) -> Optional[StrategySpec]:
        """Use Claude API to extract a strategy spec from *text*.

        Returns ``None`` on any failure (API error, invalid JSON, etc.).
        """
        try:
            response = self._client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=1024,
                system=_LLM_SYSTEM_PROMPT,
                messages=[
                    {"role": "user", "content": text},
                ],
            )

            raw = response.content[0].text.strip()

            # Strip markdown fences if the model wraps the JSON.
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*", "", raw)
                raw = re.sub(r"\s*```$", "", raw)

            data = json.loads(raw)

            # Check for explicit error from the model.
            if "error" in data:
                logger.info("LLM indicated insufficient detail: %s", data["error"])
                return None

            # Validate minimum entry rules.
            if len(data.get("entry_rules", [])) < 2:
                logger.info("LLM returned fewer than 2 entry rules — rejecting")
                return None

            # Populate fields not set by the LLM.
            data.setdefault("id", StrategySpec.new_id())
            data.setdefault("source", "harvested")
            data["source_url"] = source_url
            data.setdefault("generation", 0)
            data.setdefault("parent_ids", [])
            data.setdefault("created_at", "")

            # Ensure tags include provenance info.
            tags = data.get("tags", [])
            if "parsed" not in tags:
                tags.append("parsed")
            if "llm" not in tags:
                tags.append("llm")
            data["tags"] = tags

            spec = StrategySpec.from_dict(data)

            logger.info(
                "LLM parse succeeded: %s (%d entry rules)",
                spec.name,
                len(spec.entry_rules),
            )
            return spec

        except Exception:
            logger.exception("LLM parse failed — will fall back to rule-based")
            return None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_dynamic_rule(
        regex: re.Pattern, match: re.Match
    ) -> Optional[EntryRule]:
        """Build an :class:`EntryRule` from a regex match with a captured number."""
        try:
            value = float(match.group(1))
        except (IndexError, ValueError, TypeError):
            return None

        pattern_str = regex.pattern.lower()

        if "rsi" in pattern_str:
            # Determine direction from the pattern.
            if any(kw in pattern_str for kw in ("below", "<", "under")):
                return EntryRule(indicator="rsi", condition="lt", value=value, weight=1.0)
            else:
                return EntryRule(indicator="rsi", condition="gt", value=value, weight=1.0)

        if "adx" in pattern_str:
            return EntryRule(indicator="adx", condition="gt", value=value, weight=0.8)

        return None
