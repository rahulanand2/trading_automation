"""
brain/information_edge/intelligence.py — The Information Edge Agent.

Uses the Claude API to generate probability estimates, analyse breaking news,
detect regime shifts, and identify behavioral biases in markets.

Central intelligence module used by:
  - BetfairEdgeEngine: probability estimates for political/economics markets
  - Orchestrator: regime classification
  - ProbabilityEngine: additional signal for all edge types

V2 module — part of the Information Edge layer.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from config.settings import settings
from brain.information_edge.prompts import (
    INFORMATION_EDGE_SYSTEM_PROMPT,
    BEHAVIORAL_BIAS_PROMPT,
    NEWS_ANALYSIS_PROMPT,
)

log = logging.getLogger("information_edge")

# ── Skills Integration ────────────────────────────────────────────────
_skill_loader = None

def _get_skill_loader():
    """Lazy-init skill loader for prompt augmentation."""
    global _skill_loader
    if _skill_loader is None:
        try:
            from brain.skills_integration.skill_loader import SkillLoader
            _skill_loader = SkillLoader()
            _skill_loader.load_all_skills()
            log.info(f"InformationEdge loaded {_skill_loader.skill_count} trading skills")
        except Exception as e:
            log.debug(f"Skills integration not available: {e}")
            _skill_loader = False
    return _skill_loader if _skill_loader else None


def _augment_prompt(base_prompt: str, context: str) -> str:
    """Augment a system prompt with relevant skill knowledge."""
    loader = _get_skill_loader()
    if not loader:
        return base_prompt
    try:
        relevant = loader.get_relevant_skills(context, max_results=2, min_score=0.1)
        if relevant:
            return loader.build_augmented_prompt(base_prompt, relevant)
    except Exception as e:
        log.debug(f"Skill augmentation skipped: {e}")
    return base_prompt


def _safe_parse_json(text: str) -> dict:
    """Parse JSON from Claude response, handling markdown fences."""
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        text = "\n".join(lines)
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        log.warning(f"Failed to parse Claude response as JSON: {e}")
        return {"error": str(e), "raw_response": text[:500]}


class InformationEdge:
    """Intelligence analyst that processes news, data, and signals
    to generate probability estimates and detect regime shifts.

    Requires ANTHROPIC_API_KEY environment variable to be set.

    Usage:
        edge = InformationEdge()
        result = await edge.estimate_event_probability(
            event={"description": "BoE cuts rates by 25bps in June"},
            context={"market_prices": {"betfair": 0.35}, "news": [...]}
        )
    """

    def __init__(self, model: str | None = None):
        self._model = model if model is not None else settings.llm_model_default
        self._client = None  # Lazy init to avoid import error if not needed

    def _get_client(self):
        """Lazy-init Anthropic client."""
        if self._client is None:
            try:
                import anthropic
                self._client = anthropic.Anthropic()
            except ImportError:
                raise ImportError(
                    "anthropic package required. Install: pip install anthropic"
                )
            except Exception as e:
                raise RuntimeError(f"Failed to init Anthropic client: {e}")
        return self._client

    async def estimate_event_probability(
        self,
        event: dict,
        context: dict,
    ) -> dict:
        """Ask Claude to estimate the true probability of an event.

        Args:
            event: Dict with keys: description, resolution_criteria, deadline.
            context: Dict with keys: market_prices (platform→price),
                     news (list of headline strings).

        Returns:
            Dict: {estimated_probability, confidence_in_estimate,
                   evidence_for, evidence_against, key_uncertainties,
                   edge_vs_market, recommended_direction, reasoning_summary}.
            On error: dict with "error" key.
        """
        client = self._get_client()

        market_prices = context.get("market_prices", {})
        news = context.get("news", [])

        user_msg = (
            f"Estimate the true probability of this event:\n"
            f"Event: {event.get('description', 'Unknown')}\n"
            f"Resolution criteria: {event.get('resolution_criteria', 'N/A')}\n"
            f"Deadline: {event.get('deadline', 'N/A')}\n\n"
            f"Current market prices:\n{json.dumps(market_prices, indent=2)}\n\n"
            f"Recent relevant news:\n{json.dumps(news[:20], indent=2)}\n\n"
            f"Respond ONLY with JSON matching the output format in your system prompt."
        )

        try:
            event_context = event.get("description", "")
            system_prompt = _augment_prompt(INFORMATION_EDGE_SYSTEM_PROMPT, event_context)

            response = client.messages.create(
                model=self._model,
                max_tokens=2000,
                system=system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            return _safe_parse_json(response.content[0].text)
        except Exception as e:
            log.error(f"Claude API call failed: {e}")
            return {"error": str(e)}

    async def analyze_breaking_news(
        self,
        news_items: list[dict],
        positions: Optional[dict] = None,
    ) -> dict:
        """Analyze breaking news for cross-domain trading implications.

        Args:
            news_items: List of dicts with {headline, source, published_at}.
            positions: Current open positions {platform: [{market_id, direction, size}]}.

        Returns:
            Dict with news_summary, first/second order effects,
            positions_at_risk, urgency, recommended_actions.
        """
        client = self._get_client()

        headlines = [
            f"- [{n.get('source', '?')}] {n.get('headline', '')}"
            for n in news_items[:15]
        ]
        positions_str = json.dumps(positions or {}, indent=2)

        user_msg = (
            f"Breaking news items:\n" + "\n".join(headlines) + "\n\n"
            f"Current positions:\n{positions_str}\n\n"
            f"Analyze trading implications. Respond ONLY with JSON."
        )

        try:
            news_context = " ".join(n.get("headline", "") for n in news_items[:5])
            system_prompt = _augment_prompt(NEWS_ANALYSIS_PROMPT, news_context)

            response = client.messages.create(
                model=self._model,
                max_tokens=2000,
                system=system_prompt,
                messages=[{"role": "user", "content": user_msg}],
            )
            return _safe_parse_json(response.content[0].text)
        except Exception as e:
            log.error(f"News analysis failed: {e}")
            return {"error": str(e)}

    async def detect_behavioral_bias(self, market_data: dict) -> dict:
        """Detect crowd behavioral biases in market data.

        Args:
            market_data: Dict with keys like: symbol, current_price,
                price_history_24h, volume_profile, recent_news_count,
                social_sentiment, options_skew.

        Returns:
            Dict: {primary_bias, confidence, evidence, implied_edge_pct,
                   counter_argument, actionable}.
        """
        client = self._get_client()

        user_msg = (
            f"Market data for bias analysis:\n"
            f"{json.dumps(market_data, indent=2)}\n\n"
            f"Identify any behavioral biases. Respond ONLY with JSON."
        )

        try:
            response = client.messages.create(
                model=self._model,
                max_tokens=1500,
                system=BEHAVIORAL_BIAS_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            return _safe_parse_json(response.content[0].text)
        except Exception as e:
            log.error(f"Bias detection failed: {e}")
            return {"error": str(e)}

    async def health_check(self) -> bool:
        """Check if Claude API is accessible."""
        try:
            client = self._get_client()
            response = client.messages.create(
                model=self._model,
                max_tokens=10,
                messages=[{"role": "user", "content": "Reply with: OK"}],
            )
            return bool(response.content)
        except Exception:
            return False
