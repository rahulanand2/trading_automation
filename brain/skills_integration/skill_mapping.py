"""
brain/skills_integration/skill_mapping.py — Map skills to Alpha Machine agents.

Each skill is tagged with the agent(s) it can augment. When an agent makes a
Claude API call, the skill loader checks this mapping to find relevant skills
and injects their knowledge into the system prompt.

Agent categories:
  - orchestrator: CEO agent, cross-asset coordination
  - probability_engine: Edge calculation, arbitrage, probability estimation
  - information_edge: News analysis, regime detection, bias detection
  - learning_engine: Cross-session learning, strategy improvement
  - betfair_edge: Betfair-specific edge strategies
  - stock_screening: Stock screening, fundamentals, technicals
"""
from __future__ import annotations

# Maps skill directory name → list of agent categories it can augment
SKILL_TO_AGENT_MAP: dict[str, list[str]] = {
    # ── Orchestrator: cross-asset strategy, portfolio, exposure ───────
    "portfolio-manager": ["orchestrator"],
    "exposure-coach": ["orchestrator"],
    "position-sizer": ["orchestrator", "probability_engine"],
    "stanley-druckenmiller-investment": ["orchestrator"],

    # ── Probability Engine: edge calculation, arbitrage, probability ──
    "backtest-expert": ["probability_engine", "learning_engine"],
    "pair-trade-screener": ["probability_engine"],
    "options-strategy-advisor": ["probability_engine"],
    "edge-candidate-agent": ["probability_engine"],
    "edge-concept-synthesizer": ["probability_engine"],
    "edge-strategy-designer": ["probability_engine"],
    "edge-strategy-reviewer": ["probability_engine"],
    "edge-signal-aggregator": ["probability_engine"],
    "edge-pipeline-orchestrator": ["probability_engine"],
    "edge-hint-extractor": ["probability_engine", "information_edge"],

    # ── Information Edge: news, regime, bias, macro ──────────────────
    "macro-regime-detector": ["information_edge"],
    "market-news-analyst": ["information_edge"],
    "market-environment-analysis": ["information_edge"],
    "scenario-analyzer": ["information_edge"],
    "theme-detector": ["information_edge", "probability_engine"],
    "market-breadth-analyzer": ["information_edge"],
    "uptrend-analyzer": ["information_edge"],
    "us-market-bubble-detector": ["information_edge"],
    "market-top-detector": ["information_edge"],
    "ftd-detector": ["information_edge"],
    "sector-analyst": ["information_edge", "stock_screening"],

    # ── Learning Engine: postmortem, improvement, memory ─────────────
    "signal-postmortem": ["learning_engine"],
    "strategy-pivot-designer": ["learning_engine"],
    "trade-hypothesis-ideator": ["learning_engine", "probability_engine"],
    "trader-memory-core": ["learning_engine"],
    "data-quality-checker": ["learning_engine"],

    # ── Betfair Edge: prediction markets, political, economics ───────
    "economic-calendar-fetcher": ["betfair_edge", "information_edge"],
    "earnings-calendar": ["betfair_edge", "stock_screening"],

    # ── Stock Screening: fundamentals, technicals, screeners ─────────
    "canslim-screener": ["stock_screening"],
    "vcp-screener": ["stock_screening"],
    "pead-screener": ["stock_screening"],
    "earnings-trade-analyzer": ["stock_screening"],
    "dividend-growth-pullback-screener": ["stock_screening"],
    "value-dividend-screener": ["stock_screening"],
    "finviz-screener": ["stock_screening"],
    "institutional-flow-tracker": ["stock_screening"],
    "technical-analyst": ["stock_screening", "probability_engine"],
    "us-stock-analysis": ["stock_screening"],
    "breadth-chart-analyst": ["stock_screening", "information_edge"],
}


def get_skills_for_agent(agent_name: str) -> list[str]:
    """Get all skill names mapped to a specific agent.

    Args:
        agent_name: One of 'orchestrator', 'probability_engine',
                    'information_edge', 'learning_engine',
                    'betfair_edge', 'stock_screening'.

    Returns:
        List of skill directory names.
    """
    return [
        skill_name
        for skill_name, agents in SKILL_TO_AGENT_MAP.items()
        if agent_name in agents
    ]


def get_agents_for_skill(skill_name: str) -> list[str]:
    """Get all agent categories a skill can augment.

    Args:
        skill_name: Skill directory name.

    Returns:
        List of agent category names.
    """
    return SKILL_TO_AGENT_MAP.get(skill_name, [])
