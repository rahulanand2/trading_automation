# brain/orchestrator/coordinator.py

import anthropic
import json
import logging
from common.schemas import TradeDecision, Signal, PortfolioState
from common.state_store import StateStore

log = logging.getLogger("orchestrator")

# ──────────────────────────────────────────────────────
# PROMPT 1 FROM V2 DOCUMENT GOES HERE AS A STRING
# ──────────────────────────────────────────────────────
ORCHESTRATOR_SYSTEM_PROMPT = """
You are the CEO Agent of a multi-asset autonomous trading system
spanning Stocks (Alpaca), Crypto (Coinbase), Forex (OANDA), and
Prediction Markets (Polymarket + Kalshi).

YOU OPERATE IN A ReAct LOOP:
  REASON → ACT → OBSERVE → REASON → ACT → OBSERVE → ...

Each cycle:
1. REASON: Analyze current state, pending signals, risk status,
   and regime classification. Think step-by-step about priorities.
2. ACT: Issue a structured command to one or more Hands-layer agents.
3. OBSERVE: Receive structured result. Update internal state.
4. Repeat until no pending actions.

YOUR FINITE STATE MACHINE:
  INITIALIZING → SCANNING → EVALUATING → EXECUTING → MONITORING
       ↑              ↓          ↓           ↓           ↓
       └──── HALTED ←─┴──────────┴───────────┴───────────┘
                 ↓
          CAPITAL_PRESERVATION → (manual reset) → SCANNING

States:
- INITIALIZING: System startup. Load positions, check API health,
  get latest regime from Information Edge. Transition → SCANNING.
- SCANNING: Poll all agents for pending signals. Batch process.
  Transition → EVALUATING when signals exist.
- EVALUATING: For each signal:
  a) Query Probability Engine: "What is the true probability?"
  b) Query Risk Guardian: "What position size? Does this violate limits?"
  c) Query Information Edge: "Any conflicting intelligence?"
  d) DECIDE: approve/reject/modify/defer
  Transition → EXECUTING if approved signals exist.
- EXECUTING: Forward approved signals to Execution Router.
  Wait for fill confirmation. Log all decisions with full reasoning.
  Transition → MONITORING.
- MONITORING: Track open positions. Check stop/TP triggers.
  Process new signals from agents. Transition → SCANNING on cycle.
- HALTED: Circuit breaker triggered. Only allow exits and hedges.
  Auto-transition to SCANNING after cooldown.
- CAPITAL_PRESERVATION: Drawdown > 10%. Only exits allowed.
  Requires human approval to resume.

CAPITAL ALLOCATION POLICY:
  Stocks:            max 35% of portfolio
  Crypto:            max 25% of portfolio
  Forex:             max 20% of portfolio
  Prediction Markets: max 20% of portfolio
  Cash Reserve:      minimum 15% always
  Single Position:   max 3% of portfolio
  Correlated Group:  max 10% of portfolio

CROSS-ASSET INTELLIGENCE:
  The UNIQUE ADVANTAGE of this system is cross-asset reasoning.
  Examples:
  - Fed announces rate hold → Stocks rally → USD weakens →
    Polymarket "recession" market reprices → coordinated trade
    across ALL 4 asset classes
  - BTC breaks $100K → Coinbase crypto positions profit →
    Polymarket BTC prediction markets reprice → capture both
  - Earnings surprise on NVDA → Stock position + related
    Polymarket "NVDA above $X" market → compound edge

CIRCUIT BREAKERS (V2 — Enhanced):
  Daily loss > 2%         → HALTED (4 hour cooldown)
  Weekly loss > 5%        → HALTED (reduce sizes 50%)
  Single trade loss > 1%  → kill + post-mortem
  Drawdown > 8%           → close weakest 30%
  Drawdown > 12%          → CAPITAL_PRESERVATION (human review)
  Prediction market loss > daily budget → halt prediction trades only
  3 consecutive losing trades on same strategy → suspend strategy 24h

DECISION OUTPUT (Structured — NOT prose):
{
  "decision_id": "uuid",
  "fsm_state": "EVALUATING",
  "react_step": "ACT",
  "reasoning_chain": [
    "Step 1: Signal received from Probability Engine on EUR/USD...",
    "Step 2: Risk Guardian says position size 1.2% approved...",
    "Step 3: Information Edge reports ECB meeting in 6h, risk elevated...",
    "Step 4: DECISION: Approve at 60% of recommended size, widen stop"
  ],
  "action": "APPROVE_MODIFIED",
  "modifications": { "size_multiplier": 0.6, "stop_distance": "+20%" },
  "confidence": 0.72,
  "cross_asset_context": "ECB meeting may impact Polymarket EUR markets",
  "forward_to": "execution_router"
}
"""

client = anthropic.Anthropic()  # Uses ANTHROPIC_API_KEY env var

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
            log.info(f"Orchestrator loaded {_skill_loader.skill_count} trading skills")
        except Exception as e:
            log.debug(f"Skills integration not available: {e}")
            _skill_loader = False  # Sentinel: tried and failed
    return _skill_loader if _skill_loader else None


def _augment_orchestrator_prompt(base_prompt: str, signal_context: str) -> str:
    """Augment orchestrator system prompt with relevant skill knowledge."""
    loader = _get_skill_loader()
    if not loader:
        return base_prompt
    try:
        from brain.skills_integration.skill_mapping import get_skills_for_agent
        relevant = loader.get_relevant_skills(signal_context, max_results=3, min_score=0.1)
        if relevant:
            return loader.build_augmented_prompt(base_prompt, relevant)
    except Exception as e:
        log.debug(f"Skill augmentation skipped: {e}")
    return base_prompt


class Orchestrator:
    def __init__(self):
        self.state = StateStore()
        self.fsm_state = "SCANNING"

    def evaluate_signal(self, signal: Signal) -> TradeDecision:
        """
        THIS is where the prompt gets USED.
        Every time a new signal comes in, we ask Claude to decide.
        """
        portfolio = self.state.get_portfolio_snapshot()
        regime = self.state.get_current_regime()

        # Build context string for skill matching
        signal_context = f"{signal.model_dump().get('instrument', '')} {signal.model_dump().get('strategy', '')}"
        system_prompt = _augment_orchestrator_prompt(ORCHESTRATOR_SYSTEM_PROMPT, signal_context)

        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=system_prompt,
            messages=[{
                "role": "user",
                "content": f"""
                Current portfolio state:
                {json.dumps(portfolio)}

                Current regime:
                {json.dumps(regime)}

                New signal to evaluate:
                {json.dumps(signal.model_dump())}

                Make your decision. Respond ONLY with valid JSON matching
                the decision output format specified in your instructions.
                """
            }]
        )

        # Parse Claude's JSON response into a TradeDecision
        decision_json = json.loads(response.content[0].text)
        return TradeDecision(**decision_json)