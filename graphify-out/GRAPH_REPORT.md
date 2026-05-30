# Graph Report - brain  (2026-05-30)

## Corpus Check
- 22 files · ~17,060 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 327 nodes · 430 edges · 30 communities (17 shown, 13 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 25 edges (avg confidence: 0.7)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Probability & Edge Engine|Probability & Edge Engine]]
- [[_COMMUNITY_Skills Integration|Skills Integration]]
- [[_COMMUNITY_Information Edge|Information Edge]]
- [[_COMMUNITY_Probability & Edge Engine BetfairEdgeEngine|Probability & Edge Engine: BetfairEdgeEngine]]
- [[_COMMUNITY_Agent Orchestration|Agent Orchestration]]
- [[_COMMUNITY_Information Edge RegimeDetector|Information Edge: RegimeDetector]]
- [[_COMMUNITY_Probability & Edge Engine WeatherEdge|Probability & Edge Engine: WeatherEdge]]
- [[_COMMUNITY_Information Edge InformationEdge|Information Edge: InformationEdge]]
- [[_COMMUNITY_Probability & Edge Engine odds_converter.py|Probability & Edge Engine: odds_converter.py]]
- [[_COMMUNITY_Agent Orchestration HandsLayer|Agent Orchestration: HandsLayer]]
- [[_COMMUNITY_Probability & Edge Engine arbitrage_backtester.py|Probability & Edge Engine: arbitrage_backtester.py]]
- [[_COMMUNITY_Agent Orchestration _augment_orchestrator_prompt()|Agent Orchestration: _augment_orchestrator_prompt()]]
- [[_COMMUNITY_Agent Orchestration InformationEdge|Agent Orchestration: InformationEdge]]
- [[_COMMUNITY_Skills Integration skill_mapping.py|Skills Integration: skill_mapping.py]]
- [[_COMMUNITY_Agent Orchestration LearningEngine|Agent Orchestration: LearningEngine]]
- [[_COMMUNITY_Information Edge __init__.py|Information Edge: __init__.py]]
- [[_COMMUNITY_Probability & Edge Engine __init__.py|Probability & Edge Engine: __init__.py]]
- [[_COMMUNITY_Information Edge prompts.py|Information Edge: prompts.py]]
- [[_COMMUNITY_Skills Integration __init__.py|Skills Integration: __init__.py]]
- [[_COMMUNITY_Probability & Edge Engine Convert Betfair decimal odds to implied probability.          Betfair decimal od|Probability & Edge Engine: Convert Betfair decimal odds to implied probability.          Betfair decimal od]]
- [[_COMMUNITY_Probability & Edge Engine Convert implied probability to Betfair decimal odds.          Args|Probability & Edge Engine: Convert implied probability to Betfair decimal odds.          Args:]]
- [[_COMMUNITY_Probability & Edge Engine Convert Polymarket YES price to implied probability.          On Polymarket, the|Probability & Edge Engine: Convert Polymarket YES price to implied probability.          On Polymarket, the]]
- [[_COMMUNITY_Probability & Edge Engine Convert Opinion.Trade price to implied probability.          Similar to Polymark|Probability & Edge Engine: Convert Opinion.Trade price to implied probability.          Similar to Polymark]]
- [[_COMMUNITY_Probability & Edge Engine Calculate the overround (sum of implied probabilities).          For fair odds,|Probability & Edge Engine: Calculate the overround (sum of implied probabilities).          For fair odds,]]
- [[_COMMUNITY_Probability & Edge Engine Calculate spread between back and lay in probability terms.          On Betfair,|Probability & Edge Engine: Calculate spread between back and lay in probability terms.          On Betfair,]]
- [[_COMMUNITY_Probability & Edge Engine Remove overround to get fair probabilities.          Divides each probability by|Probability & Edge Engine: Remove overround to get fair probabilities.          Divides each probability by]]
- [[_COMMUNITY_Probability & Edge Engine Calculate expected profit per dollar from buying low  selling high.          Fo|Probability & Edge Engine: Calculate expected profit per dollar from buying low / selling high.          Fo]]

## God Nodes (most connected - your core abstractions)
1. `NewsPipeline` - 17 edges
2. `SkillLoader` - 17 edges
3. `BetfairEdgeEngine` - 16 edges
4. `WeatherEdge` - 11 edges
5. `RegimeDetector` - 10 edges
6. `InformationEdge` - 9 edges
7. `run_backtest()` - 9 edges
8. `_market_to_dict()` - 9 edges
9. `_get_platform_fee()` - 8 edges
10. `_make_opportunity()` - 8 edges

## Surprising Connections (you probably didn't know these)
- `Orchestrator.evaluate_signal` --references--> `Signal`  [EXTRACTED]
  brain/orchestrator/coordinator.py → common/schemas.py
- `Orchestrator.evaluate_signal` --references--> `TradeDecision`  [EXTRACTED]
  brain/orchestrator/coordinator.py → common/schemas.py
- `ProbabilityEngine` --semantically_similar_to--> `InformationEdge`  [INFERRED] [semantically similar]
  brain/orchestrator/engine.py → brain/orchestrator/intelligence.py
- `_get_skill_loader()` --calls--> `SkillLoader`  [INFERRED]
  brain/information_edge/intelligence.py → brain/skills_integration/skill_loader.py
- `InformationEdge` --uses--> `SkillLoader`  [INFERRED]
  brain/information_edge/intelligence.py → brain/skills_integration/skill_loader.py

## Hyperedges (group relationships)
- **Skill-Augmented Prompt Pattern (shared across LLM agents)** — coordinator__augment_orchestrator_prompt, coordinator__get_skill_loader, engine__augment_probability_prompt, engine__get_skill_loader, skill_loader_skillloader [INFERRED 0.85]
- **V2 Brain LLM Agent Layer (Anthropic-backed decision agents)** — coordinator_orchestrator, engine_probabilityengine, intelligence_informationedge, analyzer_learningengine [INFERRED 0.80]
- **Orchestrator ReAct Decision Flow** — coordinator_evaluate_signal, engine_estimate_probability, intelligence_detect_regime, hands_layer_handslayer [INFERRED 0.70]
- **Skill Prompt Augmentation Flow** — intelligence_informationedge, skill_loader_skillloader, skill_loader_skillinfo, skill_mapping_skill_to_agent_map [INFERRED 0.70]

## Communities (30 total, 13 thin omitted)

### Community 0 - "Probability & Edge Engine"
Cohesion: 0.09
Nodes (34): Run the arbitrage detector over historical/synthetic snapshots.      For each sn, run_backtest(), detect_correlation_violations(), detect_cross_platform_arbitrage(), detect_exhaustive_violations(), detect_signal_feed_divergence(), detect_subset_violations(), detect_temporal_violations() (+26 more)

### Community 1 - "Skills Integration"
Cohesion: 0.07
Nodes (24): _augment_probability_prompt(), _get_skill_loader(), ProbabilityEngine, Lazy-init skill loader for prompt augmentation., Augment probability engine prompt with relevant skill knowledge., Called when we find a Polymarket market and want to know:         "What is the T, _extract_keywords(), _parse_frontmatter() (+16 more)

### Community 2 - "Information Edge"
Cohesion: 0.08
Nodes (22): _extract_rss_items(), _extract_search_keywords(), _extract_tag(), NewsPipeline, brain/information_edge/news_pipeline.py — News ingestion pipeline.  Aggregates n, Generate deduplication hash., Score headline for market impact (0.0-1.0)., Score source reliability. (+14 more)

### Community 3 - "Probability & Edge Engine: BetfairEdgeEngine"
Cohesion: 0.09
Nodes (19): BetfairEdgeEngine, _make_betfair_opportunity(), brain/probability_engine/betfair_edge.py — Betfair-specific edge strategies.  St, Check if Betfair adapter is available., Scan Betfair political markets for information edge.          Process:         1, Evaluate a single political market for information edge., Scan Betfair economics markets for data-driven edge.          Also cross-referen, Evaluate economics market using Claude + news data. (+11 more)

### Community 4 - "Agent Orchestration"
Cohesion: 0.11
Nodes (27): LEARNING_ENGINE_SYSTEM_PROMPT, LearningEngine, LearningEngine.run_daily_review, _augment_orchestrator_prompt, _get_skill_loader (coordinator), Orchestrator.evaluate_signal, Orchestrator, ORCHESTRATOR_SYSTEM_PROMPT (+19 more)

### Community 5 - "Information Edge: RegimeDetector"
Cohesion: 0.10
Nodes (13): MarketInputs, brain/information_edge/regime_detector.py — Market regime detection.  Combines d, Market regime classifier using deterministic signals + Claude API.      Usage:, Score regime from deterministic market data.          Returns:             (scor, Convert deterministic score to regime label and confidence.          Returns:, Ask Claude to classify regime given market inputs., Classify current regime using deterministic + Claude analysis.          The dete, Check if enough time has passed for a broadcast. (+5 more)

### Community 6 - "Probability & Edge Engine: WeatherEdge"
Cohesion: 0.11
Nodes (14): _parse_temperature_threshold(), brain/probability_engine/weather_edge.py — NOAA weather edge for Polymarket.  Co, Scan a single city for weather edges.          Args:             city: City name, Find weather-related markets on Polymarket., Compare NOAA forecast to Polymarket prices for one city., Find markets that mention this city., Evaluate a single weather market against NOAA forecast.          Parses the mark, Estimate probability of temperature being above/below threshold.          Uses h (+6 more)

### Community 7 - "Information Edge: InformationEdge"
Cohesion: 0.14
Nodes (14): _augment_prompt(), _get_skill_loader(), InformationEdge, brain/information_edge/intelligence.py — The Information Edge Agent.  Uses the C, Ask Claude to estimate the true probability of an event.          Args:, Analyze breaking news for cross-domain trading implications.          Args:, Detect crowd behavioral biases in market data.          Args:             market, Check if Claude API is accessible. (+6 more)

### Community 8 - "Probability & Edge Engine: odds_converter.py"
Cohesion: 0.17
Nodes (3): OddsConverter, brain/probability_engine/odds_converter.py — Odds format conversion utilities., Utility for converting between different odds formats.      All internal calcula

### Community 9 - "Agent Orchestration: HandsLayer"
Cohesion: 0.18
Nodes (6): HandsLayer, brain/orchestrator/hands_layer.py — Hands-layer agent integration for AlphaMachi, Propagate portfolio value update to all agents., Unified interface to all Hands-layer V2 agents.      Wires together:     - Risk, Start all background agents and monitoring., Stop all background agents gracefully.

### Community 10 - "Probability & Edge Engine: arbitrage_backtester.py"
Cohesion: 0.20
Nodes (9): BacktestResult, generate_synthetic_snapshots(), MarketSnapshot, brain/probability_engine/arbitrage_backtester.py — Backtest the arbitrage detect, # TODO: Compare detected opportunity against actual resolution, Results from an arbitrage backtest run., Return a human-readable summary., A point-in-time snapshot of market prices across platforms. (+1 more)

### Community 11 - "Agent Orchestration: _augment_orchestrator_prompt()"
Cohesion: 0.28
Nodes (6): _augment_orchestrator_prompt(), _get_skill_loader(), Orchestrator, Lazy-init skill loader for prompt augmentation., Augment orchestrator system prompt with relevant skill knowledge., THIS is where the prompt gets USED.         Every time a new signal comes in, we

### Community 12 - "Agent Orchestration: InformationEdge"
Cohesion: 0.33
Nodes (3): InformationEdge, Called when news pipeline detects something significant.         Claude analyzes, Called hourly to classify current market regime.

### Community 13 - "Skills Integration: skill_mapping.py"
Cohesion: 0.33
Nodes (5): get_agents_for_skill(), get_skills_for_agent(), brain/skills_integration/skill_mapping.py — Map skills to Alpha Machine agents., Get all skill names mapped to a specific agent.      Args:         agent_name: O, Get all agent categories a skill can augment.      Args:         skill_name: Ski

## Knowledge Gaps
- **8 isolated node(s):** `ORCHESTRATOR_SYSTEM_PROMPT`, `PROBABILITY_ENGINE_SYSTEM_PROMPT`, `LearningEngine`, `LEARNING_ENGINE_SYSTEM_PROMPT`, `HandsLayer.update_portfolio_value` (+3 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **13 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `OddsConverter` connect `Probability & Edge Engine: odds_converter.py` to `Probability & Edge Engine`, `Probability & Edge Engine: BetfairEdgeEngine`, `Probability & Edge Engine: WeatherEdge`?**
  _High betweenness centrality (0.095) - this node is a cross-community bridge._
- **Why does `LogicalArbitrageScanner` connect `Probability & Edge Engine` to `Probability & Edge Engine: odds_converter.py`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **Why does `BetfairEdgeEngine` connect `Probability & Edge Engine: BetfairEdgeEngine` to `Probability & Edge Engine: odds_converter.py`?**
  _High betweenness centrality (0.061) - this node is a cross-community bridge._
- **Are the 6 inferred relationships involving `SkillLoader` (e.g. with `InformationEdge` and `Orchestrator`) actually correct?**
  _`SkillLoader` has 6 INFERRED edges - model-reasoned connections that need verification._
- **What connects `brain/information_edge/ — Alternative data ingestion and alpha signal extraction`, `brain/information_edge/intelligence.py — The Information Edge Agent.  Uses the C`, `Lazy-init skill loader for prompt augmentation.` to the rest of the system?**
  _144 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Probability & Edge Engine` be split into smaller, more focused modules?**
  _Cohesion score 0.09146341463414634 - nodes in this community are weakly interconnected._
- **Should `Skills Integration` be split into smaller, more focused modules?**
  _Cohesion score 0.06882591093117409 - nodes in this community are weakly interconnected._