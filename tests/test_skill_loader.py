"""
tests/test_skill_loader.py — Tests for the skill loader and mapping system.

Tests skill discovery, YAML frontmatter parsing, keyword matching,
prompt augmentation, skill-to-agent mapping, and edge cases.
"""
from __future__ import annotations

import os
import tempfile
import pytest
from pathlib import Path

from brain.skills_integration.skill_loader import (
    SkillLoader,
    SkillInfo,
    _parse_frontmatter,
    _extract_keywords,
    SKILLS_ROOT,
)
from brain.skills_integration.skill_mapping import (
    SKILL_TO_AGENT_MAP,
    get_skills_for_agent,
    get_agents_for_skill,
)


# ── Helpers ───────────────────────────────────────────────────────────

def _make_skill_dir(root: Path, name: str, description: str,
                    body: str = "## Workflow\n1. Do stuff",
                    add_scripts: bool = False,
                    add_references: bool = False) -> Path:
    """Create a minimal skill directory for testing."""
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)

    skill_md = skill_dir / "SKILL.md"
    skill_md.write_text(
        f"---\nname: {name}\n"
        f"description: {description}\n"
        f"---\n\n{body}"
    )

    if add_scripts:
        scripts_dir = skill_dir / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        (scripts_dir / "run.py").write_text("print('hello')\n")

    if add_references:
        ref_dir = skill_dir / "references"
        ref_dir.mkdir(exist_ok=True)
        (ref_dir / "guide.md").write_text("# Reference Guide\nSome knowledge.\n")

    return skill_dir


# ═══════════════════════════════════════════════════════════════════════
# TEST: Frontmatter Parsing
# ═══════════════════════════════════════════════════════════════════════

class TestFrontmatterParsing:
    """Test YAML frontmatter extraction from SKILL.md files."""

    def test_basic_frontmatter(self):
        text = "---\nname: test-skill\ndescription: A test skill\n---\n\n## Body"
        result = _parse_frontmatter(text)
        assert result["name"] == "test-skill"
        assert result["description"] == "A test skill"
        assert "Body" in result["body"]

    def test_quoted_values(self):
        text = '---\nname: "quoted-skill"\ndescription: \'Single quoted\'\n---\n\nBody'
        result = _parse_frontmatter(text)
        assert result["name"] == "quoted-skill"
        assert result["description"] == "Single quoted"

    def test_no_frontmatter(self):
        text = "# Just a heading\n\nSome text."
        result = _parse_frontmatter(text)
        assert result["name"] == ""
        assert result["description"] == ""
        assert "Just a heading" in result["body"]

    def test_empty_string(self):
        result = _parse_frontmatter("")
        assert result["name"] == ""
        assert result["body"] == ""

    def test_body_after_frontmatter(self):
        text = "---\nname: x\ndescription: y\n---\n\nLine 1\nLine 2\nLine 3"
        result = _parse_frontmatter(text)
        assert "Line 1" in result["body"]
        assert "Line 3" in result["body"]


# ═══════════════════════════════════════════════════════════════════════
# TEST: Keyword Extraction
# ═══════════════════════════════════════════════════════════════════════

class TestKeywordExtraction:
    """Test keyword extraction from text."""

    def test_basic_extraction(self):
        kws = _extract_keywords("earnings trade analyzer for stocks")
        assert "earnings" in kws
        assert "trade" in kws
        assert "analyzer" in kws
        assert "stocks" in kws

    def test_stop_words_excluded(self):
        kws = _extract_keywords("use this skill when the user asks about trading")
        assert "the" not in kws
        assert "use" not in kws
        assert "trading" in kws

    def test_short_words_excluded(self):
        kws = _extract_keywords("VCP is a pattern")
        assert "is" not in kws  # stop word and short

    def test_case_insensitive(self):
        kws = _extract_keywords("CANSLIM Screener for Growth Stocks")
        assert "canslim" in kws
        assert "screener" in kws
        assert "growth" in kws

    def test_empty_input(self):
        kws = _extract_keywords("")
        assert len(kws) == 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Skill Loading
# ═══════════════════════════════════════════════════════════════════════

class TestSkillLoading:
    """Test skill discovery and loading."""

    def test_load_from_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "test-skill", "A test trading skill")
            _make_skill_dir(root, "another-skill", "Another skill for analysis")

            loader = SkillLoader(skills_root=root)
            count = loader.load_all_skills()
            assert count == 2
            assert loader.skill_count == 2

    def test_get_skill(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "my-skill", "Test description")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            skill = loader.get_skill("my-skill")
            assert skill is not None
            assert skill.name == "my-skill"
            assert skill.description == "Test description"

    def test_nonexistent_skill(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = SkillLoader(skills_root=Path(tmpdir))
            loader.load_all_skills()
            assert loader.get_skill("no-such-skill") is None

    def test_detects_scripts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "scripted", "Has scripts", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            skill = loader.get_skill("scripted")
            assert skill.has_scripts is True

    def test_detects_references(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "refed", "Has references", add_references=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            skill = loader.get_skill("refed")
            assert skill.has_references is True

    def test_missing_root_returns_zero(self):
        loader = SkillLoader(skills_root=Path("/nonexistent/path"))
        count = loader.load_all_skills()
        assert count == 0

    def test_list_skills(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "skill-a", "Description A")
            _make_skill_dir(root, "skill-b", "Description B", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            listing = loader.list_skills()
            assert len(listing) == 2
            names = {s["name"] for s in listing}
            assert "skill-a" in names
            assert "skill-b" in names

    def test_list_skills_with_scripts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "no-scripts", "No scripts")
            _make_skill_dir(root, "has-scripts", "Has scripts", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            scripted = loader.list_skills_with_scripts()
            assert "has-scripts" in scripted
            assert "no-scripts" not in scripted

    def test_skill_to_dict(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "dict-test", "Test to_dict", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            d = loader.get_skill("dict-test").to_dict()
            assert d["name"] == "dict-test"
            assert d["has_scripts"] is True
            assert "keyword_count" in d


# ═══════════════════════════════════════════════════════════════════════
# TEST: Relevance Matching
# ═══════════════════════════════════════════════════════════════════════

class TestRelevanceMatching:
    """Test keyword-based skill relevance matching."""

    def test_finds_relevant_skills(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "earnings-analyzer",
                          "Analyze earnings reports and post-earnings drift")
            _make_skill_dir(root, "weather-tool",
                          "Fetch weather data for commodity trading")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            results = loader.get_relevant_skills("earnings report analysis")
            assert len(results) >= 1
            assert results[0][0].name == "earnings-analyzer"

    def test_no_match_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "crypto-tool", "Cryptocurrency trading analysis")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            results = loader.get_relevant_skills("quantum physics simulation")
            assert len(results) == 0

    def test_max_results_respected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for i in range(10):
                _make_skill_dir(root, f"trading-skill-{i}",
                              f"Trading analysis tool number {i}")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            results = loader.get_relevant_skills("trading analysis", max_results=3)
            assert len(results) <= 3

    def test_scores_sorted_descending(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "exact-match",
                          "Earnings trade analyzer for momentum stocks")
            _make_skill_dir(root, "partial-match",
                          "General trading tool")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            results = loader.get_relevant_skills("earnings trade analyzer momentum")
            if len(results) >= 2:
                assert results[0][1] >= results[1][1]

    def test_min_score_filter(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "vague-skill", "General purpose helper tool")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            # High min_score should filter out weak matches
            results = loader.get_relevant_skills(
                "quantum physics simulation deep learning neural network",
                min_score=0.9,
            )
            assert len(results) == 0


# ═══════════════════════════════════════════════════════════════════════
# TEST: Skill Context
# ═══════════════════════════════════════════════════════════════════════

class TestSkillContext:
    """Test skill context retrieval and prompt augmentation."""

    def test_get_skill_context(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "ctx-skill", "Context test skill",
                          body="## Workflow\n1. Step one\n2. Step two")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            ctx = loader.get_skill_context("ctx-skill")
            assert "ctx-skill" in ctx
            assert "Step one" in ctx

    def test_context_with_references(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "ref-skill", "Ref test",
                          add_references=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            ctx = loader.get_skill_context("ref-skill", include_references=True)
            assert "Reference Guide" in ctx

    def test_context_truncation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "big-skill", "Big skill",
                          body="X" * 10000, add_references=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            ctx = loader.get_skill_context("big-skill", max_reference_chars=100)
            # Should not exceed reasonable size
            assert len(ctx) < 20000

    def test_nonexistent_skill_context(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = SkillLoader(skills_root=Path(tmpdir))
            loader.load_all_skills()
            assert loader.get_skill_context("nope") == ""


# ═══════════════════════════════════════════════════════════════════════
# TEST: Prompt Augmentation
# ═══════════════════════════════════════════════════════════════════════

class TestPromptAugmentation:
    """Test system prompt augmentation with skill knowledge."""

    def test_build_augmented_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "aug-skill", "Augmentation test",
                          body="## Specialized Knowledge\nImportant domain info.")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            skill = loader.get_skill("aug-skill")
            base = "You are a trading assistant."
            augmented = loader.build_augmented_prompt(
                base, [(skill, 0.8)]
            )

            assert augmented.startswith(base)
            assert "DOMAIN-SPECIFIC KNOWLEDGE" in augmented
            assert "Important domain info" in augmented

    def test_no_skills_returns_base(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = SkillLoader(skills_root=Path(tmpdir))
            loader.load_all_skills()

            base = "Original prompt."
            result = loader.build_augmented_prompt(base, [])
            assert result == base

    def test_max_three_skills(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            skills = []
            for i in range(5):
                _make_skill_dir(root, f"skill-{i}", f"Skill {i} description",
                              body=f"Content for skill {i}")
                loader = SkillLoader(skills_root=root)
                loader.load_all_skills()
                s = loader.get_skill(f"skill-{i}")
                if s:
                    skills.append((s, 0.5))

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            base = "Base prompt."
            augmented = loader.build_augmented_prompt(base, skills)
            # Should include at most 3 skill sections
            count = augmented.count("## Skill:")
            assert count <= 3


# ═══════════════════════════════════════════════════════════════════════
# TEST: Script Path
# ═══════════════════════════════════════════════════════════════════════

class TestScriptPath:
    """Test script path resolution."""

    def test_get_script_path(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "scripted", "Has scripts", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            path = loader.get_script_path("scripted", "run.py")
            assert path is not None
            assert path.exists()

    def test_nonexistent_script(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "scripted", "Has scripts", add_scripts=True)

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            path = loader.get_script_path("scripted", "nonexistent.py")
            assert path is None

    def test_script_path_no_scripts_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            _make_skill_dir(root, "no-scripts", "No scripts")

            loader = SkillLoader(skills_root=root)
            loader.load_all_skills()

            path = loader.get_script_path("no-scripts", "run.py")
            assert path is None


# ═══════════════════════════════════════════════════════════════════════
# TEST: Skill-to-Agent Mapping
# ═══════════════════════════════════════════════════════════════════════

class TestSkillMapping:
    """Test the skill-to-agent mapping configuration."""

    def test_mapping_not_empty(self):
        assert len(SKILL_TO_AGENT_MAP) > 0

    def test_all_agents_have_skills(self):
        agents = ["orchestrator", "probability_engine", "information_edge",
                  "learning_engine", "betfair_edge", "stock_screening"]
        for agent in agents:
            skills = get_skills_for_agent(agent)
            assert len(skills) > 0, f"No skills mapped to {agent}"

    def test_get_skills_for_agent(self):
        ie_skills = get_skills_for_agent("information_edge")
        assert "macro-regime-detector" in ie_skills
        assert "market-news-analyst" in ie_skills

    def test_get_agents_for_skill(self):
        agents = get_agents_for_skill("macro-regime-detector")
        assert "information_edge" in agents

    def test_unknown_agent_returns_empty(self):
        skills = get_skills_for_agent("nonexistent_agent")
        assert skills == []

    def test_unknown_skill_returns_empty(self):
        agents = get_agents_for_skill("nonexistent-skill")
        assert agents == []

    def test_cross_agent_skills(self):
        """Some skills should map to multiple agents."""
        agents = get_agents_for_skill("theme-detector")
        assert len(agents) >= 2
        assert "information_edge" in agents
        assert "probability_engine" in agents


# ═══════════════════════════════════════════════════════════════════════
# TEST: Real Skills (integration test if repo cloned)
# ═══════════════════════════════════════════════════════════════════════

class TestRealSkills:
    """Integration tests using the actual cloned skills repo."""

    @pytest.fixture
    def real_loader(self):
        if not SKILLS_ROOT.exists():
            pytest.skip("Skills repo not cloned")
        loader = SkillLoader()
        loader.load_all_skills()
        return loader

    def test_loads_many_skills(self, real_loader):
        assert real_loader.skill_count >= 40

    def test_search_earnings(self, real_loader):
        results = real_loader.get_relevant_skills("earnings analysis momentum")
        assert len(results) >= 1
        names = [s.name for s, _ in results]
        assert any("earnings" in n for n in names)

    def test_search_regime(self, real_loader):
        results = real_loader.get_relevant_skills("macro regime market environment")
        assert len(results) >= 1

    def test_search_backtest(self, real_loader):
        results = real_loader.get_relevant_skills("backtest strategy validation robustness")
        assert len(results) >= 1
        names = [s.name for s, _ in results]
        assert any("backtest" in n for n in names)

    def test_all_mapped_skills_exist(self, real_loader):
        """Every skill in the mapping should exist in the repo."""
        for skill_name in SKILL_TO_AGENT_MAP:
            skill = real_loader.get_skill(skill_name)
            assert skill is not None, f"Mapped skill not found: {skill_name}"
