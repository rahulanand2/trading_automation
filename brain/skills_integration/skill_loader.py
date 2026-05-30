"""
brain/skills_integration/skill_loader.py — Scan, parse, and serve external trading skills.

Loads skills from external_skills/claude-trading-skills/skills/. Each skill has:
  - SKILL.md: YAML frontmatter (name, description) + markdown body (workflow)
  - references/: Optional knowledge base markdown files
  - scripts/: Optional executable Python scripts
  - assets/: Optional templates and configs

Skills are knowledge packs that augment agent system prompts when the task
domain matches. Progressive loading:
  1. Frontmatter only (detection/matching)
  2. SKILL.md body (invocation)
  3. References (conditional, on-demand)
  4. Scripts (explicit call only)
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Optional

log = logging.getLogger("skill_loader")

SKILLS_ROOT = Path(__file__).resolve().parents[2] / "external_skills" / "claude-trading-skills" / "skills"

# Stop words excluded from keyword matching
_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "about", "between",
    "through", "after", "before", "during", "without", "under", "over",
    "and", "but", "or", "nor", "not", "so", "yet", "both", "either",
    "this", "that", "these", "those", "it", "its", "use", "when", "user",
    "skill", "should", "used", "asks",
})


def _parse_frontmatter(text: str) -> dict:
    """Extract YAML frontmatter from a SKILL.md file.

    Returns dict with 'name', 'description', and 'body' keys.
    """
    result = {"name": "", "description": "", "body": ""}
    lines = text.split("\n")

    # Find frontmatter boundaries (--- ... ---)
    fm_start = -1
    fm_end = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "---":
            if fm_start < 0:
                fm_start = i
            else:
                fm_end = i
                break

    if fm_start < 0 or fm_end < 0:
        result["body"] = text
        return result

    # Parse simple YAML fields from frontmatter
    for line in lines[fm_start + 1 : fm_end]:
        line = line.strip()
        if line.startswith("name:"):
            result["name"] = line[5:].strip().strip('"').strip("'")
        elif line.startswith("description:"):
            val = line[12:].strip()
            if val.startswith(">") or val.startswith("|"):
                # Multi-line YAML — collect subsequent indented lines
                desc_lines = []
                for j in range(lines.index(line) + 1, fm_end):
                    dl = lines[j]
                    if dl and (dl[0] == " " or dl[0] == "\t"):
                        desc_lines.append(dl.strip())
                    else:
                        break
                result["description"] = " ".join(desc_lines)
            else:
                result["description"] = val.strip('"').strip("'")

    # Body is everything after frontmatter
    result["body"] = "\n".join(lines[fm_end + 1 :]).strip()
    return result


def _extract_keywords(text: str) -> set[str]:
    """Extract meaningful keywords from text."""
    words = re.findall(r"[a-z][a-z0-9]+", text.lower())
    return {w for w in words if w not in _STOP_WORDS and len(w) > 2}


class SkillInfo:
    """Parsed skill metadata and content."""

    __slots__ = (
        "name", "description", "body", "keywords",
        "path", "has_scripts", "has_references",
    )

    def __init__(
        self,
        name: str,
        description: str,
        body: str,
        path: Path,
        keywords: set[str],
        has_scripts: bool,
        has_references: bool,
    ):
        self.name = name
        self.description = description
        self.body = body
        self.path = path
        self.keywords = keywords
        self.has_scripts = has_scripts
        self.has_references = has_references

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "has_scripts": self.has_scripts,
            "has_references": self.has_references,
            "keyword_count": len(self.keywords),
        }


class SkillLoader:
    """Load and query external trading skills.

    Usage:
        loader = SkillLoader()
        loader.load_all_skills()
        relevant = loader.get_relevant_skills("earnings analysis for AAPL")
        prompt = loader.build_augmented_prompt(base_prompt, relevant)
    """

    def __init__(self, skills_root: Optional[Path] = None):
        self._root = Path(skills_root) if skills_root else SKILLS_ROOT
        self._skills: dict[str, SkillInfo] = {}
        self._loaded = False

    @property
    def skill_count(self) -> int:
        return len(self._skills)

    @property
    def skills(self) -> dict[str, SkillInfo]:
        if not self._loaded:
            self.load_all_skills()
        return self._skills

    def load_all_skills(self) -> int:
        """Scan skills directory and parse all SKILL.md files.

        Returns:
            Number of skills loaded.
        """
        self._skills.clear()

        if not self._root.exists():
            log.warning(f"Skills root not found: {self._root}")
            self._loaded = True
            return 0

        for skill_dir in sorted(self._root.iterdir()):
            if not skill_dir.is_dir():
                continue
            skill_md = skill_dir / "SKILL.md"
            if not skill_md.exists():
                continue

            try:
                text = skill_md.read_text(encoding="utf-8")
                parsed = _parse_frontmatter(text)
                name = parsed["name"] or skill_dir.name
                description = parsed["description"]

                # Build keyword set from name + description
                keywords = _extract_keywords(f"{name} {description}")

                self._skills[skill_dir.name] = SkillInfo(
                    name=name,
                    description=description,
                    body=parsed["body"],
                    path=skill_dir,
                    keywords=keywords,
                    has_scripts=(skill_dir / "scripts").is_dir(),
                    has_references=(skill_dir / "references").is_dir(),
                )
            except Exception as e:
                log.warning(f"Failed to load skill {skill_dir.name}: {e}")

        self._loaded = True
        log.info(f"Loaded {len(self._skills)} skills from {self._root}")
        return len(self._skills)

    def get_skill(self, name: str) -> Optional[SkillInfo]:
        """Get a specific skill by directory name."""
        return self.skills.get(name)

    def get_relevant_skills(
        self,
        task_description: str,
        max_results: int = 5,
        min_score: float = 0.1,
    ) -> list[tuple[SkillInfo, float]]:
        """Find skills relevant to a task description using keyword matching.

        Args:
            task_description: Natural language task description.
            max_results: Maximum number of skills to return.
            min_score: Minimum relevance score (0-1) to include.

        Returns:
            List of (SkillInfo, relevance_score) tuples, sorted by score descending.
        """
        if not self._loaded:
            self.load_all_skills()

        task_keywords = _extract_keywords(task_description)
        if not task_keywords:
            return []

        scored: list[tuple[SkillInfo, float]] = []

        for skill in self._skills.values():
            if not skill.keywords:
                continue
            overlap = task_keywords & skill.keywords
            if not overlap:
                continue
            # Jaccard-like score weighted toward task coverage
            score = len(overlap) / len(task_keywords)
            if score >= min_score:
                scored.append((skill, round(score, 3)))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:max_results]

    def get_skill_context(
        self,
        skill_name: str,
        include_references: bool = False,
        max_reference_chars: int = 5000,
    ) -> str:
        """Get the full context for a skill (body + optional references).

        Args:
            skill_name: Skill directory name.
            include_references: Whether to include reference docs.
            max_reference_chars: Max total chars from reference files.

        Returns:
            Combined skill context string.
        """
        skill = self.get_skill(skill_name)
        if not skill:
            return ""

        parts = [f"## Skill: {skill.name}\n\n{skill.body}"]

        if include_references and skill.has_references:
            ref_dir = skill.path / "references"
            chars_used = 0
            for ref_file in sorted(ref_dir.iterdir()):
                if not ref_file.suffix in (".md", ".txt", ".yaml", ".yml"):
                    continue
                if chars_used >= max_reference_chars:
                    break
                try:
                    content = ref_file.read_text(encoding="utf-8")
                    remaining = max_reference_chars - chars_used
                    if len(content) > remaining:
                        content = content[:remaining] + "\n[...truncated]"
                    parts.append(f"\n### Reference: {ref_file.name}\n{content}")
                    chars_used += len(content)
                except Exception:
                    pass

        return "\n\n".join(parts)

    def build_augmented_prompt(
        self,
        base_prompt: str,
        skills: list[tuple[SkillInfo, float]],
        include_references: bool = False,
        max_skill_chars: int = 3000,
    ) -> str:
        """Augment a base system prompt with relevant skill context.

        Args:
            base_prompt: The original agent system prompt.
            skills: List of (SkillInfo, score) from get_relevant_skills().
            include_references: Include reference docs for top skill.
            max_skill_chars: Max chars per skill context.

        Returns:
            Augmented system prompt with skill knowledge appended.
        """
        if not skills:
            return base_prompt

        skill_sections = []
        for i, (skill, score) in enumerate(skills[:3]):  # Max 3 skills
            ctx = self.get_skill_context(
                skill.name,
                include_references=(include_references and i == 0),
                max_reference_chars=max_skill_chars,
            )
            if ctx:
                # Truncate if needed
                if len(ctx) > max_skill_chars:
                    ctx = ctx[:max_skill_chars] + "\n[...truncated]"
                skill_sections.append(ctx)

        if not skill_sections:
            return base_prompt

        augmented = (
            base_prompt.rstrip()
            + "\n\n"
            + "=" * 60
            + "\nDOMAIN-SPECIFIC KNOWLEDGE (from trading skills library):\n"
            + "=" * 60
            + "\n\n"
            + "\n\n---\n\n".join(skill_sections)
        )
        return augmented

    def list_skills(self) -> list[dict]:
        """Return summary of all loaded skills."""
        return [s.to_dict() for s in self.skills.values()]

    def list_skills_with_scripts(self) -> list[str]:
        """Return names of skills that have executable scripts."""
        return [name for name, s in self.skills.items() if s.has_scripts]

    def get_script_path(self, skill_name: str, script_name: str) -> Optional[Path]:
        """Get the full path to a skill's script file.

        Args:
            skill_name: Skill directory name.
            script_name: Script filename (e.g., 'get_economic_calendar.py').

        Returns:
            Path to the script, or None if not found.
        """
        skill = self.get_skill(skill_name)
        if not skill or not skill.has_scripts:
            return None
        script = skill.path / "scripts" / script_name
        return script if script.exists() else None
