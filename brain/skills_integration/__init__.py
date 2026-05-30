"""
brain/skills_integration/ — Skill loader and agent mapping for external trading skills.

Loads skills from external_skills/claude-trading-skills/, matches them by keyword
relevance, and augments agent system prompts with domain-specific knowledge.

Skills are knowledge packs, NOT agents. They augment existing Claude API calls
when the task domain matches the skill's expertise.
"""
from brain.skills_integration.skill_loader import SkillLoader
from brain.skills_integration.skill_mapping import SKILL_TO_AGENT_MAP, get_skills_for_agent

__all__ = [
    "SkillLoader",
    "SKILL_TO_AGENT_MAP",
    "get_skills_for_agent",
]
