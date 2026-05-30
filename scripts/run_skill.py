#!/usr/bin/env python3
"""
scripts/run_skill.py — Standalone skill runner for any trading skill.

Usage:
    python3 scripts/run_skill.py --list
    python3 scripts/run_skill.py --skill economic-calendar-fetcher
    python3 scripts/run_skill.py --skill canslim-screener --script screen_canslim.py
    python3 scripts/run_skill.py --skill macro-regime-detector --info
    python3 scripts/run_skill.py --search "earnings momentum"

Requires:
    - Skills cloned to external_skills/claude-trading-skills/
    - FMP_API_KEY env var for skills that use FMP API
    - ANTHROPIC_API_KEY env var for skills that need Claude
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from brain.skills_integration.skill_loader import SkillLoader
from brain.skills_integration.skill_mapping import get_agents_for_skill


def cmd_list(loader: SkillLoader, with_scripts: bool = False) -> None:
    """List all available skills."""
    skills = loader.list_skills()
    print(f"\n{'='*70}")
    print(f"  Available Trading Skills ({len(skills)} total)")
    print(f"{'='*70}\n")

    for s in skills:
        agents = get_agents_for_skill(s["name"])
        agent_str = ", ".join(agents) if agents else "unmapped"
        script_marker = " [scripts]" if s["has_scripts"] else ""
        ref_marker = " [refs]" if s["has_references"] else ""
        print(f"  {s['name']:<45} agents: {agent_str}{script_marker}{ref_marker}")

    if with_scripts:
        print(f"\n{'─'*70}")
        print("  Skills with executable scripts:")
        for name in loader.list_skills_with_scripts():
            skill = loader.get_skill(name)
            scripts_dir = skill.path / "scripts"
            scripts = [f.name for f in scripts_dir.iterdir()
                       if f.suffix == ".py" and f.name != "__init__.py"
                       and not f.is_dir()]
            print(f"    {name}: {', '.join(scripts)}")


def cmd_info(loader: SkillLoader, skill_name: str) -> None:
    """Show detailed info about a specific skill."""
    skill = loader.get_skill(skill_name)
    if not skill:
        print(f"Skill not found: {skill_name}")
        print(f"Available: {', '.join(loader.skills.keys())}")
        return

    agents = get_agents_for_skill(skill_name)
    print(f"\n{'='*70}")
    print(f"  Skill: {skill.name}")
    print(f"{'='*70}")
    print(f"  Description: {skill.description[:200]}")
    print(f"  Agents: {', '.join(agents) if agents else 'unmapped'}")
    print(f"  Has scripts: {skill.has_scripts}")
    print(f"  Has references: {skill.has_references}")
    print(f"  Keywords: {', '.join(sorted(skill.keywords)[:15])}")
    print(f"  Path: {skill.path}")

    if skill.has_scripts:
        scripts_dir = skill.path / "scripts"
        scripts = [f.name for f in scripts_dir.iterdir()
                   if f.suffix == ".py" and f.name != "__init__.py"
                   and not f.is_dir()]
        print(f"  Scripts: {', '.join(scripts)}")

    if skill.has_references:
        ref_dir = skill.path / "references"
        refs = [f.name for f in ref_dir.iterdir() if f.is_file()]
        print(f"  References: {', '.join(refs)}")


def cmd_search(loader: SkillLoader, query: str) -> None:
    """Search for skills matching a query."""
    results = loader.get_relevant_skills(query, max_results=10, min_score=0.05)

    if not results:
        print(f"No skills found matching: '{query}'")
        return

    print(f"\n  Skills matching '{query}':\n")
    for skill, score in results:
        agents = get_agents_for_skill(skill.name)
        agent_str = ", ".join(agents) if agents else "unmapped"
        print(f"  {score:.2f}  {skill.name:<40} [{agent_str}]")
        print(f"        {skill.description[:80]}...")


def cmd_run_script(loader: SkillLoader, skill_name: str, script_name: str,
                   extra_args: list[str]) -> None:
    """Run a specific script from a skill."""
    script_path = loader.get_script_path(skill_name, script_name)
    if not script_path:
        print(f"Script not found: {skill_name}/scripts/{script_name}")
        skill = loader.get_skill(skill_name)
        if skill and skill.has_scripts:
            scripts_dir = skill.path / "scripts"
            available = [f.name for f in scripts_dir.iterdir()
                        if f.suffix == ".py" and not f.is_dir()]
            print(f"Available: {', '.join(available)}")
        return

    print(f"Running: {script_path}")
    print(f"{'─'*70}")

    result = subprocess.run(
        [sys.executable, str(script_path)] + extra_args,
        cwd=str(script_path.parent),
    )
    sys.exit(result.returncode)


def cmd_context(loader: SkillLoader, skill_name: str, with_refs: bool) -> None:
    """Print the full context for a skill (as it would be injected into a prompt)."""
    context = loader.get_skill_context(skill_name, include_references=with_refs)
    if not context:
        print(f"Skill not found: {skill_name}")
        return
    print(context)


def main():
    parser = argparse.ArgumentParser(
        description="Run trading skills from external_skills/claude-trading-skills/",
    )
    parser.add_argument("--list", action="store_true", help="List all skills")
    parser.add_argument("--list-scripts", action="store_true",
                       help="List skills with their scripts")
    parser.add_argument("--skill", type=str, help="Skill name to use")
    parser.add_argument("--script", type=str, help="Script to run from the skill")
    parser.add_argument("--info", action="store_true",
                       help="Show detailed skill info")
    parser.add_argument("--search", type=str, help="Search for skills by keywords")
    parser.add_argument("--context", action="store_true",
                       help="Print skill context (prompt augmentation)")
    parser.add_argument("--refs", action="store_true",
                       help="Include references in context output")
    parser.add_argument("extra_args", nargs="*", help="Extra args for script")

    args = parser.parse_args()

    loader = SkillLoader()
    loader.load_all_skills()

    if args.list or args.list_scripts:
        cmd_list(loader, with_scripts=args.list_scripts)
    elif args.search:
        cmd_search(loader, args.search)
    elif args.skill and args.info:
        cmd_info(loader, args.skill)
    elif args.skill and args.script:
        cmd_run_script(loader, args.skill, args.script, args.extra_args)
    elif args.skill and args.context:
        cmd_context(loader, args.skill, args.refs)
    elif args.skill:
        cmd_info(loader, args.skill)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
