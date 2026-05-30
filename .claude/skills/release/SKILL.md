# Release Skill

Prepare a new version of the trading bot for deployment.

## Pre-release Checklist
1. All tests pass: `python3 -m pytest tests/ -v`
2. No uncommitted changes to risk management code
3. PAPER_TRADING=True, LIVE_TRADING_ENABLED=False in defaults
4. CLAUDE.md updated with any new modules or changed architecture
5. Memory files updated with version summary
6. Architecture decision record created in `docs/decisions/`

## Version Naming
- Versions are sequential: v1, v2, ..., v9
- Each version has a memory file: `memory/vN_description.md`
- Each version has an ADR in `docs/decisions/`

## Release Process
1. Run full test suite
2. Create version memory file
3. Create ADR for significant changes
4. Update MEMORY.md index
5. Commit with descriptive message
