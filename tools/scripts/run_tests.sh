#!/bin/bash
# Run all tests with verbose output
cd "$(dirname "$0")/../.."
python3 -m pytest tests/ -v --tb=short "$@"
