#!/usr/bin/env bash
# Checks and tests. Uses uv only (never pip).
set -euo pipefail
cd "$(dirname "$0")"
uv run --with pytest pytest tests -q
