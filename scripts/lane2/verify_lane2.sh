#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT_DIR"

echo "[1/5] Checking workspace boundary (must not modify uor-r4-native/ or experiments/)..."
if git status --porcelain | grep -E '^\s*[MADRCU?]+\s+(uor-r4-native|experiments)/' >/dev/null; then
  echo "ERROR: Lane 2 boundary violation: uncommitted edits detected under uor-r4-native/ or experiments/." >&2
  git status --short uor-r4-native experiments >&2
  exit 1
fi

echo "[2/5] Running TypeScript lint (tsc --noEmit)..."
npm run lint

echo "[3/5] Running full Studio & engine test suite..."
npx tsx --test src/engine/*.test.ts

echo "[4/5] Running Python Lane 2 distillation + RLVR self-test..."
python3 scripts/lane2/distill_and_rlvr.py --self-test

echo "[5/5] Building production Studio bundle (vite build)..."
npm run build

echo "LANE2_VERIFY_ALL_PASS"
