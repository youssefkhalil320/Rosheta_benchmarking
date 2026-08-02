#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PREDICTIONS_DIR="${1:-$ROOT/predictions}"
OUTPUT_DIR="${2:-$ROOT/results/offline_evaluation}"

mapfile -t FILES < <(
  find "$PREDICTIONS_DIR" -type f -name '*.json' \
    \( -path "$PREDICTIONS_DIR/*.json" -o -path '*/normalized/*.json' \) \
    -print | sort
)
if ((${#FILES[@]} == 0)); then
  echo "No prediction JSON files found in: $PREDICTIONS_DIR" >&2
  echo "See predictions/README.md for the expected format." >&2
  exit 2
fi

PRED_CSV="$(IFS=,; echo "${FILES[*]}")"
python "$ROOT/evaluation/evaluate.py" \
  --gold "$ROOT/data/gold.json" \
  --pred "$PRED_CSV" \
  --out "$OUTPUT_DIR" \
  --bootstrap 1000
