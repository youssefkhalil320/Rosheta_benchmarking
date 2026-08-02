#!/usr/bin/env bash
set -euo pipefail

if (($# == 0)); then
  echo "Usage: $0 MODEL_ID [extra predictor arguments]" >&2
  exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="$1"
shift
MODEL_STEM="$(python - "$MODEL" <<'PY'
import re
import sys
print(re.sub(r"[^A-Za-z0-9._-]+", "__", sys.argv[1]).strip("._-") or "model")
PY
)"

export HF_HOME="${HF_HOME:-$ROOT/HF_CACHE}"
python "$ROOT/scripts/predict_medications_huggingface.py" \
  --model "$MODEL" \
  --images-dir "$ROOT/data/images" \
  --annotations "$ROOT/data/gold.json" \
  --output-dir "$ROOT/predictions/$MODEL_STEM" \
  --cache-dir "$HF_HOME" \
  --shuffle-seed 42 \
  --temperature 0 \
  "$@"

