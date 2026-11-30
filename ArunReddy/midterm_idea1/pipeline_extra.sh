#!/usr/bin/env bash
# Follow-up ablation, run after pipeline.sh: the same scores with a temporal-spread constraint,
# to separate "bad score" from "frames clustered in one part of the video".
set -euo pipefail
cd "$(dirname "$0")"
source ~/MML/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
A=$(cat results/alpha.txt)
stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }
until grep -q "=== .* done$" logs/pipeline.log; do sleep 20; done
stamp "8. test: spread ablation"
python run.py eval --split test --k 16 --methods relevance+spread var_raw+spread "blend_a$A+spread"
stamp "extra done"
