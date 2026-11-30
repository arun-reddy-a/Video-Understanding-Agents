#!/usr/bin/env bash
# All reader experiments, in priority order. Each step is resumable (rows already in
# results/*.csv are skipped), so the script can be rerun after a crash.
set -euo pipefail
cd "$(dirname "$0")"
source ~/MML/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="python run.py"
stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }

stamp "1. dev: alpha tuning"
# blend_a0.0 ranks frames exactly like var_raw and blend_a1.0 like relevance.
$R eval --split dev --k 16 --methods blind uniform \
    blend_a0.0 blend_a0.25 blend_a0.5 blend_a0.75 blend_a1.0
A=$(python pick_alpha.py)
stamp "alpha* = $A"; echo "$A" > results/alpha.txt

stamp "2. test: main table k=16"
$R eval --split test --k 16 --methods blind uniform relevance mean_opt max_opt per_option var_raw "blend_a$A"

stamp "3. test: belief-targeted two-step pilot (RQ3; also writes uniform k=8)"
$R loop --split test

stamp "4. test: evidence-value probe + oracle set (RQ1, RQ2)"
$R probe --split test --n "${PROBE_N:-60}"

stamp "5. test: ablations (variance variants, margin; alpha is swept on dev only)"
$R eval --split test --k 16 --methods var_centred var_z margin "blend_a${A}_var_z"

stamp "6. test: option text ablation (question-first template, option alone)"
$R eval --split test --k 16 --opt opt_tmpl --methods var_raw "blend_a$A"
$R eval --split test --k 16 --opt opt_only --methods var_raw "blend_a$A"

stamp "7. test: k=8 for main methods"
$R eval --split test --k 8 --methods relevance var_raw "blend_a$A"

stamp "done"
