#!/usr/bin/env bash
# Second half of the experiments, reordered after the failure diagnosis (replaces steps 4-7 of
# pipeline.sh and pipeline_extra.sh). Resumable like pipeline.sh.
set -euo pipefail
cd "$(dirname "$0")"
source ~/MML/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R="python run.py"
A=$(cat results/alpha.txt)
stamp() { echo "=== $(date -u +%H:%M:%S) $*"; }

stamp "4. test: evidence-value probe + oracle set (RQ1, RQ2)"
$R probe --split test --n "${PROBE_N:-60}"

stamp "4b. test: reader-scored selection without the answer (reuses probe reads)"
$R probesel --split test

stamp "4c. test: segment-stratified selection (coverage fix)"
$R eval --split test --k 16 --methods seg:relevance "seg:blend_a$A" seg:var_z seg:maxopt_z

stamp "5. test: spread ablation and variance variants"
$R eval --split test --k 16 --methods "blend_a$A+spread" var_raw+spread var_z margin var_centred

stamp "6. test: option text alone"
$R eval --split test --k 16 --opt opt_only --methods var_raw "blend_a$A" seg:var_z

stamp "7. test: k=8"
$R eval --split test --k 8 --methods relevance "blend_a$A" "seg:blend_a$A"

stamp "done"
