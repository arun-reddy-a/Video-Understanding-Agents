# Idea 3 tree handoff status

Status as of 5 December 2026. `EXECUTION_PLAN.md` remains the source of truth.

## Completed by Sanay

- Preserved the frozen `adjacent_h0` implementation and node schema.
- Implemented context-aware `windowed_h0` with a configurable positive-integer
  radius sweep.
- Added provenance, shared embedding caches, per-condition output isolation,
  hierarchy audits, and a dataset-neutral local-path manifest runner.
- Added the configurable optional external Stage A2 matrix.
- Added GitHub/Colab notebooks, a preregistration, README run order, and the
  handoff contract.
- Passed the existing low-resource test suite locally and on an A100 Colab runtime.
- Completed a real-video infrastructure smoke test on Video-MME video 616. Its
  radius-2 multimodal tree is structurally valid, with 6 chapters and 26 leaf
  sections over 2,645.5 seconds. This validates the fixed radius-2 pipeline but
  is not reader-performance evidence.

## Primary Video-MME path

The primary assignment experiment no longer waits on CG-Bench or LVBench.
Radius 2 is preregistered rather than selected using Video-MME answers. Sanay
generates adjacent-H0 and radius-2 windowed-H0 trees in video-only and
multimodal modes, audits them, and provides them for a budget-matched,
once-only reader evaluation.

Notebook 04 is the production entry point. It builds the pinned 300-video long
manifest, processes each source video once, writes every configured condition
from shared embeddings, removes temporary source media, and audits the result.
The full primary tree data was generated successfully on an L4 Colab runtime.
`HANDOFF_MANIFEST.json` is the authoritative machine-readable inventory. Its
`primary_data_ready` is `true`: all 300 frozen Video-MME long videos completed
with no failures or missing archive entries. Each of the eight configured
conditions contains 300 structurally valid trees. Video 616 may still be used
to test the loader, but the complete primary folder is the final
search/evaluation input.

The complete generated handoff belongs at:

`MyDrive/MMML/video understanding/idea3_final_tree_results/primary_videomme`

It is usable only when `tree_handoff_summary.json` reports `ready: true`.

## Optional external extension

The frozen CG-Bench/MINERVA and LVBench split bundle was subsequently supplied
and validated. Development processing froze radius 2 before either test split
was generated. The complete external handoff is stored at:

`MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension`

The final test-tree directories are `trees/cgbench_test` and
`trees/lvbench_test`. LVBench completed on 5 December 2026 with 24/24 videos,
zero failures, and 24 structurally valid trees in each of the preregistered
`adjacent_h0_video_only_r0` and `windowed_h0_video_only_r2` conditions. Its 80
result files were independently SHA-256 compared after transfer to the shared
Drive folder. CG-Bench and LVBench remain optional external evidence and do not
replace the primary Video-MME evaluation.
