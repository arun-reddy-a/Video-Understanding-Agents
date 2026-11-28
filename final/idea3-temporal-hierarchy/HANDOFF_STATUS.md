# Idea 3 tree handoff status

Status as of 27 November 2026. `EXECUTION_PLAN.md` remains the source of truth.

## Completed by Sanay

- Preserved the frozen `adjacent_h0` implementation and node schema.
- Implemented context-aware `windowed_h0` with radii 1, 2, and 4 support.
- Added provenance, shared embedding caches, per-condition output isolation,
  hierarchy audits, and a dataset-neutral local-path manifest runner.
- Added the exact eight-condition optional external Stage A2 matrix.
- Added GitHub/Colab notebooks, a preregistration, README run order, and Sai's
  handoff contract.
- Passed all 41 low-resource tests locally and on an A100 Colab runtime.
- Completed a real-video infrastructure smoke test on Video-MME video 616. Its
  radius-2 multimodal tree is structurally valid, with 6 chapters and 26 leaf
  sections over 2,645.5 seconds. This validates the fixed radius-2 pipeline but
  is not reader-performance evidence.

## Primary Video-MME path

The primary assignment experiment no longer waits on CG-Bench or LVBench.
Radius 2 is preregistered rather than selected using Video-MME answers. Sanay
generates adjacent-H0 and radius-2 windowed-H0 trees in video-only and
multimodal modes, audits them, and gives them to Sai for a budget-matched,
once-only reader evaluation.

The code is ready, but the full primary tree data has not yet been generated.
`HANDOFF_MANIFEST.json` is the authoritative machine-readable inventory. Its
`primary_data_ready_for_sai` field remains `false` until all four primary
conditions, their audits, and their failure records exist for the frozen
Video-MME selection. Sai may use video 616 to test the loader, but not as the
final search/evaluation input.

## Optional external development boundary

The mounted Drive folder contains the smoke-test outputs but no frozen CG-Bench
validation or LVBench training-grid media/manifest. The repository also does
not contain the team split membership needed to reconstruct those sets.

The optional Stage A2 sensitivity run waits for one of the following shared
inputs:

1. A CSV containing `video_id,video_path,subtitle_path,asset_id` for the frozen
   development videos already staged in Colab/Drive; or
2. The team-owned frozen video-ID split plus authorized dataset access.

CG-Bench is gated and cannot be downloaded without the account owner accepting
its access terms. Choosing an arbitrary LVBench subset would change the frozen
evaluation protocol, so it was not used as a substitute.

## Optional-extension continuation

Once the shared manifest and media exist, run notebooks 02 and 03. Notebook 02
generates all applicable Stage A conditions under:

`MyDrive/MMML/video understanding/idea3_final_tree_results/development`

Notebook 03 validates every tree and writes the combined structural summary.
Sanay then gives those artifacts to Sai for development evidence-coverage
analysis. Any extension-specific setting is frozen before its external test
run and does not modify the primary Video-MME result.
