# Search, Reader, and Evaluation Handoff

## Current readiness

Read `HANDOFF_MANIFEST.json` first. Code and schema integration are ready. The
currently stored video-616 tree is an infrastructure smoke artifact only. Do
not begin the final comparison until `primary_data_ready` is `true` and
all configured Video-MME tree-condition directories, audits, configurations,
and failure records are present.

The complete Video-MME handoff is stored under
`MyDrive/MMML/video understanding/idea3_final_tree_results/primary_videomme`.
Require `tree_handoff_summary.json` to report `ready: true` before using it for
the frozen comparison.

## What Sanay provides

The optional external-development handoff root is
`MyDrive/MMML/video understanding/idea3_final_tree_results/development`.
For every tree condition it contains:

- One isolated condition directory such as
  `conditions/windowed_h0_multimodal_r2/`; within it, JSON trees are under
  `trees/<boundary_method>/<tree_mode>/<video_id>.json`.
- `config_<boundary_method>_<tree_mode>.json` with the exact tree settings.
- A condition-specific `stream_progress_*.json` with completed videos and
  failures.
- `analysis/*_tree_audit.csv` proving hierarchy validity and summarizing tree
  size and leaf duration.
- `analysis/adjacent_vs_windowed.csv` when both boundary methods exist.
- The exact `selection_manifest.csv`, `stage_a_config.json`, and
  `stage_a_summary.json` used to generate the trees.

New trees add top-level provenance fields, but the node schema is unchanged:

```json
{
  "video_id": "007",
  "boundary_method": "windowed_h0",
  "context_radius": 2,
  "tree_mode": "multimodal",
  "nodes": [
    {
      "id": "n0",
      "level": 0,
      "start": 0.0,
      "end": 3600.0,
      "parent": null,
      "children": ["n1"],
      "subtitle_text": "..."
    }
  ]
}
```

The search loader should ignore unknown top-level fields and continue to use
the existing node fields.

## Search/reader implementation responsibilities

1. Load old and new trees through the same search interface.
2. Parameterize the total frame budget and uniform/tree allocation.
3. Merge, deduplicate, refill, and chronologically order selected frames.
4. Implement the shared subtitle-only, uniform-plus-subtitle, and
   tree-plus-subtitle reader conditions.
5. Keep frame, subtitle-token, reader-call, prompt, resolution, and model
   budgets matched.
6. Reproduce a saved baseline before new reader evaluation.
7. Select search settings on development data only.
8. Run the frozen test configurations once.
9. Export selected timestamps and node IDs so Sanay can perform selector-bias
   and boundary failure analysis.
10. Compute accuracy, correct-answer log probability, evidence coverage,
    all-moment coverage, video-level bootstrap intervals, and cost.

## Dataset boundary

`scripts/stream_videomme.py` knows the official Video-MME ZIP layout and is the
only dataset-specific part of Sanay's new code. The actual tree runtime in
`scripts/tree_pipeline.py` accepts any local `VideoAsset` consisting of:

- `video_id`
- local `video_path`
- optional local `subtitle_path`
- optional source `asset_id`

CG-Bench and LVBench acquisition is separate from this repository's tree code.
Once staged for the shared reader evaluation, write a CSV with `video_id`,
`video_path`, optional `subtitle_path`, and optional `asset_id`. Notebook 02 and
`scripts/stage_a_matrix.py` consume this directly and generate all Stage A
conditions without a dataset-specific downloader.

LVBench has no subtitles, so it should use `mode="video_only"`. Missing
Video-MME subtitle files automatically produce explicitly marked video-only
fallback trees; questions are not dropped.

## Do not change after handoff

After the development setting is frozen, neither person should change:

- Boundary method or context radius.
- Tree duration safeguards or persistence quantiles.
- Uniform/tree allocation.
- Subtitle protocol or token cap.
- Reader prompt, model, resolution, or option scoring.
- Test-video inclusion based on observed accuracy.

Implementation bugs may be fixed, but the fix and affected runs must be logged.

