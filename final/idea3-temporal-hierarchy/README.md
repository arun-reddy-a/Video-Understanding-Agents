# Idea 3: Reusable Multimodal Temporal Hierarchy

This is the final-assignment workspace for Idea 3. It extends the midterm tree
without moving or breaking the frozen baseline:

- Midterm tree: `baseline/VL-temporal-boundary/`
- Midterm search/reader: the existing `idea3_search_reader` workspace.
- Integrated final plan: [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md)
- Search/reader handoff: [`SEARCH_READER_HANDOFF.md`](SEARCH_READER_HANDOFF.md)
- Machine-readable handoff inventory: [`HANDOFF_MANIFEST.json`](HANDOFF_MANIFEST.json)

The new code adds context-aware `windowed_h0` boundaries, a dataset-neutral
Stage A development runner, shared embedding caches, and structural audits. A
Video-MME streaming utility remains available only for infrastructure smoke
tests and the eventual frozen test run. It does **not** add raw audio or an
unrestricted iterative agent.

## Run order

Run the notebooks in order. On GitHub, open a notebook and select **Open in
Colab**, or use these links after the commits are pushed:

1. [`01_smoke_tests.ipynb`](notebooks/01_smoke_tests.ipynb) - CPU-friendly
   tests; no video download.
2. [`02_stream_tree_indexing.ipynb`](notebooks/02_stream_tree_indexing.ipynb) -
   the optional external Stage A development matrix with Drive persistence.
3. [`03_audit_trees.ipynb`](notebooks/03_audit_trees.ipynb) - combined hierarchy
   checks and structural summaries.
4. [`04_full_videomme_tree_handoff.ipynb`](notebooks/04_full_videomme_tree_handoff.ipynb) -
   the complete one-pass tree handoff for all 300 Video-MME long videos.

Do not begin a full indexing run immediately. The intended sequence is:

1. Run notebook 01 and require all tests to pass.
2. Run notebook 04 for the complete Video-MME tree handoff. Radius 2 remains
   the primary reader condition; the configured radius sweep is retained as
   tree-only diagnostic information. The notebook uses the committed,
   pinned 300-video manifest in `manifests/videomme_long_300.csv`.
3. Require `tree_handoff_summary.json` to report `ready: true`. Then provide
   the frozen manifest, all tree directories, configurations, audits,
   checkpoints, failures, and timings for the once-only matched reader
   evaluation. Do not change radius based on Video-MME answers.

The production run completed on 28 November 2026. All 300 videos and all eight
configured conditions passed the structural audit; the durable Drive folder is
ready for the reader/search handoff.

Optional external extension:

1. Stage the frozen **development split only** (`cg_val_dev`: 63 videos and
   `lvbench_dev`: 67 videos) in `/content`.
2. Copy `manifests/development_manifest_template.csv` to
   `/content/development_manifest.csv` and fill in local paths.
3. Set the diagnostic radius list once, then run notebook 02. It creates the
   adjacent baselines plus every configured Stage A2 radius condition:
   adjacent-H0 and a configured windowed-H0 radius sweep, each in video-only and multimodal
   modes. LVBench is evaluated through its applicable video-only conditions.
4. Run notebook 03 and require every expected tree to pass its audit.
5. Provide the external-development handoff for evidence-coverage analysis.
6. Freeze extension-specific settings before any external test run; do not
   relabel the preregistered Video-MME radius-2 result.

Do **not** expand the old 24-video EDA sample. It is a frozen midterm reference,
not the final development set. The committed one-video Video-MME result is only
an end-to-end smoke test.

## Storage behavior

`02_stream_tree_indexing.ipynb` mounts Google Drive. Stage A trees, audits,
configuration, and embedding caches are written under
`MyDrive/MMML/video understanding/idea3_final_tree_results/development`.
Development videos remain in Colab's temporary `/content` storage.

The Video-MME streaming driver used for smoke testing and the primary frozen
run handles each official archive as follows:

1. Resumes or downloads the archive.
2. Extracts one selected MP4.
3. Builds and saves its tree.
4. Deletes that MP4.
5. Repeats for other selected videos in the archive.
6. Deletes the archive.

Rerunning the same configuration skips completed trees. Each condition uses a
separate checkpoint named
`stream_progress_<method>_<mode>_r<radius>.json`, so an adjacent-tree run cannot
accidentally skip a completed windowed-tree run. Official videos with no
subtitle file fall back to a named video-only tree rather than being dropped.

For the complete handoff, use `scripts/videomme_tree_matrix.py`, as notebook 04
does. It downloads each archive once, embeds each extracted video once, and
builds all configured conditions from the shared embeddings. Its
`matrix_progress.json` prevents resuming with a different radius list.

Colab still needs enough temporary space for one complete official ZIP plus one
extracted video. If that single-archive requirement exceeds the runtime disk,
stop and record the archive name; do not disable cleanup or move the entire
dataset to Drive.

## What Sanay runs

- All three notebooks above after the shared development videos are staged.
- The complete Stage A radius sweep and structural audit on development data.
- Final tree generation after settings are frozen.
- Indexing-time, boundary-stability, and selector-bias summaries.

## Search/reader responsibilities

The search/reader side receives tree JSON rather than regenerating embeddings:

- The uniform/tree frame-budget mixture.
- Search and reader integration.
- Subtitle-only and matched subtitle-reader conditions.
- Reader calls, tokens, accuracy, correct-answer log probability, evidence
  coverage, bootstraps, and final plots.

If search or reader work is not ready, tree generation and auditing can finish
independently. Record the handoff directory and configuration; do not add search
logic to the tree notebooks as an emergency workaround.

The Stage A runner is dataset-independent and consumes local paths. Dataset
acquisition remains shared infrastructure; it is deliberately separate from
tree construction. The exact manifest interface is in `SEARCH_READER_HANDOFF.md`.

## Stage A command-line equivalent

After staging development media, the notebook is equivalent to:

```bash
python final/idea3-temporal-hierarchy/scripts/stage_a_matrix.py \
  --manifest /content/development_manifest.csv \
  --dataset-dir /content/development-data \
  --radii 1 2 3 \
  --output-root "/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/development"
```

Expected durable outputs include `stage_a_config.json`,
`stage_a_summary.json`, `selection_manifest.csv`, a shared `cache/`, one
isolated directory per condition under `conditions/`, and audit CSVs under
`analysis/`.

## Frozen CG-Bench/LVBench extension

The team supplied `splits_cg_lvbench.tgz` on 4 December 2026. Its four files
and SHA-256 values are validated before acquisition:

- `cg_val_dev`: 594 questions over 63 videos (CG-Bench train plus MINERVA).
- `lvbench_dev`: 1,011 questions over 67 videos.
- `cgbench_test`: 1,738 questions over 171 videos.
- `lvbench_test`: 360 questions over 24 videos.

The archive is local input and remains ignored by Git. The acquisition script
uses the compact public CG-Bench mirror, the public MINERVA repository for the
MINERVA portion, and the lmms-eval LVBench archive release. It records the
source, size, and SHA-256 for every video and refuses to report completion when
an ID is missing. CG subtitles are used only where the published mirror has a
matching file; LVBench remains video-only.

Run acquisition first:

```bash
python final/idea3-temporal-hierarchy/scripts/acquire_extension_assets.py \
  --split-archive /content/splits_cg_lvbench.tgz \
  --work-root /content/idea3_extension \
  --drive-root "/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension"
```

For an unattended Colab run, the committed orchestrator performs acquisition
and both development matrices sequentially while updating
`development_pipeline_status.json` in Drive:

```bash
python final/idea3-temporal-hierarchy/scripts/run_extension_development_colab.py
```

For the complete, resumable overnight extension handoff, use
`run_extension_handoff_colab.py`. It checks Drive between stages, skips outputs
whose readiness summaries already pass, records `overnight_handoff_status.json`,
freezes the preregistered radius 2 from development-only diagnostics, and then
generates and audits both frozen test splits:

```bash
python final/idea3-temporal-hierarchy/scripts/run_extension_handoff_colab.py
```

Launch it as a detached process when operating through the Colab CLI. A CLI
disconnect does not stop the process. If Colab reclaims the VM, mount Drive,
restore the split archive in `/content`, and launch the same command again; all
validated stages and completed per-video trees are skipped.

Then run the development sweeps. CG-Bench receives the adjacent/radius-1/2/3
video-only and multimodal conditions; LVBench receives the four applicable
video-only conditions:

```bash
python final/idea3-temporal-hierarchy/scripts/extension_tree_matrix.py \
  --manifest /content/idea3_extension/manifests/cg_val_dev.csv \
  --work-dir /content/idea3_extension/tree_work/cg_val_dev \
  --radii 1 2 3 \
  --output-root "/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension/trees/cg_val_dev"

python final/idea3-temporal-hierarchy/scripts/extension_tree_matrix.py \
  --manifest /content/idea3_extension/manifests/lvbench_dev.csv \
  --work-dir /content/idea3_extension/tree_work/lvbench_dev \
  --radii 1 2 3 --video-only \
  --output-root "/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension/trees/lvbench_dev"
```

Do not tune on either test split. After the extension radius is frozen from
development-only structural/evidence analysis, generate test trees with that
recorded configuration and hand the JSON, manifests, audits, and questions to
the search/reader side.

Question files and split manifests should be versioned or checksummed. Media can
remain outside Git and be processed sequentially through `/content`; durable
trees, audits, configuration, and failure records belong in the project Drive
folder.

## Local tests

From the repository root:

```bash
python -m pytest -q final/idea3-temporal-hierarchy/tests baseline/VL-temporal-boundary/tests
```

The tests mock networks, video decoders, and encoders. They require little CPU,
memory, or disk and do not download model weights or datasets.

## Regenerating notebooks

The notebooks are generated from `build_notebooks.py` so their setup and
instructions stay synchronized:

```bash
python final/idea3-temporal-hierarchy/build_notebooks.py
```
