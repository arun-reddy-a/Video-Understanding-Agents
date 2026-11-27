# Idea 3: Reusable Multimodal Temporal Hierarchy

This is the final-assignment workspace for Idea 3. It extends the midterm tree
without moving or breaking the frozen baseline:

- Midterm tree: `baseline/VL-temporal-boundary/`
- Midterm search/reader: `SaiChaganty/idea3_search_reader/`
- Integrated final plan: [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md)
- Search/reader handoff: [`SAI_HANDOFF.md`](SAI_HANDOFF.md)

The new code adds context-aware `windowed_h0` boundaries, sequential per-video
processing, resumable archive-by-archive Video-MME downloads, and structural
audits. It does **not** add raw audio or an unrestricted iterative agent.

## Run order

Run the notebooks in order. On GitHub, open a notebook and select **Open in
Colab**, or use these links after the commits are pushed:

1. [`01_smoke_tests.ipynb`](notebooks/01_smoke_tests.ipynb) - CPU-friendly
   tests; no video download.
2. [`02_stream_tree_indexing.ipynb`](notebooks/02_stream_tree_indexing.ipynb) -
   GPU indexing with Drive persistence and temporary local videos.
3. [`03_audit_trees.ipynb`](notebooks/03_audit_trees.ipynb) - hierarchy checks
   and adjacent-versus-windowed summaries.

Do not begin a full indexing run immediately. The intended sequence is:

1. Run notebook 01 and require all tests to pass.
2. In notebook 02, leave `LIMIT = 1`, `BOUNDARY_METHOD = "windowed_h0"`, and
   `CONTEXT_RADIUS = 2` for the first GPU smoke run.
3. Run notebook 03. Require a valid tree, reasonable section lengths, no
   unexplained progress failure, and no leftover MP4/ZIP.
4. Return to notebook 02 and increase `LIMIT` for a development batch.
5. Audit every batch with notebook 03.
6. Compare context radii only on development data. Freeze one radius before any
   final test evaluation.
7. Generate `adjacent_h0` trees for the same frozen selection when the existing
   midterm trees are unavailable. They are the required old-tree comparison.
8. Give Sai the frozen tree directories, configuration JSON, audit CSV,
   selection manifest, and any failure list.

## Storage behavior

`02_stream_tree_indexing.ipynb` mounts Google Drive. Tree JSON, progress, and
embedding caches are written under
`MyDrive/MMML/video understanding/idea3_final_tree_results`. Source videos and
archives use Colab's temporary `/content` storage.

For each official archive, the driver:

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

Colab still needs enough temporary space for one complete official ZIP plus one
extracted video. If that single-archive requirement exceeds the runtime disk,
stop and record the archive name; do not disable cleanup or move the entire
dataset to Drive.

## What Sanay runs

- All three notebooks above.
- The radius sweep and structural audit on development videos.
- Final tree generation after settings are frozen.
- Indexing-time, boundary-stability, and selector-bias summaries.

## What Sai runs

Sai receives tree JSON rather than regenerating tree embeddings. Sai owns:

- The uniform/tree frame-budget mixture.
- Search and reader integration.
- Subtitle-only and matched subtitle-reader conditions.
- Reader calls, tokens, accuracy, correct-answer log probability, evidence
  coverage, bootstraps, and final plots.

If search or reader work is not ready, tree generation and auditing can finish
independently. Record the handoff directory and configuration; do not add search
logic to the tree notebooks as an emergency workaround.

The streaming downloader is intentionally specific to Video-MME's official ZIP
layout. The per-video runtime is dataset-independent. CG-Bench and LVBench need
their own local-path manifest adapter; the exact interface and ownership notes
are in `SAI_HANDOFF.md`.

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
