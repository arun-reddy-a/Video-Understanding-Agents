# Idea 3: Reusable Multimodal Temporal Hierarchy

This is the final-assignment workspace for Idea 3. It extends the midterm tree
without moving or breaking the frozen baseline:

- Midterm tree: `baseline/VL-temporal-boundary/`
- Midterm search/reader: `SaiChaganty/idea3_search_reader/`
- Integrated final plan: [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md)
- Search/reader handoff: [`SAI_HANDOFF.md`](SAI_HANDOFF.md)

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
   the complete Stage A development matrix with Drive persistence.
3. [`03_audit_trees.ipynb`](notebooks/03_audit_trees.ipynb) - combined hierarchy
   checks and structural summaries.

Do not begin a full indexing run immediately. The intended sequence is:

1. Run notebook 01 and require all tests to pass.
2. Stage the shared **development split only** (CG-Bench validation and/or
   LVBench training grid) in `/content`.
3. Copy `manifests/development_manifest_template.csv` to
   `/content/development_manifest.csv` and fill in local paths.
4. Run notebook 02 once. It creates all eight preregistered Stage A conditions:
   adjacent-H0 and windowed-H0 radii 1/2/4, each in video-only and multimodal
   modes. LVBench is evaluated through its applicable video-only conditions.
5. Run notebook 03 and require every expected tree to pass its audit.
6. Give Sai the development handoff so evidence coverage can inform the joint
   radius decision. Structural statistics alone may reject a setting, but they
   do not establish downstream usefulness.
7. Jointly freeze one radius before generating any final-test tree.

Do **not** expand the old 24-video EDA sample. It is a frozen midterm reference,
not the final development set. The committed one-video Video-MME result is only
an end-to-end smoke test.

## Storage behavior

`02_stream_tree_indexing.ipynb` mounts Google Drive. Stage A trees, audits,
configuration, and embedding caches are written under
`MyDrive/MMML/video understanding/idea3_final_tree_results/development`.
Development videos remain in Colab's temporary `/content` storage.

The optional Video-MME streaming driver used for smoke testing and the frozen
test run handles each official archive as follows:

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

- All three notebooks above after the shared development videos are staged.
- The complete Stage A radius sweep and structural audit on development data.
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

The Stage A runner is dataset-independent and consumes local paths. Dataset
acquisition remains shared infrastructure; it is deliberately separate from
tree construction. The exact manifest interface is in `SAI_HANDOFF.md`.

## Stage A command-line equivalent

After staging development media, the notebook is equivalent to:

```bash
python final/idea3-temporal-hierarchy/scripts/stage_a_matrix.py \
  --manifest /content/development_manifest.csv \
  --dataset-dir /content/development-data \
  --output-root "/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/development"
```

Expected durable outputs include `stage_a_config.json`,
`stage_a_summary.json`, `selection_manifest.csv`, a shared `cache/`, one
isolated directory per condition under `conditions/`, and audit CSVs under
`analysis/`.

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
