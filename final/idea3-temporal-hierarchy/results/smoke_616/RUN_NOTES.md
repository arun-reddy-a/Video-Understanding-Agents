# Colab smoke index: Video 616

## Outcome

The first real-data `windowed_h0` tree completed successfully on an NVIDIA L4
Colab session. The output is stored durably under:

`MyDrive/MMML/video understanding/idea3_final_tree_results/`

The generated tree is:

`trees/windowed_h0/multimodal/616.json`

The condition-specific checkpoint is:

`stream_progress_windowed_h0_multimodal_r2.json`

## Validation

- Stream status: video 616 completed, no failures, no missing archive assets.
- Tree mode: multimodal; no subtitle fallback.
- Boundary method: context-aware `windowed_h0`, radius 2.
- Structural audit: valid with no errors.
- Hierarchy: 6 chapters and 26 leaf sections over 2,645.5 seconds.
- Leaf duration: 46.0–180.0 seconds, mean 101.75 seconds.
- Coverage: leaf intervals form a complete, gap-free partition.

These values are plausible relative to the midterm tree distribution and pass
the planned smoke gate. They do not establish that radius 2 is better; radius
selection still requires development comparisons.

## Operational note

The Colab CLI detached while the indexing cell continued remotely. The tree and
checkpoint were retrieved from Drive and audited locally. After completion, the
Colab backend continued to report the detached notebook execution as busy, and
`restart-kernel` did not clear the stale execution state. No second indexing run
was started.

The session should be stopped and recreated only with user approval. Once a
healthy session is available, the next step is to run the audit notebook, save
its executed copy to Drive, and then expand the development batch.
