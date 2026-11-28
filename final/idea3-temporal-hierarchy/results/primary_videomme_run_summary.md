# Video-MME tree handoff run summary

Completed 28 November 2026 on a Google Colab NVIDIA L4 runtime with 22.0 GiB
of GPU memory.

## Timing

- End-to-end wall time: approximately 6 hours 55 minutes. This spans the
  production cell start at 27 November 2026, 7:36 PM EST through completion of
  tree generation and final audits shortly before 28 November 2026, 2:33 AM
  EST.
- Sum of recorded per-video indexing times: 21,276.2 seconds (5.91 hours).
- Mean per-video indexing time: 70.9 seconds.
- Median per-video indexing time: 71.5 seconds.
- Minimum/maximum per-video indexing time: 17.3/158.5 seconds.
- The difference between summed indexing time and wall time covers model
  setup, archive and subtitle transfers, extraction, Drive I/O, and final
  structural audits.

## Completion

- Frozen Video-MME long videos: 300/300 completed.
- Failed videos: 0.
- Missing archive entries: 0.
- Conditions: 8 (adjacent H0 in two modalities plus windowed H0 radii 1, 2,
  and 3 in two modalities).
- Structural audit: 300/300 valid trees in every condition.
- Final readiness gate: `tree_handoff_summary.json` reported `ready: true`.

Two isolated unreadable-frame warnings and one possible missed-subtitle warning
were emitted during processing. All affected videos completed successfully and
passed the structural audits.
