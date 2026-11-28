# Idea 3 preregistration and freeze points

This document operationalizes `EXECUTION_PLAN.md`; that plan remains the source
of truth.

## Primary Video-MME experiment

- Main dataset: Video-MME long.
- New tree: `windowed_h0`, context radius 2, fixed before reader results.
- Baseline tree: frozen `adjacent_h0`, radius 0.
- The old 24-video sample and video 616 are midterm/infrastructure evidence
  only. They do not tune the primary configuration.
- Reader configurations run once after the budget, subtitle protocol, and
  search policy are frozen.

## Primary tree conditions

Generate adjacent-H0 and windowed-H0 radius-2 trees in video-only and
multimodal modes. Keep grid spacing, smoothing, persistence quantiles, duration
safeguards, encoders, and node schema fixed. Report invalid trees, costs, and
null or negative reader results.

## Optional external development sweep

When the frozen CG-Bench validation and LVBench training-grid manifests and
media become available, generate:

- `adjacent_h0`, video-only and multimodal, radius 0.
- `windowed_h0`, video-only and multimodal, using the radii recorded in the run
  configuration (initial default 1/2/3).

This optional sweep supports sensitivity and evidence-coverage analysis. It is
not required to run the preregistered Video-MME experiment and does not change
its radius after results are observed.

## Joint freeze

The tree handoff provides all JSON, structural audits, indexing times, and
provenance. The Video-MME frame allocation and subtitle protocol are frozen before reader
evaluation. Radius 2 is already frozen for the primary result. Optional external
settings are frozen separately using only their development splits.

## Required handoff record

The frozen handoff must include the selection manifest, exact configuration,
tree paths, audit CSVs, failures, indexing time, selected radius and rationale,
and the Git commit used to generate it.
