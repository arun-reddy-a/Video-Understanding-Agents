# Idea 3 preregistration and freeze points

This document operationalizes `EXECUTION_PLAN.md`; that plan remains the source
of truth.

## Development and test separation

- Development: CG-Bench validation and LVBench training grid.
- Test: Video-MME long, CG-Bench 2+, and LVBench evaluation grid.
- The old 24-video Video-MME sample and video 616 are midterm/infrastructure
  evidence only. They will not select a context radius or search setting.
- Test configurations run once after the joint freeze.

## Sanay's Stage A sweep

For the same frozen development manifest, generate:

- `adjacent_h0`, video-only and multimodal, radius 0.
- `windowed_h0`, video-only and multimodal, radii 1, 2, and 4.

Keep grid spacing, smoothing, persistence quantiles, duration safeguards,
encoders, and JSON node schema fixed. Reject configurations with invalid trees,
pathological leaf durations, or unjustified indexing cost. Structural results
alone do not prove question evidence coverage.

## Joint freeze

Sanay provides all tree JSON, structural audits, indexing times, and provenance.
Sai evaluates evidence coverage and downstream development behavior. Together
they freeze one radius, frame allocation, and subtitle protocol. No setting is
changed after final-test evaluation begins.

## Required handoff record

The frozen handoff must include the selection manifest, exact configuration,
tree paths, audit CSVs, failures, indexing time, selected radius and rationale,
and the Git commit used to generate it.
