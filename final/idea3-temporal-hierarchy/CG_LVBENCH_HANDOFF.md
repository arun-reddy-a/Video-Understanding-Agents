# CG-Bench/LVBench tree handoff

This document is the operational record for Sanay's optional external tree
extension. It does not change the preregistered Video-MME result and it does not
implement question search or reader inference.

## Frozen inputs

The local `splits_cg_lvbench.tgz` archive was exported on 4 December 2026 and
contains the exact question rows used by the team's comparison panel. The
acquisition script verifies every recorded SHA-256 before doing any work.

| Split | Role | Questions | Videos | Tree use |
| --- | --- | ---: | ---: | --- |
| `cg_val_dev` | development | 594 | 63 | radius 1/2/3, video-only and subtitle-aware where available |
| `lvbench_dev` | development | 1,011 | 67 | radius 1/2/3, video-only |
| `cgbench_test` | frozen test | 1,738 | 171 | only after development setting freeze |
| `lvbench_test` | frozen test | 360 | 24 | only after development setting freeze |

Question keys are `(source, video, question_id)`. The question JSONL, source
media, local-path manifests, acquisition checksums, trees, configs, audits,
progress files, failures, and timing records are durable under:

```text
MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension/
```

Media are also staged in `/content/idea3_extension/` while the L4 runtime is
active. The repository is cloned only to `/content`; no repository copy is
placed in Drive.

## Data sources

- CG-Bench rows use the `shuzhig/cgbench` 3-fps, 480p, no-audio academic
  mirror. That representation is sufficient for the frozen 2-second visual
  sampling interval and deliberately does not add an audio condition.
- The MINERVA rows within `cg_val_dev` use `haonan3/MINERVA` directly.
- CG subtitle files are attached only when a matching published subtitle
  exists. Missing subtitles remain explicitly video-only; they are not treated
  as empty language evidence.
- LVBench uses the 103-video `lmms-eval/LVBench` archive release and the
  supplied split selects 91 of those videos across development and test.

## Sanay completion gate

Sanay's side is complete only when all of the following are true:

1. All four split checksums and exact question/video counts pass.
2. Every one of the 234 distinct CG/MINERVA videos and 91 distinct LVBench
   videos is present in the durable asset inventory, with no unresolved
   acquisition failure.
3. The 63-video CG development sweep and 67-video LVBench development sweep
   finish, and every expected tree passes the structural audit.
4. The development-only radius comparison and indexing-cost summary are saved,
   and the external radius is frozen without using test answers.
5. Required trees for all 171 CG and 24 LVBench test videos are generated with
   the frozen setting and pass the structural audit.
6. The handoff includes trees, manifests, question JSONL, subtitle-availability
   information, configs, failures, checksums, timings, and clear reader-side
   directions.
7. Local tests pass, sequential commits are pushed to
   `VL-temporal-boundries`, and a final independent count audit agrees with all
   frozen split counts.

Until all seven gates pass, `HANDOFF_STATUS.md` must not call this extension
complete.

## Completion record

The frozen test-tree generation completed on 5 December 2026. The shared Drive
handoff contains the CG-Bench test output and the complete LVBench test output.
For LVBench, all 24 videos completed with no failures; both
`adjacent_h0_video_only_r0` and `windowed_h0_video_only_r2` contain 24 valid
trees. The 80 LVBench result files were copied into `trees/lvbench_test` and
independently hash-matched against the validated staging output. Compute was
then terminated and Cloud project billing was disabled.
