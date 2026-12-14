# Idea 3 final results: three test sets (32 frames, frames only, frozen Qwen2.5-VL-7B)

Accuracy with 95% intervals from 1,000 video-level bootstrap resamples (seed 0). Differences are paired per question.
Video-MME: 900 questions (log-det is Karan's saved rows; uniform is our re-run through the same frame pipeline, which
gives the same answer as Karan's uniform on 881/900 questions).
CG-Bench test: 1,738 questions, 5–8 options. LVBench test: 360 questions. On CG-Bench and LVBench, uniform and log-det
were re-run on our own video copies, so every comparison uses identical inputs.

## Accuracy

| Condition | Video-MME long | CG-Bench test | LVBench test |
|---|---|---|---|
| Uniform | 51.0 [47.9, 54.3] | 35.7 [33.7, 37.9] | 36.4 [32.3, 40.8] |
| CLIP log-det | **55.2** [51.8, 58.6] | **40.4** [38.0, 42.8] | **46.1** [41.0, 51.1] |
| Old tree (adjacent H0) | 51.2 | 39.9 | 43.6 |
| New tree (windowed H0, r=2) | 51.9 | 39.6 | 44.7 |
| 8 uniform + 24 tree | 49.9 | 39.8 | 45.0 |
| 16 uniform + 16 tree (primary) | 52.7 | 38.7 | 43.9 |
| 24 uniform + 8 tree | 53.6 | 38.4 | 43.1 |

Sanity check against Karan's published 32-frame numbers: CG-Bench uniform 35.3 / log-det 38.7, LVBench 38.3 / 45.8.

## Paired differences (new tree, tree-only)

| | Video-MME | CG-Bench | LVBench |
|---|---|---|---|
| vs uniform | +0.9 [-2.3, +4.0] | **+3.9 [+1.7, +6.1]** | **+8.3 [+2.6, +14.2]** |
| vs log-det | **-3.3 [-6.0, -0.7]** | -0.8 [-2.8, +1.0] | -1.4 [-6.1, +4.1] |
| vs old tree | +0.7 [-0.6, +1.9] | -0.3 [-1.2, +0.5] | +1.1 [-0.5, +2.9] |
| 16+16 mix vs tree-only | +0.8 [-1.4, +3.0] | -0.9 [-2.7, +1.0] | -0.8 [-6.5, +4.7] |

## Evidence hits (CG-Bench and LVBench mark the evidence moments)

Share of questions where at least one selected frame lands within 5 s of an annotated moment, and accuracy split by hit/miss.

| | Hit rate | Accuracy if hit | Accuracy if missed | Wrong answers that were search misses |
|---|---|---|---|---|
| CG-Bench uniform | 60.6% | 36.8 | 34.0 | 40.5% |
| CG-Bench log-det | 73.6% | 42.2 | 35.3 | 28.7% |
| CG-Bench new tree | 58.6% | 43.2 | 34.4 | 45.0% |
| LVBench uniform | 38.6% | 40.3 | 33.9 | 63.8% |
| LVBench log-det | 68.6% | 47.8 | 42.5 | 33.5% |
| LVBench new tree | 55.8% | 50.2 | 37.7 | 49.7% |

Mixing in uniform frames raises the hit rate (CG-Bench 16+16: 66.8%) but not accuracy.

## Takeaways

1. The tree's value depends on the benchmark. On CG-Bench and LVBench, where evidence is local and annotated, tree search
   clearly beats uniform (+3.9, +8.3) and is statistically tied with CLIP log-det. On Video-MME, which has more global
   questions, it only ties uniform and is below log-det.
2. Coverage helps only where questions are global. Mixing uniform frames into the tree helps on Video-MME (best 24+8:
   53.6; Temporal Reasoning 37.4 -> 50.5) but slightly hurts on CG-Bench and LVBench. No fixed mix wins everywhere.
3. The new windowed tree does not change accuracy on any set (all differences within about ±1 point).
4. The tree's bottleneck is finding the right section, not reading it. When its frames hit the evidence, the reader
   does as well as or better than with log-det (CG-Bench 43.2 vs 42.2; LVBench 50.2 vs 47.8), but it hits the evidence
   less often (58.6% vs 73.6%; 55.8% vs 68.6%), and about half its wrong answers are search misses. (Conditional
   accuracies compare different question subsets, so they are descriptive, not causal.)
5. Even with the evidence in view the reader is right only 42–50% of the time, so reader capacity caps every method.

Overall: a reusable temporal hierarchy is competitive with the best training-free selector on evidence-local
benchmarks, but neither the hierarchy nor coverage mixing beats relevance-plus-diversity selection (log-det) overall.
