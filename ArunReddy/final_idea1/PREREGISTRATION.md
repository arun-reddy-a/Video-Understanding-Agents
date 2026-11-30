# Pre-registration: Idea 1 final experiments (written 2026-11-30, before any test run)

Protocol: `ArunReddy/eval_protocol.md`. Reader: frozen `Qwen/Qwen2.5-VL-7B-Instruct`, bf16, team prompt and
video input (`transformers==4.57.1`, `qwen-vl-utils==0.0.14`); answer = argmax of the letters' first-token
probabilities. Candidate frames: 1 fps, resized as qwen-vl-utils does. Intervals: 1,000 video-level bootstrap
resamples, seed 0. Video-MME long (300 videos, 900 questions) is the test set and is read once per method.
Video-MME medium is used for development (not on the poster panel; disjoint videos). CG-Bench and LVBench are
not used: CG-Bench is gated and the team's frozen dev split files are not in the repository.

Contamination note: the midterm tuned α on 20 Video-MME long videos and evaluated on 60 more (80 videos, 240
questions). Every test table is also reported on the 660 questions from the other 220 videos.

## Experiment 1 — existing selectors at full scale (test, 900 q, 32 frames)
Conditions, each read once:
1. `uniform` — lmms-eval's 32 frames (must reproduce the team's saved run: argmax agreement reported)
2. `clip_logdet_b0.25` — greedy log-det, CLIP-L/14, quality exp(0.25·z(question–frame cosine)) (primary reference)
3. `siglip_relevance_topk` — 32 highest SigLIP question–frame cosines
4. `siglip_logdet_b0.25` — as 2 with SigLIP features and relevance
5. `blend_a0.75+spread` — 0.75·z(relevance) + 0.25·z(option variance, "Answer: o. Question: q"), top-k with ≥ T/64 s gaps
6. `seg_varz_optonly` — option-only z-variance, best smoothed frame in each of 32 segments
7. `clip_logdet_optaware` — as 2 with quality from 0.75·z(CLIP relevance) + 0.25·z(SigLIP option-only z-variance)
8–9. `uniform_64`, `uniform_128` — cost references (same sampler, more frames)

Primary comparison: each selector − `clip_logdet_b0.25`, accuracy and log p(correct), paired, video bootstrap.
Pre-specified contrasts: 4−2 (encoder), 7−2 (option-aware quality), 4−3 (set rule), 5−3 (spread fix),
6−1, 2−1, 8−1, 9−1. Secondary: per task/category, selection geometry, clustered OLS of per-question
Δ log p on geometry and question features, option-text spread tertiles, blind-answerable split.

## Experiment 2 — failure anatomy (dev: medium set A, ≤ 450 q)
Probe: uniform-8 base + each candidate frame (every `stride` s, stride fixed before launch from smoke timing)
as a duplicated pair. e(f) = margin gain of the correct answer. Interventions: blind, uniform-8/32, uniform-32
reversed, CLIP log-det-32, oracle top-2/4/8, oracle-8 + uniform-24, oracle-4 + 4/12/28 low-value frames,
all 15 pairs among the top-6 frames. Thresholds (fixed now): decisive frame e ≥ 0.5 nats, moments split by
> 30 s, synergy ≥ 0.5 nats. Outcome categories assigned in this order: answerable without frames; solved by
uniform-32; selection-limited (some oracle set correct); reader-limited.

## Experiment 3 — new training-free selectors (dev: medium set B → test once)
- Method A: reader-written visual hypothesis per option (≤ 48 tokens; "not mentioned"-type options skipped) as
  separate queries; log-det over CLIP features with quality exp(0.25·z(max over options of z(relevance)))
  ("union") or a per-option round-robin quota.
- Method B: read uniform-8 (p₀); probe C candidates from the CLIP log-det pool (conditioned on, and ≥ 2 s
  from, the first 8 frames) as duplicated pairs; score = belief shift Σₒ p₀(o)|Δₒ − Δ̄| or entropy drop;
  choose 24 by β·z(score) + log-det conditioned on the first 8; read the 32 frames.
- Method A+B: Method B with candidates from Method A's pool, inheriting A's and B's frozen settings.
- Dev grid: A ∈ {SigLIP, CLIP queries} × {union, quota}; B ∈ {belief shift, entropy drop} × β ∈ {0.5, 2.0}.
- Selection rule: highest mean log p(correct) on dev; ties to the setting listed first (simpler).
  `frozen_config.json` is written and committed before the first test question is read.
- Test: A, B, A+B once each on all 900 long questions; paired against Experiment 1's CLIP log-det and uniform
  (same reader, same questions); reader calls and tokens per question reported, with uniform-64/128 as the
  matched-cost reference.
- Deviation from the plan, decided before any result: a second probing round for B is not run (cost).

## Run settings fixed from smoke-test timing (before any full run)
Smoke tests (chunk-20 videos, every stage including analysis) passed for all three experiments; uniform
reproduced the team's saved run on 15/15 questions (mean |Δp| = 0.007). Measured: 0.5 s per 32-frame read,
0.17–0.19 s per probe frame. To stay within 4 h of one H100 per experiment (soft stop at 3 h 45 min):
- Experiment 1: all 9 conditions on all 900 questions (projected 2.1 h).
- Experiment 2: probe stride 6 s (instead of 3 s), all 450 set-A questions (projected 3.4 h).
- Experiment 3: C = 40 probed candidates (B keeps 24 of 40), Method B dev sweep on the first 150 set-B
  questions, Method A sweep on all 450; **Method A+B is not run** on the test set (it would double the
  probe cost). Test = A and B on all 900 questions (projected 3.3 h).
- Reader inputs are built by the processor on the GPU; outputs were checked to be bit-identical to the CPU path.
