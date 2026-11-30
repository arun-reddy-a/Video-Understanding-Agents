# Experiment 3 — New training-free selectors: hypothesis queries (A) and a reader-scored second look (B)

Auto-generated from `results/`. Numbers are accuracy (%) with 95% intervals from 1,000 video-level bootstrap resamples unless stated.

Dev: Video-MME medium set B (450 questions for A, 150 for B). Test: Video-MME long, 900 questions, each frozen method run once. Frozen: A = clip queries, union; B = score belief_shift, β = 0.5, C = 40 probed candidates. The configuration was written at 2026-11-30 11:13:42 UTC, before the first test question.

## 1. Dev sweep (medium set B) and the frozen choice

**Table `dev_sweep`** — Every dev configuration; the frozen one per method (highest mean log p(correct)) is ticked. Uniform-8 is Method B's first look. (`tables/dev_sweep.csv`, `.tex`)

| config | n | acc [95% CI] | mean log p(correct) | Δ log p vs CLIP log-det | frozen |
|---|---|---|---|---|---|
| A_clip_quota | 450 | 63.3 [58.4, 68.0] | -0.983 | +0.017 [-0.069, +0.101] |  |
| A_clip_union | 450 | 61.6 [57.1, 66.2] | -0.977 | +0.023 [-0.058, +0.106] | ✓ |
| A_siglip_quota | 450 | 59.6 [54.9, 64.4] | -1.004 | -0.003 [-0.090, +0.083] |  |
| A_siglip_union | 450 | 60.7 [56.0, 65.8] | -1.009 | -0.008 [-0.087, +0.077] |  |
| B_belief_shift_b0.5 | 150 | 63.3 [54.0, 70.7] | -0.946 | +0.019 [-0.095, +0.142] | ✓ |
| B_belief_shift_b2.0 | 150 | 63.3 [54.7, 70.7] | -0.951 | +0.014 [-0.088, +0.111] |  |
| B_entropy_drop_b0.5 | 150 | 60.0 [51.3, 68.7] | -1.067 | -0.102 [-0.222, +0.017] |  |
| B_entropy_drop_b2.0 | 150 | 56.7 [48.7, 64.7] | -1.113 | -0.148 [-0.295, +0.014] |  |
| clip_logdet_32 | 450 | 60.7 [56.0, 65.3] | -1.001 | +0.000 [+0.000, +0.000] |  |
| uniform_32 | 450 | 58.0 [53.3, 62.7] | -1.014 | -0.013 [-0.090, +0.061] |  |
| uniform_8 | 150 | 46.0 [37.3, 53.3] | -1.215 | -0.250 [-0.438, -0.070] |  |

## 2. Test results (Video-MME long)

**Table `test_main`** — Video-MME long test results with paired differences (points); uniform, CLIP log-det and uniform-64/128 rows come from Experiment 1 on the same questions. (`tables/test_main.csv`, `.tex`)

| method | n | acc [95% CI] | vs CLIP log-det | vs uniform | Δ log p vs CLIP log-det | reader calls/q | tokens/q |
|---|---|---|---|---|---|---|---|
| Uniform-8 | 900 | 46.6 [43.2, 49.9] | -8.0 [-11.1, -4.4] | -4.2 [-7.2, -1.1] | -0.100 [-0.164, -0.030] | 1 | 1249 |
| Uniform-32 | 900 | 50.8 [47.7, 54.2] | -3.8 [-6.7, -0.9] | – | -0.011 [-0.066, +0.049] | 1 | 4593 |
| CLIP log-det | 900 | 54.6 [51.1, 58.0] | – | +3.8 [+0.9, +6.7] | – | 1 | 4593 |
| A: hypothesis queries | 900 | 53.4 [50.2, 56.8] | -1.1 [-3.6, +1.7] | +2.7 [-0.1, +5.4] | +0.008 [-0.048, +0.064] | 1 | 4593 |
| B: reader-scored second look | 900 | 55.2 [51.7, 58.6] | +0.7 [-1.6, +3.1] | +4.4 [+1.3, +7.4] | +0.025 [-0.013, +0.064] | 42 | 66949 |
| Uniform-64 | 900 | 52.2 [49.1, 55.6] | -2.3 [-5.0, +0.3] | +1.4 [-0.9, +4.0] | -0.028 [-0.091, +0.033] | 1 | 9052 |
| Uniform-128 | 900 | 55.0 [51.9, 58.2] | +0.4 [-2.3, +3.2] | +4.2 [+1.4, +6.9] | -0.007 [-0.064, +0.052] | 1 | 17970 |

![fig1_test_accuracy](figures/fig1_test_accuracy.png)

*Figure `fig1_test_accuracy`* — Test accuracy with 95% video-bootstrap intervals; the number above each new method is its paired difference from CLIP log-det in points. (`figures/fig1_test_accuracy.pdf`, poster: `poster/fig1_test_accuracy.png`)

**Table `test_untouched`** — Test results on videos the midterm never used. (`tables/test_untouched.csv`, `.tex`)

| method | n | acc [95% CI] | vs CLIP log-det |
|---|---|---|---|
| Uniform-32 | 660 | 51.8 [48.0, 55.6] | -5.2 [-8.5, -2.4] |
| CLIP log-det | 660 | 57.0 [53.2, 60.9] | – |
| A: hypothesis queries | 660 | 54.5 [51.1, 58.3] | -2.4 [-5.5, +0.3] |
| B: reader-scored second look | 660 | 56.7 [53.0, 60.8] | -0.3 [-3.0, +2.6] |

![fig2_cost_accuracy](figures/fig2_cost_accuracy.png)

*Figure `fig2_cost_accuracy`* — Accuracy against total reader tokens per question. Method B and A+B include the tokens of their probe reads; uniform-64/128 show what the same compute buys by reading more frames. (`figures/fig2_cost_accuracy.pdf`, poster: `poster/fig2_cost_accuracy.png`)

**Table `test_by_task`** — Test accuracy (%) per task type. (`tables/test_by_task.csv`, `.tex`)

| task | uniform | clip_logdet_b0.25 | A | B | n |
|---|---|---|---|---|---|
| Action Reasoning | 51.7 | 52.8 | 53.3 | 52.2 | 180 |
| Action Recognition | 49.2 | 55.6 | 47.6 | 54.0 | 63 |
| Attribute Perception | 59.3 | 51.9 | 59.3 | 48.1 | 27 |
| Counting Problem | 31.2 | 33.3 | 31.2 | 37.5 | 48 |
| Information Synopsis | 68.7 | 72.4 | 68.1 | 73.0 | 163 |
| OCR Problems | 50.0 | 28.6 | 42.9 | 42.9 | 14 |
| Object Reasoning | 49.2 | 50.8 | 52.1 | 54.6 | 240 |
| Object Recognition | 44.4 | 55.6 | 55.6 | 51.9 | 54 |
| Spatial Perception | 33.3 | 33.3 | 0.0 | 0.0 | 3 |
| Spatial Reasoning | 54.5 | 63.6 | 54.5 | 54.5 | 11 |
| Temporal Perception | 33.3 | 33.3 | 33.3 | 16.7 | 6 |
| Temporal Reasoning | 35.2 | 51.6 | 48.4 | 51.6 | 91 |

## 3. Method A: do per-option hypotheses fix the collapsed option texts?

**Table `hypothesis_distinctness`** — How distinct the four per-option queries are (SigLIP text embeddings; lower cosine = more distinct), and how far apart in the video their best-matching frames are (test questions). (`tables/hypothesis_distinctness.csv`, `.tex`)

| text used as query | mean pairwise cosine | best-frame separation (share of video) |
|---|---|---|
| option with question (midterm) | 0.892 | 0.206 |
| option text only | 0.769 | – |
| reader-written hypotheses (A) | 0.667 | 0.241 |

![fig3_hypothesis_distinctness](figures/fig3_hypothesis_distinctness.png)

*Figure `fig3_hypothesis_distinctness`* — Per question, the mean pairwise cosine between the four per-option query embeddings: the midterm's option texts nearly coincide, reader-written hypotheses are further apart. (`figures/fig3_hypothesis_distinctness.pdf`, poster: `poster/fig3_hypothesis_distinctness.png`)

**Table `hypothesis_examples`** — Example reader-written hypotheses (test questions). (`tables/hypothesis_examples.csv`, `.tex`)

| qid | option | correct | hypothesis |
|---|---|---|---|
| 672-1 | How to do yogo for weight loss. | ✓ | A person performing yoga poses in a gym setting. |
| 672-1 | How to get rid of chocolates. |  | A person is holding a chocolate bar and appears to be breaking it into pieces. |
| 672-1 | How to stretch muscles after exercise. |  | A person demonstrating stretching exercises in a gym setting. |
| 672-1 | How to warmup before exercise. |  | A person is stretching their arms in a gym setting. |
| 672-2 | (b)(d)(a)(c). |  | A person is performing a downward facing dog pose. |
| 672-2 | (d)(b)(c)(a). |  | A person is seated in a chair twist pose. |
| 672-2 | (c)(a)(d)(b). |  | A person is performing the camel pose, with their hands behind their head and legs extended forward. |
| 672-2 | (b)(d)(c)(a). | ✓ | A person is performing a downward facing dog pose. |
| 672-3 | Triangle forward fold. |  | A cat is seen in a relaxed position, possibly lying or sitting, with its body stretched out in a way that rese |
| 672-3 | Seated char squat. | ✓ | A cat is seen sitting in a char squat position. |
| 672-3 | Hip circles. |  | A cat is seen in mid-air, leaping from a hip circle pose. |
| 672-3 | Ragdoll squeeze. |  | A cat is being held in a relaxed, spread-out position. |
| 875-1 | Aisa. |  | The video shows a person walking through a bustling city street lined with modern buildings and busy pedestria |
| 875-1 | Africa. | ✓ | A single frame might show a savanna landscape with acacia trees and a clear blue sky. |
| 875-1 | Europe. |  | A person wearing a red shirt is walking down a cobblestone street lined with old buildings. |
| 875-1 | Antarctica. |  | A snowy landscape with penguins and icebergs. |

## 4. Method B: what the second look does to the reader's belief

**Table `belief_transitions`** — Answer transitions from the first look (uniform-8) to the final 32-frame read. CLIP log-det is shown as the same transition for a method that ignores the first look. (`tables/belief_transitions.csv`, `.tex`)

| method | first look (uniform-8) | final | n |
|---|---|---|---|
| B: reader-scored second look | right | right | 341 |
| B: reader-scored second look | right | wrong | 78 |
| B: reader-scored second look | wrong | right | 156 |
| B: reader-scored second look | wrong | wrong | 325 |
| CLIP log-det | right | right | 345 |
| CLIP log-det | right | wrong | 74 |
| CLIP log-det | wrong | right | 146 |
| CLIP log-det | wrong | wrong | 335 |

Lock-in: among questions where the first look was confidently wrong (p ≥ 0.6), the share whose final answer stayed the same wrong option — B: reader-scored second look: 59% of 193; CLIP log-det: 61% of 193.

![fig4_belief_trajectories](figures/fig4_belief_trajectories.png)

*Figure `fig4_belief_trajectories`* — Each line is a test question: the reader's probability of the correct answer after the 8-frame first look and after the final read (green = rose). (`figures/fig4_belief_trajectories.pdf`, poster: `poster/fig4_belief_trajectories.png`)

**Table `score_validity`** — Spearman correlation, within each question's probed pool, between the answer-free score and the actual change in log p(correct) — split by whether the first look was right. (`tables/score_validity.csv`, `.tex`)

| pool | signal | p0_right | mean | count |
|---|---|---|---|---|
| test_probe_logdet | belief_shift | first look wrong | 0.069 | 481 |
| test_probe_logdet | belief_shift | first look right | -0.046 | 419 |
| test_probe_logdet | entropy_drop | first look wrong | -0.475 | 481 |
| test_probe_logdet | entropy_drop | first look right | 0.841 | 419 |

![fig6_per_option_retrieval](figures/fig6_per_option_retrieval.png)

*Figure `fig6_per_option_retrieval`* — For each option, the five frames that best match its reader-written hypothesis (★ = correct option), and the 32 frames Method A finally selects. (`figures/fig6_per_option_retrieval.pdf`, poster: `poster/fig6_per_option_retrieval.png`)

Case strips (`cases/figures/`): two largest wins and two largest losses of Method B against CLIP log-det: 861-1, 892-2, 817-1, 605-1.

![fig5_dev_sweep](figures/fig5_dev_sweep.png)

*Figure `fig5_dev_sweep`* — Mean log-probability of the correct answer for each dev configuration (orange: Method A, red: Method B, grey: references). (`figures/fig5_dev_sweep.pdf`, poster: `poster/fig5_dev_sweep.png`)
