# Experiment 1 — Existing selectors at full scale, and what drives their gains

Auto-generated from `results/`. Numbers are accuracy (%) with 95% intervals from 1,000 video-level bootstrap resamples unless stated.

Video-MME long (test), 900 questions on 300 videos, frozen Qwen2.5-VL-7B reader, 32 frames unless named. Conditions were pre-registered (PREREGISTRATION.md).

## 1. Reproduction of the team's saved runs (protocol rule 5)

**Table `reproduction`** — Agreement with the team's saved Video-MME long runs (same questions). (`tables/reproduction.csv`, `.tex`)

| ours | team | n | argmax agreement % | mean |dp| | acc ours % | acc team % |
|---|---|---|---|---|---|---|
| uniform | uniform | 900 | 97.11 | 0.01 | 50.78 | 51.22 |
| clip_logdet_b0.25 | clip_logdet_b0.25 | 900 | 80.33 | 0.08 | 54.56 | 55.22 |

## 2. Main results

**Table `main`** — Accuracy on Video-MME long with paired differences (points) against our CLIP log-det and uniform; intervals resample videos. (`tables/main.csv`, `.tex`)

| method | n | acc [95% CI] | log p(correct) | vs CLIP log-det | vs uniform | Δ log p vs CLIP log-det | tokens |
|---|---|---|---|---|---|---|---|
| No frames (team run) | 900 | 40.3 [37.2, 43.4] | -1.539 | – | – | – | – |
| Uniform-32 | 900 | 50.8 [47.7, 54.2] | -1.225 | -3.8 [-6.7, -0.9] | – | -0.011 [-0.066, +0.049] | 4593.147 |
| CLIP log-det | 900 | 54.6 [51.1, 58.0] | -1.214 | – | +3.8 [+0.9, +6.7] | – | 4593.147 |
| SigLIP relevance top-k | 900 | 49.4 [46.1, 52.7] | -1.328 | -5.1 [-8.1, -2.0] | -1.3 [-4.4, +1.7] | -0.114 [-0.175, -0.052] | 4593.147 |
| SigLIP log-det | 900 | 54.9 [51.9, 58.0] | -1.184 | +0.3 [-2.2, +2.8] | +4.1 [+1.0, +7.1] | +0.030 [-0.017, +0.075] | 4593.147 |
| Blend + spread (midterm) | 900 | 53.0 [49.8, 56.2] | -1.205 | -1.6 [-3.9, +0.8] | +2.2 [-0.3, +4.8] | +0.009 [-0.041, +0.066] | 4593.147 |
| Option-only variance, stratified | 900 | 53.4 [50.3, 56.4] | -1.224 | -1.1 [-3.8, +2.0] | +2.7 [-0.1, +5.2] | -0.010 [-0.078, +0.056] | 4593.147 |
| CLIP log-det, option-aware | 900 | 57.8 [54.3, 61.1] | -1.147 | +3.2 [+0.7, +5.6] | +7.0 [+3.8, +9.9] | +0.067 [+0.023, +0.114] | 4593.147 |
| Uniform-64 | 900 | 52.2 [49.1, 55.6] | -1.242 | -2.3 [-5.0, +0.3] | +1.4 [-0.9, +4.0] | -0.028 [-0.091, +0.033] | 9052.027 |
| Uniform-128 | 900 | 55.0 [51.9, 58.2] | -1.221 | +0.4 [-2.3, +3.2] | +4.2 [+1.4, +6.9] | -0.007 [-0.064, +0.052] | 17969.787 |

![fig1_forest_vs_logdet](figures/fig1_forest_vs_logdet.png)

*Figure `fig1_forest_vs_logdet`* — Each selector minus CLIP log-det on the same questions: accuracy (left) and log-probability of the correct answer (right). Intervals crossing zero are not significant under the protocol. (`figures/fig1_forest_vs_logdet.pdf`, poster: `poster/fig1_forest_vs_logdet.png`)

**Table `main_untouched`** — Same comparison on the questions whose videos the midterm never used (no possible tuning leakage). (`tables/main_untouched.csv`, `.tex`)

| method | n | acc [95% CI] | vs CLIP log-det |
|---|---|---|---|
| Uniform-32 | 660 | 51.8 [48.0, 55.6] | -5.2 [-8.5, -2.4] |
| CLIP log-det | 660 | 57.0 [53.2, 60.9] | – |
| SigLIP relevance top-k | 660 | 51.2 [47.3, 55.2] | -5.8 [-9.1, -2.9] |
| SigLIP log-det | 660 | 55.6 [51.8, 59.7] | -1.4 [-4.2, +1.7] |
| Blend + spread (midterm) | 660 | 55.2 [51.5, 59.1] | -1.8 [-4.5, +0.9] |
| Option-only variance, stratified | 660 | 55.3 [51.8, 58.6] | -1.7 [-5.2, +1.8] |
| CLIP log-det, option-aware | 660 | 59.1 [55.8, 63.0] | +2.1 [-0.6, +5.2] |
| Uniform-64 | 660 | 54.1 [50.5, 57.7] | -2.9 [-5.9, +0.0] |
| Uniform-128 | 660 | 56.2 [52.4, 59.8] | -0.8 [-3.8, +2.4] |

## 3. Attribution: encoder, option information, set rule, frame count

**Table `attribution`** — Controlled contrasts: each row changes one factor. (`tables/attribution.csv`, `.tex`)

| contrast | a | b | Δ acc [95% CI] | Δ log p [95% CI] | n |
|---|---|---|---|---|---|
| Encoder: SigLIP vs CLIP (same log-det rule) | SigLIP log-det | CLIP log-det | +0.3 [-2.2, +2.8] | +0.030 [-0.017, +0.075] | 900 |
| Option-aware quality in CLIP log-det | CLIP log-det, option-aware | CLIP log-det | +3.2 [+0.7, +5.6] | +0.067 [+0.023, +0.114] | 900 |
| Set rule: log-det vs top-k (SigLIP relevance) | SigLIP log-det | SigLIP relevance top-k | +5.4 [+2.4, +8.6] | +0.144 [+0.083, +0.205] | 900 |
| Midterm spread fix vs top-k | Blend + spread (midterm) | SigLIP relevance top-k | +3.6 [+0.6, +6.6] | +0.123 [+0.063, +0.190] | 900 |
| Option-only stratified variance vs uniform | Option-only variance, stratified | Uniform-32 | +2.7 [-0.1, +5.2] | +0.000 [-0.055, +0.054] | 900 |
| Log-det (CLIP) vs uniform | CLIP log-det | Uniform-32 | +3.8 [+0.9, +6.7] | +0.011 [-0.049, +0.066] | 900 |
| 64 vs 32 uniform frames | Uniform-64 | Uniform-32 | +1.4 [-0.9, +4.0] | -0.018 [-0.064, +0.033] | 900 |
| 128 vs 32 uniform frames | Uniform-128 | Uniform-32 | +4.2 [+1.4, +6.9] | +0.004 [-0.044, +0.057] | 900 |

![fig2_attribution](figures/fig2_attribution.png)

*Figure `fig2_attribution`* — Each contrast changes a single factor (encoder, option information, selection rule, or number of frames) and reports the paired accuracy difference. (`figures/fig2_attribution.pdf`, poster: `poster/fig2_attribution.png`)

## 4. Where each selector helps or hurts (task types)

**Table `acc_by_task`** — Accuracy (%) per Video-MME task type. (`tables/acc_by_task.csv`, `.tex`)

| task | uniform | clip_logdet_b0.25 | siglip_relevance_topk | siglip_logdet_b0.25 | blend_a0.75+spread | seg_varz_optonly | clip_logdet_optaware | uniform_64 | uniform_128 | n |
|---|---|---|---|---|---|---|---|---|---|---|
| Action Reasoning | 51.7 | 52.8 | 46.7 | 54.4 | 50.6 | 50.6 | 58.3 | 52.2 | 53.3 | 180 |
| Action Recognition | 49.2 | 55.6 | 52.4 | 58.7 | 54.0 | 52.4 | 55.6 | 49.2 | 49.2 | 63 |
| Attribute Perception | 59.3 | 51.9 | 63.0 | 51.9 | 59.3 | 48.1 | 55.6 | 51.9 | 55.6 | 27 |
| Counting Problem | 31.2 | 33.3 | 35.4 | 35.4 | 27.1 | 33.3 | 37.5 | 31.2 | 33.3 | 48 |
| Information Synopsis | 68.7 | 72.4 | 62.0 | 71.8 | 74.2 | 72.4 | 74.2 | 67.5 | 73.6 | 163 |
| OCR Problems | 50.0 | 28.6 | 35.7 | 50.0 | 64.3 | 50.0 | 57.1 | 50.0 | 42.9 | 14 |
| Object Reasoning | 49.2 | 50.8 | 50.8 | 50.8 | 50.4 | 51.2 | 54.6 | 51.7 | 54.2 | 240 |
| Object Recognition | 44.4 | 55.6 | 40.7 | 48.1 | 50.0 | 44.4 | 61.1 | 48.1 | 55.6 | 54 |
| Spatial Perception | 33.3 | 33.3 | 0.0 | 33.3 | 0.0 | 33.3 | 0.0 | 33.3 | 33.3 | 3 |
| Spatial Reasoning | 54.5 | 63.6 | 54.5 | 45.5 | 45.5 | 54.5 | 54.5 | 54.5 | 54.5 | 11 |
| Temporal Perception | 33.3 | 33.3 | 50.0 | 16.7 | 33.3 | 50.0 | 33.3 | 33.3 | 33.3 | 6 |
| Temporal Reasoning | 35.2 | 51.6 | 38.5 | 53.8 | 41.8 | 50.5 | 50.5 | 44.0 | 46.2 | 91 |

![fig3_task_heatmap](figures/fig3_task_heatmap.png)

*Figure `fig3_task_heatmap`* — Accuracy difference against CLIP log-det per task type (blue = better). Small tasks have wide uncertainty; n is shown per row. (`figures/fig3_task_heatmap.pdf`, poster: `poster/fig3_task_heatmap.png`)

## 5. Selection geometry: how spread out, bursty and redundant each selector is

**Table `geometry`** — Mean selection geometry per method: share of 32 equal segments covered, most frames in any 60 s window, span, mean pairwise CLIP similarity, and overlap with CLIP log-det's frames. (`tables/geometry.csv`, `.tex`)

| condition | coverage | burst60 | span_frac | redundancy | overlap_ref | accuracy % |
|---|---|---|---|---|---|---|
| Uniform-32 | 0.987 | 1.120 | 1.000 | 0.641 | 0.016 | 50.778 |
| CLIP log-det | 0.556 | 5.416 | 0.951 | 0.587 | 1.000 | 54.556 |
| SigLIP relevance top-k | 0.284 | 11.971 | 0.744 | 0.726 | 0.098 | 49.444 |
| SigLIP log-det | 0.556 | 5.477 | 0.948 | 0.590 | 0.132 | 54.889 |
| Blend + spread (midterm) | 0.789 | 2.046 | 0.957 | 0.670 | 0.060 | 53.000 |
| Option-only variance, stratified | 0.952 | 2.018 | 0.973 | 0.621 | 0.021 | 53.444 |
| CLIP log-det, option-aware | 0.542 | 5.766 | 0.954 | 0.575 | 0.573 | 57.778 |
| Uniform-64 | 1.000 | 2.123 | 1.000 | 0.646 | 0.016 | 52.222 |
| Uniform-128 | 1.000 | 3.717 | 1.000 | 0.649 | 0.014 | 55.000 |

![fig4_geometry_vs_accuracy](figures/fig4_geometry_vs_accuracy.png)

*Figure `fig4_geometry_vs_accuracy`* — Each point is a method: accuracy against how much of the video its frames cover (left) and how redundant they are (right). (`figures/fig4_geometry_vs_accuracy.pdf`, poster: `poster/fig4_geometry_vs_accuracy.png`)

## 6. What predicts whether a selector beats CLIP log-det on a question

**Table `win_predictors`** — OLS of Δ log p(correct) (selector − CLIP log-det), pooled over the five selectors, standardised predictors, condition fixed effects, errors clustered by video. (`tables/win_predictors.csv`, `.tex`)

| predictor | coef | lo | hi | p |
|---|---|---|---|---|
| const | -0.0481 | -0.1312 | 0.0350 | 0.2569 |
| d_coverage | 0.0833 | -0.0211 | 0.1878 | 0.1179 |
| d_burst60 | -0.0181 | -0.0840 | 0.0477 | 0.5894 |
| d_redundancy | -0.0258 | -0.0684 | 0.0168 | 0.2347 |
| blind_correct | 0.0107 | -0.0239 | 0.0453 | 0.5440 |
| option_spread | 0.0025 | -0.0398 | 0.0449 | 0.9069 |
| reasoning | -0.0516 | -0.1093 | 0.0061 | 0.0794 |
| synopsis | -0.0411 | -0.0918 | 0.0095 | 0.1116 |
| clip_logdet_optaware | 0.1232 | -0.0043 | 0.2508 | 0.0582 |
| seg_varz_optonly | -0.0903 | -0.1870 | 0.0064 | 0.0673 |
| siglip_logdet_b0.25 | 0.0859 | -0.0217 | 0.1935 | 0.1178 |
| siglip_relevance_topk | 0.1025 | -0.0827 | 0.2877 | 0.2781 |

![fig5_win_predictors](figures/fig5_win_predictors.png)

*Figure `fig5_win_predictors`* — Standardised regression coefficients: which question and selection properties predict a selector doing better than CLIP log-det on a question. (`figures/fig5_win_predictors.pdf`, poster: `poster/fig5_win_predictors.png`)

**Table `subgroups`** — Paired accuracy difference against CLIP log-det by option-text spread tertile (1 − mean pairwise SigLIP cosine of the option-only texts) and by whether the no-frames reader already answers the question. (`tables/subgroups.csv`, `.tex`)

| method | split | group | n | Δ acc vs CLIP log-det |
|---|---|---|---|---|
| SigLIP relevance top-k | option spread | low | 300 | -2.3 [-7.2, +2.1] |
| SigLIP relevance top-k | option spread | mid | 300 | -7.3 [-12.6, -2.1] |
| SigLIP relevance top-k | option spread | high | 300 | -5.7 [-11.0, -0.7] |
| SigLIP relevance top-k | answerable w/o frames | yes | 363 | -4.4 [-8.7, +0.0] |
| SigLIP relevance top-k | answerable w/o frames | no | 537 | -5.6 [-9.4, -1.9] |
| SigLIP log-det | option spread | low | 300 | +2.3 [-2.6, +6.9] |
| SigLIP log-det | option spread | mid | 300 | -1.3 [-5.4, +3.0] |
| SigLIP log-det | option spread | high | 300 | +0.0 [-4.1, +3.9] |
| SigLIP log-det | answerable w/o frames | yes | 363 | +1.4 [-2.5, +5.2] |
| SigLIP log-det | answerable w/o frames | no | 537 | -0.4 [-3.6, +2.7] |
| Blend + spread (midterm) | option spread | low | 300 | -3.0 [-7.7, +1.7] |
| Blend + spread (midterm) | option spread | mid | 300 | +0.3 [-3.4, +4.6] |
| Blend + spread (midterm) | option spread | high | 300 | -2.0 [-6.1, +2.3] |
| Blend + spread (midterm) | answerable w/o frames | yes | 363 | -1.7 [-5.2, +1.9] |
| Blend + spread (midterm) | answerable w/o frames | no | 537 | -1.5 [-4.9, +2.0] |
| Option-only variance, stratified | option spread | low | 300 | -1.3 [-6.1, +3.6] |
| Option-only variance, stratified | option spread | mid | 300 | -2.0 [-7.1, +3.3] |
| Option-only variance, stratified | option spread | high | 300 | +0.0 [-5.3, +4.8] |
| Option-only variance, stratified | answerable w/o frames | yes | 363 | -0.6 [-4.7, +3.7] |
| Option-only variance, stratified | answerable w/o frames | no | 537 | -1.5 [-5.5, +2.4] |
| CLIP log-det, option-aware | option spread | low | 300 | +4.7 [+0.7, +8.4] |
| CLIP log-det, option-aware | option spread | mid | 300 | +1.7 [-2.5, +5.4] |
| CLIP log-det, option-aware | option spread | high | 300 | +3.3 [-1.0, +7.8] |
| CLIP log-det, option-aware | answerable w/o frames | yes | 363 | +0.8 [-3.0, +4.6] |
| CLIP log-det, option-aware | answerable w/o frames | no | 537 | +4.8 [+1.7, +8.2] |

![fig6_accuracy_vs_tokens](figures/fig6_accuracy_vs_tokens.png)

*Figure `fig6_accuracy_vs_tokens`* — Accuracy against reader tokens: 32 selected frames compared with reading 64 or 128 uniform frames. (`figures/fig6_accuracy_vs_tokens.pdf`, poster: `poster/fig6_accuracy_vs_tokens.png`)

![fig7_frame_timelines](figures/fig7_frame_timelines.png)

*Figure `fig7_frame_timelines`* — Where each method's 32 frames fall in three videos on which the methods disagree most; right: correct/incorrect and p(correct). (`figures/fig7_frame_timelines.pdf`, poster: `poster/fig7_frame_timelines.png`)

Case strips (`cases/figures/`): two largest wins and two largest losses of **CLIP log-det, option-aware** against CLIP log-det: 601-2, 867-3, 878-1, 781-1.
