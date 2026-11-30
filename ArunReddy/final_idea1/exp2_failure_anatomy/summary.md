# Experiment 2 — Where is accuracy lost? Reader-grounded failure anatomy

Auto-generated from `results/`. Numbers are accuracy (%) with 95% intervals from 1,000 video-level bootstrap resamples unless stated.

Video-MME **medium** set A (dev; not a test set), 400 questions on 134 videos, frozen Qwen2.5-VL-7B. Probe: uniform-8 base plus each candidate frame (every 6 s) as a duplicated pair. e(f) = gain in the correct answer's log-probability margin (uses the answer; analysis only). Thresholds: decisive frame e ≥ 0.5, moments split by > 30 s, synergy ≥ 0.5 nats.

## 1. Where accuracy is lost

**Table `outcomes`** — Share of questions (%) in each outcome: answered with no frames; else answered by uniform-32; else fixed by some oracle frame set (selection-limited); else no frame set we tried fixes it (reader-limited). (`tables/outcomes.csv`, `.tex`)

| Video-MME category | Answerable without frames | Solved by uniform-32 | Selection-limited (oracle frames fix it) | Reader-limited (no frame set fixes it) | n |
|---|---|---|---|---|---|
| Perception | 39.9 | 30.3 | 20.7 | 9.1 | 198 |
| Reasoning | 40.2 | 23.2 | 15.2 | 21.3 | 164 |
| Synopsis | 63.2 | 15.8 | 13.2 | 7.9 | 38 |
| All | 42.2 | 26.0 | 17.8 | 14.0 | 400 |

**Table `outcomes_by_task`** — Outcome shares (%) per task type. (`tables/outcomes_by_task.csv`, `.tex`)

| task | Answerable without frames | Solved by uniform-32 | Selection-limited (oracle frames fix it) | Reader-limited (no frame set fixes it) | n |
|---|---|---|---|---|---|
| Action Reasoning | 30.8 | 26.9 | 7.7 | 34.6 | 26 |
| Action Recognition | 42.6 | 27.8 | 20.4 | 9.3 | 54 |
| Attribute Perception | 46.2 | 30.8 | 15.4 | 7.7 | 26 |
| Counting Problem | 40.4 | 19.1 | 14.9 | 25.5 | 47 |
| Information Synopsis | 63.2 | 15.8 | 13.2 | 7.9 | 38 |
| OCR Problems | 34.3 | 25.7 | 31.4 | 8.6 | 35 |
| Object Reasoning | 48.1 | 24.1 | 14.8 | 13.0 | 54 |
| Object Recognition | 36.5 | 34.9 | 22.2 | 6.3 | 63 |
| Spatial Perception | 33.3 | 33.3 | 0.0 | 33.3 | 6 |
| Spatial Reasoning | 42.9 | 42.9 | 14.3 | 0.0 | 7 |
| Temporal Perception | 50.0 | 28.6 | 7.1 | 14.3 | 14 |
| Temporal Reasoning | 33.3 | 20.0 | 23.3 | 23.3 | 30 |

![fig1_where_accuracy_is_lost](figures/fig1_where_accuracy_is_lost.png)

*Figure `fig1_where_accuracy_is_lost`* — Each question is assigned to the first outcome that applies. Green is the headroom a better selector can recover; red is lost even with the frames the reader itself finds most helpful. (`figures/fig1_where_accuracy_is_lost.pdf`, poster: `poster/fig1_where_accuracy_is_lost.png`)

**Table `evidence_structure`** — Evidence structure (%) per outcome: no single frame raises the margin by ≥ 0.5; one moment; several moments > 30 s apart; or a pair of frames that helps more together than apart (≥ 0.5 nats). (`tables/evidence_structure.csv`, `.tex`)

| outcome | No decisive frame | Single moment | Multiple moments | Compositional (pair synergy) | n |
|---|---|---|---|---|---|
| Answerable without frames | 13.0 | 13.0 | 68.0 | 5.9 | 169 |
| Solved by uniform-32 | 7.7 | 15.4 | 68.3 | 8.7 | 104 |
| Selection-limited (oracle frames fix it) | 7.0 | 18.3 | 64.8 | 9.9 | 71 |
| Reader-limited (no frame set fixes it) | 21.4 | 23.2 | 50.0 | 5.4 | 56 |

## 2. Controlled frame sets: how much do the right frames, context, distractors and order matter?

**Table `interventions`** — Accuracy for each controlled frame set (oracle = frames with the largest e(f)). (`tables/interventions.csv`, `.tex`)

| frame set | frames | acc [95% CI] | mean p(correct) |
|---|---|---|---|
| No frames | 0 | 42.2 [37.7, 47.2] | 0.354 |
| Uniform-8 | 8 | 53.8 [48.8, 58.3] | 0.481 |
| Uniform-32 | 32 | 60.2 [55.5, 64.9] | 0.551 |
| Uniform-32, time-reversed | 32 | 57.5 [52.5, 62.0] | 0.517 |
| CLIP log-det-32 | 32 | 65.0 [60.4, 69.1] | 0.593 |
| Oracle top-2 alone | 2 | 72.0 [68.0, 75.9] | 0.638 |
| Oracle top-4 alone | 4 | 73.8 [69.4, 78.0] | 0.660 |
| Oracle top-8 alone | 8 | 74.5 [70.4, 78.1] | 0.670 |
| Oracle-8 + uniform-24 context | 32 | 73.5 [69.4, 77.3] | 0.662 |
| Oracle-4 + 4 low-value | 8 | 71.0 [66.5, 74.9] | 0.633 |
| Oracle-4 + 12 low-value | 16 | 66.5 [62.2, 70.6] | 0.597 |
| Oracle-4 + 28 low-value | 32 | 62.0 [57.5, 66.3] | 0.565 |

![fig2_dose_response](figures/fig2_dose_response.png)

*Figure `fig2_dose_response`* — Left: a few reader-chosen frames against uniform frames and against the same frames with uniform context. Middle: accuracy as low-value frames are added to the four best frames. Right: effect of reversing frame order. (`figures/fig2_dose_response.pdf`, poster: `poster/fig2_dose_response.png`)

## 3. Which signals find the frames the reader needs?

**Table `signal_audit`** — How well each per-frame signal ranks frames by their measured value e(f), averaged over questions. (`tables/signal_audit.csv`, `.tex`)

| signal | Spearman with e(f) | AUROC, top-5% frames | top-8 contains a decisive frame (%) |
|---|---|---|---|
| CLIP question relevance | +0.009 [-0.013, +0.031] | 0.572 [0.552, 0.592] | 58.0 [52.2, 63.5] |
| SigLIP question relevance | +0.025 [+0.003, +0.047] | 0.593 [0.573, 0.613] | 57.8 [53.0, 62.4] |
| SigLIP option variance (midterm) | +0.060 [+0.037, +0.081] | 0.592 [0.574, 0.610] | 59.0 [53.8, 64.0] |
| SigLIP option-only z-variance | -0.014 [-0.031, +0.005] | 0.594 [0.573, 0.616] | 57.8 [53.0, 62.5] |
| Reader entropy drop (no answer) | +0.107 [+0.032, +0.179] | 0.679 [0.640, 0.716] | 66.5 [61.9, 71.0] |
| Reader belief shift c(f) (no answer) | +0.006 [-0.039, +0.050] | 0.868 [0.849, 0.886] | 80.2 [75.9, 84.1] |
| Random | +0.003 [-0.008, +0.015] | 0.514 [0.499, 0.527] | 52.8 [47.5, 58.0] |

![fig3_signal_audit](figures/fig3_signal_audit.png)

*Figure `fig3_signal_audit`* — Blue: frozen-embedding scores; red: signals computed from the reader's response without the answer. Higher is better; dashed line = chance AUROC. (`figures/fig3_signal_audit.pdf`, poster: `poster/fig3_signal_audit.png`)

## 4. Does the answer-free belief-shift signal reinforce a wrong first impression?

**Table `confirmation_bias`** — For the 8 frames with the largest belief shift: mean change in log p(correct) and in log p(leading wrong option), share that raise p(correct), and their mean e(f) compared with the 8 best (oracle) and 8 random candidates. (`tables/confirmation_bias.csv`, `.tex`)

| group | n | d_logp_correct | d_logp_lead_wrong | raise_correct | top8_e | oracle8_e | random8_e |
|---|---|---|---|---|---|---|---|
| initially right | 215 | -0.103 | -0.539 | 0.547 | 0.213 | 1.135 | -0.006 |
| initially wrong, confident (p ≥ 0.6) | 62 | 0.327 | -0.570 | 0.595 | 0.788 | 1.646 | 0.161 |
| initially wrong, unsure | 123 | -0.077 | -0.438 | 0.472 | 0.026 | 0.934 | -0.005 |

![fig4_confirmation_bias](figures/fig4_confirmation_bias.png)

*Figure `fig4_confirmation_bias`* — Frames chosen by the answer-free belief-shift signal, split by whether the reader's 8-frame answer was right: do they move it toward the correct answer or further toward its wrong favourite? (`figures/fig4_confirmation_bias.pdf`, poster: `poster/fig4_confirmation_bias.png`)

## 5. Evidence moments, selector coverage and frame synergy

**Table `moment_hits`** — Share of reader-defined evidence moments that contain at least one selected frame, and for questions with two or more moments, the share where every moment is hit. (`tables/moment_hits.csv`, `.tex`)

| selector | n | share_hit | all moments hit (≥2 moments) |
|---|---|---|---|
| uniform_8 | 353 | 0.493 | 0.163 |
| uniform_32 | 353 | 0.905 | 0.689 |
| clip_logdet_32 | 353 | 0.813 | 0.484 |
| clip_topk_32 | 353 | 0.628 | 0.258 |
| siglip_topk_32 | 353 | 0.586 | 0.208 |

![fig5_moment_hits](figures/fig5_moment_hits.png)

*Figure `fig5_moment_hits`* — Evidence moments are found from the reader's own frame values, so no human annotation is needed. (`figures/fig5_moment_hits.pdf`, poster: `poster/fig5_moment_hits.png`)

Pair synergy: 7.2% of questions have a pair among their top-6 frames whose joint gain exceeds the sum of single gains by ≥ 0.5 nats (median max synergy -0.12).

![fig6_synergy](figures/fig6_synergy.png)

*Figure `fig6_synergy`* — Distribution of the largest pair synergy per question, by Video-MME category; right of the dashed line = evidence that needs two frames together. (`figures/fig6_synergy.pdf`, poster: `poster/fig6_synergy.png`)

![fig7_evidence_maps](figures/fig7_evidence_maps.png)

*Figure `fig7_evidence_maps`* — Measured frame value e(f) over each video (blue), evidence moments (green), and where uniform-32 samples (grey ticks). (`figures/fig7_evidence_maps.pdf`, poster: `poster/fig7_evidence_maps.png`)
