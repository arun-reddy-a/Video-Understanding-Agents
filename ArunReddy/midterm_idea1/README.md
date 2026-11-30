# Idea 1 midterm: Discriminative (contrastive) evidence selection

Midterm baseline and analysis for Research Idea 1. A frozen reader (Qwen2.5-VL-3B) answers
Video-MME long-split questions from k frames chosen out of a 1 fps pool by a frozen SigLIP selector.
The baseline is the proposal's method: rank frames by α·z(question relevance) + (1−α)·z(variance of
frame–option similarity across the four options), with α tuned on dev videos only.

## Data
- Video-MME long split, team dev/test split (100 dev / 200 test videos per duration, seed 777).
- **Dev:** the 20 dev videos from Assignment 2 (60 questions). Used only to pick α.
- **Test:** 40 test videos (120 questions), round-robin over the 6 domains (`meta/videos.json`).
- Frames: 1 fps, long side 448 px (`prep.py`). No subtitles, no audio.

## Models (all frozen)
- **Reader:** Qwen2.5-VL-3B-Instruct, fp16, SDPA. The 7B does not fit a 16 GB V100 in fp16.
  Frames are given as images in time order, each preceded by its timestamp. The answer is read from
  the next-token logits over A–D, giving p(o | S, q) in one forward pass.
- **Selector encoder:** SigLIP so400m-patch14-384. Primary option text is
  `"Answer: {o}. Question: {q}"`. SigLIP reads 64 tokens, and 1.7% of texts exceed it with either order.
  jina-clip-v2 (Assignment 2) was dropped: at 512 px it embeds ~19 frames/s on the V100.

## Methods (`select_frames.py`)
| name | score |
|---|---|
| uniform | evenly spaced |
| relevance | cos(frame, question) |
| mean_opt / max_opt | mean / max of cos(frame, question+option) |
| per_option | round-robin best frame per option |
| var_raw | Var over options of cos(frame, question+option), as in the proposal |
| var_centred | the same after removing each option's mean over the video (Assignment 2) |
| var_z | the same after z-scoring each option over the video (debiased contrast) |
| margin | gap between the two best-matching options |
| blend_a{α} | α·z(relevance) + (1−α)·z(var_raw): **the baseline** |
| oracle | uniform-8 + the 8 probed frames with the largest evidence value (uses the answer; analysis only) |
| u8+* | two-step pilot: read uniform-8, then add 8 frames (≥4 s apart) by relevance, by var_z, or by the contrast between the reader's current top-2 options (raw or z-scored) |

## Evidence-value probe (`run.py probe`)
For each probe question, S0 = uniform-8. Candidates are the top-8 frames by relevance, var_raw, and var_z,
plus random frames (32 total). For each candidate f,
e(f) = m(S0 ∪ {f}) − m(S0), with m(S) = log p(o*|S,q) − max_{o≠o*} log p(o|S,q).

## Run
```bash
python prep.py && python embed.py   # frames + SigLIP embeddings
bash pipeline.sh                     # all reader experiments, resumable
python analyze.py && python examples.py
```
Outputs: `results/eval.csv`, `results/probe.csv`, `results/tables/`, `results/figures/`, `results/summary.md`.

## Reader speed on a V100
Qwen2.5-VL's vision SDPA builds a dense block mask, which forces the slow kernel on a V100. `reader.py`
patches it to attend within each window without a mask; the outputs are identical (max |Δp| = 0), and
it runs ~2× faster. Each frame is also encoded on its own and cached, since frames recur across methods.
