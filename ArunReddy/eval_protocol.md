# Long-Video QA Evaluation Protocol

As of 24 Nov 2026. One protocol for the whole team, so that poster numbers are comparable.

## Purpose

Every number on the poster comes from one frozen reader, one prompt, one scoring rule and fixed frame budgets, so that
only the frame (or subtitle) selection differs between rows. Video-MME alone is not enough: it may have a ceiling (judge
rerank gained +5 on CG-Bench but lost 1.2 on Video-MME), so each method is reported on three test sets.

## Datasets and splits

| Set | Role | Videos | Questions | Why it is on the panel |
| --- | --- | --- | --- | --- |
| Video-MME, long split | Test | 300 | 900 | Standard benchmark; 30–60 min videos with subtitles |
| CG-Bench 2+ | Test | 172 | 1,738 | Questions whose evidence sits in 2 or more moments |
| LVBench eval grid | Test | 25 | 363 | Hour-long videos, no subtitles |
| CG-Bench validation | Dev | 63 | 594 | Tuning, model selection, ablations |
| LVBench training grid | Dev | 79 | 1,011 | Second dev set: checks that a choice transfers |
| MINERVA, other CG-Bench | Training only | — | — | Never reported |

- Tuning, checkpoint choice, oracles and headroom checks are allowed on dev sets only.
- Test sets get each fixed method once. Nothing is chosen by its test score.
- The CG-Bench validation split is fixed by video (answer_rl's frozen split), so no video is in both training and
  validation.

## Reader and input

The reader is frozen Qwen2.5-VL-7B-Instruct. A method changes only which frames (and which subtitle text) the reader
sees.

| Setting | Value |
| --- | --- |
| Reader | `Qwen/Qwen2.5-VL-7B-Instruct`, bf16, no fine-tuning |
| Candidate frames | 1 frame per second, decoded once per video and shared by all methods |
| Frame budget | 32 frames on Video-MME; 16 on CG-Bench and LVBench (the selector work's budget) |
| Frame order | Always chronological, passed as one video; never extra images after it |
| Resolution | lmms-eval's Qwen2.5-VL pixel limits (`experiments/evidential/lmms_protocol/qwen_video_frames.py`), the same for every method |
| Subtitles, "lmms" | lmms-eval's Video-MME protocol: the subtitle lines at the chosen frames' times |
| Subtitles, "judged" | 30 s chunks scored by the reader (text Yes/No), best first until 500 tokens, in time order |
| Answer | Argmax over the option letters' next-token log-probabilities (no generation, no parsing failures) |

Prompt (`closed_loop.answer_inputs`):

```
system: You are a helpful assistant.
user:   <video>
        Select the best answer to the following multiple-choice question based on the video and the subtitles. Respond with only the letter (A, B, C, or D) of the correct option.
        <question>
        <options, one per line>
        Answer with the option's letter from the given choices directly.
```

The letter list in the prompt follows each question's own options (CG-Bench and LVBench can have more than four).
Subtitle conditions put `This video's subtitles are listed below:` and the text before the question. Video-MME videos
without a subtitle file (8 of 300) get no text in subtitle conditions.

## Baselines

Every method's row sits beside these, run with the same reader, budget and questions.

| Baseline | Frames | Reference score |
| --- | --- | --- |
| Uniform | Evenly spaced frames (lmms-eval's sampler) | Video-MME long 51.2 |
| CLIP log-det | Greedy log-det (DPP MAP) over CLIP-L/14 frame features, relevance exp(0.25 · z(question–frame cosine)) | Video-MME long 55.2 |
| Uniform + lmms subtitles | Uniform frames plus lmms-eval's subtitle lines | Video-MME long 54.0 |
| Blind | No frames, question and options only | What is answerable from text alone |
| Oracle (dev only) | Frames inside the annotated evidence moments | Headroom; never on a test set |

CLIP features: `openai/clip-vit-large-patch14`, unit-normalised, cosine with the question text.

## Metrics and statistics

The headline is accuracy with a 95% interval that resamples whole videos, plus a paired difference against CLIP log-det.

- **Accuracy:** share of questions where the argmax letter is correct.
- **Log p of the correct letter:** reported for paired comparisons; less noisy than accuracy.
- **Paired difference:** per question, method minus baseline, on the same questions.
- **Interval:** 1,000 bootstrap resamples of videos (not questions), seed 0, 2.5th–97.5th percentiles of the mean
  (`experiments/evidential/summarize_videomme.py: video_bootstrap`). Questions on one video are correlated, so a
  question-level bootstrap is too narrow.
- **Significance:** a difference counts only if its interval excludes zero.
- **Selection quality (dev sets with moment labels):** share of annotated moments with at least one picked frame inside.
- **Per-category accuracy:** Video-MME task types and CG-Bench sub-categories, to show where a method helps.

## Rules

1. Write down the method, its settings and the comparisons before the test run (pre-registration).
2. Run each fixed method once per test set. Do not re-run with a new setting after seeing a test score.
3. No tuning, early stopping, oracle labels or checkpoint choice on any test set.
4. Check for training overlap: Video-MME videos appear in some public training sets, so name the training data of any
   learned selector.
5. Before a full run, reproduce one saved baseline exactly (for example, uniform reproduces the October Video-MME run on
   900 of 900 questions).
6. Report negative and null results with the same table and intervals as wins.

## Poster checklist

Each results table: one row per method, one column per test set, accuracy with its video-bootstrap interval.

| Method | Frames | Subtitles | Video-MME long (900) | CG-Bench 2+ (1,738) | LVBench eval (363) |
| --- | --- | --- | --- | --- | --- |
| Uniform | 32 / 16 | none | 51.2 | | |
| CLIP log-det | 32 / 16 | none | 55.2 | | |
| Your method | 32 / 16 | none | | | |
| Your method − CLIP log-det | | | paired diff [95% CI] | | |

- [ ] Reader, budget and prompt match "Reader and input".
- [ ] Frames are chronological.
- [ ] Same questions as the baselines; any dropped questions are listed.
- [ ] Intervals resample videos; the paired difference against CLIP log-det is shown.
- [ ] Subtitle rows say which protocol (lmms or judged) and keep the frame budget equal.
- [ ] Dev-set results are labelled dev; test numbers come from a single pre-registered run.
- [ ] Training data of any learned component is named.

Open question: should CG-Bench and LVBench move to 32 frames to match Video-MME on the poster? Today they use 16.
