# Idea 3 Final Execution Plan: Reusable Multimodal Temporal Hierarchy

## 1. Purpose and scope

This plan improves the midterm version of Idea 3 without changing its central
research direction. The method still builds a reusable, query-agnostic temporal
tree once per long video and searches that tree for each question under a fixed
reader budget. The final version should explain why the midterm system failed,
make a small number of targeted changes, and evaluate those changes under the
team's shared protocol.

The final contribution is:

> A reusable multimodal temporal hierarchy with context-aware persistent
> boundaries, combined with a coverage-preserving search policy and evaluated
> with controlled visual and subtitle inputs.

The following are deliberately out of scope:

- Raw-audio modeling or an audio-capable reader.
- Replacing the frozen Qwen2.5-VL reader.
- Training a new selector or boundary model.
- An unrestricted multi-round agent or reader-requested search loop.
- A major rewrite of the current tree JSON format or midterm pipeline.
- Treating subtitles as if they were raw audio.

The feedback about audio-aware inputs will be acknowledged as a limitation. The
experiments will distinguish video-only, subtitle-only, and video-plus-subtitle
conditions, which are the modalities supported by the existing system and
reader protocol.

## 2. Starting point

### 2.1 Midterm tree

The current tree builder samples frames every two seconds, embeds them with
DINOv2-small, groups subtitles into 15-second windows, and embeds the subtitle
windows with MiniLM-L6-v2. Consecutive cosine distances produce visual and
subtitle change signals. These signals are smoothed, independently
standardized, aligned to a common grid, and max-fused. Zero-dimensional
persistent homology over the resulting temporal path signal selects strong
chapter boundaries and weaker section boundaries.

The saved tree contains:

1. One root node covering the video.
2. Chapter nodes defined by high-persistence boundaries.
3. Leaf section nodes defined by a broader boundary set.

Each node stores its time range, hierarchy links, and an extractive subtitle
summary. A video-only ablation uses only the visual change signal and leaves
subtitle summaries empty.

### 2.2 Midterm search and reader

For each question, the search ranks chapters, ranks sections within the chosen
chapters, and selects frames from the highest-ranked sections. The midterm
configuration keeps three chapters, four sections, and eight frames from each
section for a total of 32 frames. The frozen Qwen2.5-VL-7B reader receives the
frames in chronological order.

### 2.3 What the midterm established

The tree builder produced valid and compact hierarchies, and subtitle changes
meaningfully altered their temporal structure. However, none of the tree-search
conditions beat uniform sampling on the 24-video pilot. The two most actionable
failure hypotheses were:

- **Insufficient global coverage:** four selected sections covered only a small
  portion of a long video, hurting synopsis and distributed-evidence questions.
- **Modality mismatch:** subtitle-guided search could select a location because
  the answer was spoken, but the frame-only reader could not access the spoken
  evidence.

The pilot was also too small to distinguish modest differences, and Video-MME
does not provide evidence intervals needed to separate search failures from
reader failures.

## 3. Final research questions

The final experiments should answer three questions in this order.

### RQ1: Does context-aware persistence improve the hierarchy?

Does a sliding-window representation produce more stable and useful temporal
boundaries than the midterm adjacent-embedding change signal?

The primary comparison is the unchanged midterm tree versus the new tree, with
the same search, reader, and input budget. Supporting tree-only measurements are
boundary stability, section-duration distribution, tree size, and sensitivity
to modality and window settings.

### RQ2: Does reserving global coverage fix the tree search's main failure?

Does a fixed mixture of uniformly spaced frames and tree-selected frames
improve performance on questions whose evidence is global or distributed across
distant moments?

The mixture is selected on development data and frozen before test evaluation.
It must always use the same total frame budget as the baselines.

### RQ3: Do subtitles help after the reader is allowed to use them?

Does the multimodal tree improve selection when the reader receives subtitle
text under the same subtitle protocol and token allowance as the corresponding
uniform baseline?

This is tested with video-only, subtitle-only, and video-plus-subtitle inputs.
There is no raw-audio condition.

## 4. Proposed final method

### 4.1 Preserve the midterm method as `adjacent_h0`

The existing implementation must remain runnable without changing its outputs.
Its boundary method will be named `adjacent_h0`. Existing defaults, cached
embeddings, tree schema, and the committed 24-video outputs remain the midterm
reference point.

### 4.2 Add context-aware boundaries as `windowed_h0`

For each modality, form a sliding temporal context around every grid time. If
the aligned modality embeddings are `e_t`, a context vector is

`w_t = concat(e_(t-r), ..., e_t, ..., e_(t+r))`,

using a fixed stride and edge padding. Normalize each `w_t`, then compute the
contextual change signal

`d_t^win = 1 - cos(w_t, w_(t-1))`.

This preserves the current lightweight H0 path-filtration implementation while
making each change score depend on a local trajectory rather than one pair of
adjacent embeddings. Visual and subtitle context signals are independently
smoothed and standardized, aligned to the existing two-second grid, and fused
with the same max rule used at the midterm. The existing H0 persistence,
minimum-spacing, maximum-duration, and tail-merging logic then converts the
signal into chapter and section boundaries.

This is the minimum consistent sliding-window extension. H1 is not computed in
the primary method: the current filtration is a one-dimensional path graph,
which has no cycles and therefore has trivial H1. A meaningful H1 experiment
would require building a sliding-window point cloud and a Vietoris--Rips (or
similar) filtration, changing both the method and its computational profile.
That is a separate optional extension rather than a mislabeled output of the
current path filtration. The report must describe the implemented method as
context-aware H0 persistence over a temporal signal, not claim full point-cloud
persistent homology.

The primary Video-MME experiment preregisters a context radius of 2 grid
observations. Radius 2 is a fixed design choice, not selected using Video-MME
answers. The existing grid, smoothing, persistence quantiles, and duration
constraints remain unchanged.

Generate a small, explicitly configured radius sweep as tree-only diagnostic
outputs from the same cached embeddings. Record the tested radii in the run
configuration; an initial default such as 1/2/3 is operational rather than a
methodological requirement. Their additional cost is small relative to decoding
and encoding a video. Radius 2 remains the preregistered primary result; other
radii are not used to select a better Video-MME reader score.

The frozen CG-Bench validation and LVBench training splits are now available.
The recorded radius sweep supports a development-only sensitivity analysis. This extension
may provide supporting sensitivity evidence and may nominate a setting for a
future experiment, but it does not retroactively change the preregistered
Video-MME radius-2 result.

### 4.3 Preserve the JSON handoff

The node schema remains unchanged. Add only top-level provenance fields such as:

- `boundary_method`
- `context_radius`
- `tree_mode`
- `config_version`

The search code must continue to consume old JSON files that do not contain the
new fields.

### 4.4 Coverage-preserving search

The final selector divides the fixed frame budget into:

- `B_uniform` uniformly spaced overview frames.
- `B_tree = B - B_uniform` tree-selected detail frames.

The development sweep compares a small set of allocations. For a 32-frame
budget, use 0, 8, 16, 24, and 32 uniform frames, with the remainder assigned to
tree search. For a 16-frame budget, use the proportional set 0, 4, 8, 12, and
16. The endpoints reproduce tree-only and uniform-only selection.

Tree frames should still be selected through the existing chapter-to-section
search. The number of selected sections and frames per section must be derived
from `B_tree`, not hard-coded to four sections times eight frames. Merge uniform
and tree frames, remove duplicates, refill deterministically if needed, and sort
all final frames chronologically.

The allocation is tuned once on development data. It is not changed by question
type at test time.

### 4.5 Matched subtitle conditions

Subtitle experiments must use the shared evaluation protocol. In particular,
the tree condition and its baseline receive the same subtitle-selection rule
and maximum subtitle-token allowance.

Required conditions are:

1. Uniform frames, no subtitles.
2. CLIP log-det frames, no subtitles.
3. Midterm tree frames, no subtitles.
4. New tree frames, no subtitles.
5. Subtitle-only, no frames.
6. Uniform frames plus subtitles.
7. New tree and coverage mixture plus subtitles.

For the primary Video-MME result, preregister one shared subtitle protocol before
reader results; use `lmms` unless the team records a different choice first. If
both protocols are later compared on external development data, keep the other
as a secondary ablation. Do not give tree search more subtitle tokens than
uniform sampling.

## 5. Evaluation contract

The shared `Docs/eval_protocol.md` governs evaluation where it differs from the
older planning document.

### 5.1 Data use

- **Primary assignment dataset:** Video-MME long. Use `windowed_h0` radius 2
  exactly as preregistered; do not select settings from its answers.
- **Optional development extension:** CG-Bench validation and LVBench training
  grid, once their frozen video manifests and media are available.
- **Optional external test extension:** CG-Bench 2+ and LVBench evaluation grid,
  only after settings for that extension are frozen on its development splits.
- Run each frozen test configuration once.
- LVBench has no subtitles, so it evaluates the visual tree and search behavior.

If full three-dataset evaluation is infeasible within compute limits, preserve
the split rules and reduce the number of ablations rather than tune on a test
subset. Any reduced evaluation set must be fixed before observing results and
clearly labeled.

### 5.2 Frozen reader and budgets

- Reader: `Qwen/Qwen2.5-VL-7B-Instruct`, bf16, no fine-tuning.
- Candidate frames: one frame per second, decoded once and shared.
- Video-MME budget: 32 frames.
- CG-Bench and LVBench budget: 16 frames unless the team changes the shared
  protocol before running experiments.
- Frames are passed once, in chronological order.
- Prompt, resolution, option scoring, and answer extraction follow the shared
  protocol.

Match the following across every paired comparison:

- Frame count.
- Subtitle protocol and maximum subtitle tokens.
- Reader and prompt.
- Number of reader calls.
- Candidate-frame pool and resolution.
- Model-call and token accounting.

Indexing cost may differ because indexing is part of the proposed method, but it
must be reported rather than hidden.

### 5.3 Metrics

Primary:

- Multiple-choice accuracy.
- Paired accuracy difference against CLIP log-det.
- 95% confidence intervals from 1,000 video-level bootstrap samples, seed 0.

Diagnostic:

- Log probability assigned to the correct option.
- Evidence-moment hit rate where annotations exist.
- For multi-moment questions, fraction of required moments hit and all-moments
  coverage.
- Accuracy and coverage by distance between evidence moments.
- Per-category accuracy.
- Indexing time per video, search time per question, reader calls, tokens, and
  peak memory where available.

Correct-answer log probability is the belief-sensitive measure. Do not use
prediction change alone as evidence that a selected frame helped.

### 5.4 Selector-bias and failure analysis

Use existing outputs to test whether the selector disproportionately chooses:

- Subtitle-dense sections.
- High-motion or frequent-scene-change regions.
- Early or late video positions.
- A narrow temporal portion of each video.
- Evidence from only one of several distant moments.

Report at least one success and one failure for localized evidence, distributed
evidence, and speech-dependent evidence when examples are available. Separate a
search miss from a reader miss using evidence annotations on development data.

## 6. Experiment matrix

Run experiments in stages so that expensive reader evaluation is used only for
viable configurations.

### Stage A1: Preregistered Video-MME tree checks

| Tree | Modalities | Context radius | Purpose |
| --- | --- | ---: | --- |
| Midterm `adjacent_h0` | Video only | 0 | Frozen baseline |
| Midterm `adjacent_h0` | Video + subtitles | 0 | Frozen baseline |
| `windowed_h0` | Video only | Configured sweep except 2 | Tree-only sensitivity |
| `windowed_h0` | Video only | 2 | Preregistered new tree |
| `windowed_h0` | Video + subtitles | Configured sweep except 2 | Tree-only sensitivity |
| `windowed_h0` | Video + subtitles | 2 | Preregistered main tree |

Audit every generated tree and compare structural behavior and indexing cost.
Do not rank configurations using Video-MME answers before the frozen reader
evaluation.

### Stage A2: Optional external development sensitivity

| Tree | Modalities | Context radius | Purpose |
| --- | --- | ---: | --- |
| Midterm `adjacent_h0` | Video only | 0 | Frozen baseline |
| Midterm `adjacent_h0` | Video + subtitles | 0 | Frozen baseline |
| `windowed_h0` | Video only | Configured sweep | Window sweep |
| `windowed_h0` | Video + subtitles | Configured sweep | Main tree sweep |

Run this table only after the frozen CG-Bench/LVBench development manifests are
available. Reject configurations that violate hierarchy invariants, produce
pathological section lengths, or substantially increase indexing cost without
a structural benefit. Treat it as an extension rather than a prerequisite for
the primary Video-MME result.

### Stage B: Search development checks

Using the best valid tree configuration, sweep the uniform/tree allocation.
Measure evidence coverage first. Run the reader only for the small number of
allocations that are not dominated on coverage and cost.

### Stage C: Modality development checks

Compare video-only, subtitle-only, uniform-plus-subtitles, and
tree-plus-subtitles with matched subtitle tokens. Freeze the primary subtitle
protocol and all settings.

### Stage D: One frozen test run

The minimum final test table contains:

- Uniform.
- CLIP log-det.
- Midterm tree.
- New windowed tree with the frozen coverage mixture.
- Uniform plus subtitles where subtitles exist.
- New tree plus subtitles where subtitles exist.

LVBench receives only the applicable video conditions. Report missing subtitle
files rather than dropping their questions.

## 7. Step-by-step execution plan

### Phase 0: Freeze ownership and interfaces

1. **Sanay:** Tag or record the current tree-builder commit as the midterm tree
   baseline.
2. **Sai:** Tag or record the current search/reader commit as the midterm search
   baseline.
3. **Both:** Write a short preregistration containing the research questions,
   development sweeps, primary comparisons, metrics, and test-run rule.
4. **Both:** Freeze the tree JSON contract and shared result schema before
   changing code.

Deliverable: a configuration manifest that can reproduce every named condition.

### Phase 1: Implement and test the new tree

1. **Sanay:** Refactor the tree configuration to expose `boundary_method` while
   preserving all existing defaults.
2. **Sanay:** Implement context-vector construction with radius, stride, and
   deterministic edge handling.
3. **Sanay:** Implement `windowed_h0` contextual cosine-change signals for
   visual and subtitle embeddings.
4. **Sanay:** Reuse the existing smoothing, standardization, max fusion, H0
   persistence, spacing, duration, and hierarchy-building functions.
5. **Sanay:** Add top-level provenance fields without changing node fields.
6. **Sanay:** Add unit tests for context construction, radius-zero equivalence,
   edge handling, deterministic output, schema compatibility, modality
   isolation, and hierarchy invariants.
7. **Sanay:** Add a small synthetic test in which a multi-observation transition
   is clearer to the windowed signal than to a single adjacent comparison.
8. **Sanay:** Update the Colab entry point to generate old and new tree modes
   from cached embeddings and persist outputs to Drive.
9. **Sai:** Confirm the existing search can load new-tree JSON without code
   changes other than ignoring or logging new provenance fields.

Gate: all local unit tests pass without downloading videos or model weights.

### Phase 2: Generate and validate the preregistered Video-MME trees

1. **Sanay:** Record radius 2 and all unchanged tree settings before reader
   results are observed.
2. **Sanay:** Generate two adjacent baselines plus the recorded radius sweep for
   both modes, reusing cached embeddings. Only
   the two radius-2 windowed conditions enter the primary reader comparison.
3. **Sanay:** Audit every tree for complete coverage, non-overlap, parent-child
   consistency, positive intervals, and reasonable leaf durations.
4. **Sanay:** Produce a summary of tree size, duration distribution, boundary
   agreement, indexing time, and subtitle influence.
5. **Sai:** Confirm the same Video-MME questions, frame pool, budgets, reader,
   prompt, and reader-call count are used for old and new trees.

Gate: the radius-2 `windowed_h0` trees are structurally valid and the complete
configuration is frozen. A null or negative downstream result is retained.

### Phase 2B: Optional CG-Bench/LVBench development extension

1. Validate the supplied frozen files: CG development has 63 videos/594
   questions and LVBench development has 67 videos/1,011 questions.
2. Stage their media and create the local-path manifest documented in the
   README.
3. Generate and audit the configured Stage A2 matrix using cached
   embeddings where possible.
4. Compare the recorded radii using development evidence coverage, structural
   stability, and cost.
5. Freeze any extension-specific setting before the separately frozen
   171-video CG-Bench and 24-video LVBench external test runs. Do not
   replace or relabel the preregistered Video-MME radius-2 result.

### Phase 3: Implement coverage-preserving search

1. **Sai:** Parameterize search by total frame budget and `B_uniform`.
2. **Sai:** Allocate the remaining budget across chapters, sections, and frames
   without assuming the midterm 3/4/8 constants.
3. **Sai:** Merge tree and uniform frames, deduplicate, refill
   deterministically, and restore chronological order.
4. **Sai:** Add tests that every condition returns exactly the allowed number of
   unique frames when enough candidates exist.
5. **Sai:** Log selected timestamps, source (`uniform` or `tree`), selected
   chapters and sections, search scores, and search cost.
6. **Sanay:** Provide tree metadata and helper documentation needed to interpret
   selected nodes.

Gate: all allocations, including both endpoints, reproduce their expected
tree-only and uniform-only behavior.

### Phase 4: Implement matched subtitle inputs

1. **Sai:** Implement the shared subtitle-input protocol for selected frames or
   judged chunks, depending on the team-wide frozen choice.
2. **Sai:** Implement subtitle-only, uniform-plus-subtitles, and
   tree-plus-subtitles conditions.
3. **Sai:** Enforce the same subtitle-token cap for paired conditions.
4. **Sai:** Log actual subtitle tokens, reader tokens, and reader calls.
5. **Sanay:** Confirm that video-only trees contain no subtitle summaries and
   that multimodal-tree summaries are only used in named subtitle-search
   conditions.
6. **Both:** Verify that no subtitle information leaks into video-only
   conditions.

Gate: a small shared sample produces valid, budget-matched reader inputs for
every modality condition.

### Phase 5: Freeze primary settings and optionally select extension settings

1. **Sai:** Reproduce one saved Video-MME reader baseline exactly.
2. **Both:** Before new Video-MME reader results, record radius 2, the fixed
   uniform/tree allocation, the `lmms` subtitle protocol (unless another is
   recorded first), and the complete condition list.
3. **Sai:** Run the matched primary Video-MME conditions once and compute
   correct-answer log probability, accuracy, temporal coverage, and cost.
4. **Sanay:** Analyze tree structure and selector bias without changing the
   configuration.
5. **Optional:** When external development data are available, run the radius,
   allocation, and modality sweeps there and freeze extension-specific settings
   before their external test runs.

Gate: no settings change after the test run begins.

### Phase 6: Final test evaluation

1. **Sanay:** Generate or verify final tree indexes for all required test videos
   and record indexing cost and failures.
2. **Sai:** Run the frozen experiment matrix once on each applicable test set.
3. **Sai:** Compute accuracy, correct-answer log probability, paired differences,
   and video-bootstrap intervals.
4. **Sai:** Produce category, distant-event, and evidence-coverage analyses.
5. **Sanay:** Produce boundary and selector-bias diagnostics and identify tree
   construction successes and failures.
6. **Both:** Jointly inspect representative success and failure cases without
   changing the method.

Deliverable: one versioned result directory containing the frozen config,
environment information, raw predictions, selected timestamps, costs, summary
tables, and plot-ready data.

### Phase 7: Poster and report

1. **Sanay:** Write the tree construction, windowed-H0 method, structural
   ablations, tree cost, and tree-specific failure analysis.
2. **Sai:** Write the search policy, subtitle protocol, reader evaluation,
   statistical results, and search/reader failure analysis.
3. **Both:** Write the research questions, overall discussion, limitations, and
   contribution statement.
4. **Both:** Ensure every final claim distinguishes development from test
   evidence and reports null or negative findings.

Preferred result figures:

1. Accuracy or correct-answer log probability versus the uniform/tree budget
   allocation.
2. Midterm tree versus windowed tree, with video-level confidence intervals.
3. Video-only, subtitle-only, uniform-plus-subtitles, and
   tree-plus-subtitles under matched budgets.

If only two figures fit, combine the first two and retain the modality figure.

## 8. Responsibility summary

### Sanay

- Owns tree construction and backward compatibility.
- Implements and tests `windowed_h0`.
- Generates and audits the preregistered Video-MME trees and optional external
  development/test trees.
- Keeps radius 2 frozen for the primary result; analyzes optional radius
  sensitivity when external development data become available.
- Measures indexing cost and tree stability.
- Analyzes boundary behavior and selector bias.
- Writes the tree-method and tree-analysis portions of the final report.

### Sai

- Owns question-dependent search and reader integration.
- Implements the uniform/tree coverage mixture.
- Implements fair subtitle-only and subtitle-enabled reader conditions.
- Maintains frame, token, reader-call, and compute accounting.
- Runs development sweeps and the frozen test evaluation.
- Computes bootstrap intervals, paired comparisons, category results, and
  evidence-coverage metrics.
- Writes the search, reader, and evaluation portions of the final report.

### Joint

- Freeze the preregistration and final configurations.
- Preregister primary Video-MME settings; decide optional extension settings
  only from their development results.
- Verify that comparisons are budget matched.
- Review success and failure cases.
- Produce the final figures, discussion, poster, and contribution statement.
- Document AI assistance and individual contributions.

## 9. Completion criteria

Idea 3 is complete when:

- The midterm pipeline remains reproducible.
- `windowed_h0` is implemented, locally tested, and documented accurately.
- All generated trees pass structural audits.
- Search supports a frozen uniform/tree mixture at both required frame budgets.
- Subtitle conditions have fair baselines and matched token allowances.
- The primary test configurations use the same reader, prompt, frame pool,
  resolution, frame count, and reader-call count.
- Primary Video-MME settings were preregistered and run once; optional external
  test settings were selected only on their development data and run once.
- Results include video-level uncertainty and a paired CLIP log-det comparison.
- Distant-event coverage, correct-answer belief, cost, selector bias, and
  representative failures are analyzed.
- Negative or null results are reported rather than hidden.

Success does not require beating every baseline. A valid final contribution may
show that context-aware tree construction improves particular evidence regimes,
that global coverage is necessary for hierarchical search, or that subtitle
search only helps when the reader receives matched subtitle evidence. The final
claim must follow the observed results rather than be fixed in advance.
