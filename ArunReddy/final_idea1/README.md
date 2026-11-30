# Idea 1 — final-project experiments

Three experiments on long-video QA frame selection, run on Modal (one H100 each) under the team protocol
(`../eval_protocol.md`). Design and fixed settings: [PREREGISTRATION.md](PREREGISTRATION.md).

| Experiment | Question | Data |
|---|---|---|
| [exp1_selectors_at_scale](exp1_selectors_at_scale/) | Do the midterm fixes hold at scale, and what drives selector gains (encoder, option text, set rule)? | Video-MME long (test) |
| [exp2_failure_anatomy](exp2_failure_anatomy/) | Where is accuracy lost, what does evidence look like, which signals find it? | Video-MME medium A (dev) |
| [exp3_new_methods](exp3_new_methods/) | New training-free selectors: hypothesis queries (A), reader-scored second look (B), A+B | medium B (dev) → long (test) |

Each experiment folder holds `run.py` (GPU), `analyze.py` (CPU), and after a run: `summary.md`,
`report_data.json`, `figures/` (PDF + PNG), `poster/` (poster-size PNGs), `tables/` (LaTeX + CSV),
`cases/` (frame strips) and `results/` (per-question JSONL).

## Running
```
cd ArunReddy/final_idea1
modal deploy modal_app.py
modal run modal_app.py::setup             # model weights + question metadata into the Volume
modal run modal_app.py::smoke --exp 1     # smoke test (also 2, 3)
modal run modal_app.py::launch --params '{"2": {"stride": 3}, "3": {"C": 48, "n_dev_B": 300}}'
modal run modal_app.py::status            # progress of every stage
modal volume get idea1-final /runs ./     # fetch results
```
Shared code is in `common/`: the protocol reader (`reader.py`, prompts and frame sizing copied from the team
reader in `team_protocol.py`), packed frame store, CLIP/SigLIP features, selectors (greedy log-det), probes,
statistics (video bootstrap), plotting style and report writer.
