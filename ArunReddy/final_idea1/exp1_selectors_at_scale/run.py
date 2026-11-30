"""Experiment 1: existing selectors at full scale, plus attribution (Video-MME long, test, 32 frames).

Pre-registered conditions (see PREREGISTRATION.md). Every condition is read once on all 900 questions
by the protocol reader; rows go to results/reads.jsonl and a restarted run skips finished rows.
"""
import os
import time

import numpy as np

from common.data import item, questions
from common.features import Features
from common.framestore import open_video
from common.paths import exp_dir
from common.probe import as_keys, read_many
from common.progress import Progress, note
from common.reader import Reader
from common.results import Results
from common.selectors import blend, greedy_logdet, option_scores, spread_topk, stratified, topk, z

EXP = "exp1_selectors_at_scale"
K = 32
CONDITIONS = [
    "uniform",                 # lmms-eval's 32 frames; reproduces the team's saved run
    "clip_logdet_b0.25",       # team's strongest baseline, reimplemented
    "siglip_relevance_topk",   # top-k relevance (midterm burst failure, at scale)
    "siglip_logdet_b0.25",     # same rule as clip_logdet, other encoder (encoder effect)
    "blend_a0.75+spread",      # midterm best fix
    "seg_varz_optonly",        # midterm option-only z-variance, segment-stratified
    "clip_logdet_optaware",    # Idea 1 x Idea 2: log-det whose quality includes option discrimination
    "uniform_64",              # cost references for Exp 3 (accuracy vs reader tokens)
    "uniform_128",
]


def select(cond, row, feats, video):
    """Chronological frame keys for one condition."""
    if cond == "uniform":
        return video.uniform_keys(32)
    if cond in ("uniform_64", "uniform_128"):
        return video.uniform_keys(int(cond.split("_")[1]))
    f = feats.video(row["video"])
    Fc, Fs = f["clip"], f["siglip"]
    T = len(Fc)
    qid = row["qid"]
    rel_c = Fc @ feats.q("clip", qid)
    rel_s = Fs @ feats.q("siglip", qid)
    if cond == "clip_logdet_b0.25":
        secs = greedy_logdet(Fc, K, logq=0.25 * z(rel_c))
    elif cond == "siglip_relevance_topk":
        secs = topk(rel_s, K)
    elif cond == "siglip_logdet_b0.25":
        secs = greedy_logdet(Fs, K, logq=0.25 * z(rel_s))
    elif cond == "blend_a0.75+spread":
        sc = option_scores(Fs, feats.q("siglip", qid), feats.q("siglip", qid, "opt_first"))
        secs = spread_topk(blend(sc["relevance"], sc["var_raw"], 0.75), K, max(1, T // (2 * K)))
    elif cond == "seg_varz_optonly":
        sc = option_scores(Fs, feats.q("siglip", qid), feats.q("siglip", qid, "opt_only"))
        secs = stratified(sc["var_z"], T, K)
    elif cond == "clip_logdet_optaware":
        sc = option_scores(Fs, feats.q("siglip", qid), feats.q("siglip", qid, "opt_only"))
        quality = 0.75 * z(rel_c) + 0.25 * z(sc["var_z"])
        secs = greedy_logdet(Fc, K, logq=0.25 * z(quality))
    else:
        raise ValueError(cond)
    secs = np.sort(np.unique(secs))
    assert len(secs) == min(K, T), (cond, len(secs))
    return as_keys(secs)


def run(smoke=False, commit=None, deadline=None, videos=None):
    d = exp_dir(EXP, smoke)
    name = ("smoke_" if smoke else "") + EXP
    qs = questions("long_test")
    if videos is not None:
        qs = qs[qs.video.isin(videos)]
    rows = [r for _, r in qs.iterrows()]
    feats = Features()
    reader = Reader()
    res = Results(os.path.join(d, "results", "reads.jsonl"))
    note(name, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), n_questions=len(rows))

    for cond in CONDITIONS:
        todo = [r for r in rows if not res.has(r["qid"], cond)]
        prog = Progress(name, cond, len(rows), commit=commit, initial=len(rows) - len(todo))
        jobs = []
        for r in todo:
            t = time.time()
            video = open_video(r["video"])
            keys = select(cond, r, feats, video)
            jobs.append((item(r), cond, keys, {"sel_ms": round(1000 * (time.time() - t), 1),
                                                "T": video.n_sec, "midterm_touched": bool(r["midterm_touched"])}))

        def on_row(row):
            res.write(row)
            prog.update()

        read_many(reader, jobs, open_video, on_row)
        prog.close()
        if deadline and time.time() > deadline:
            note(name, stopped_early_at=cond)
            break
    res.close()
    note(name, finished=True, reader_calls=reader.n_calls, reader_gpu_min=round(reader.gpu_seconds / 60, 1))
    if commit:
        commit()
    return {"rows": len(res.rows), "reader_calls": reader.n_calls, "gpu_s": reader.gpu_seconds}
