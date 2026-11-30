"""Experiment 2: where is accuracy lost? Reader-grounded failure anatomy on Video-MME medium set A (dev).

Per question:
  Stage A  frame-value probe: base = uniform-8 (1 fps grid), each candidate (every `stride` s) added as
           a duplicated pair; letter posteriors give e(f) (margin gain, uses the answer), entropy drop
           and belief shift c(f) (answer-free).
  Stage B  set interventions: blind, uniform-8/32, CLIP log-det-32, oracle top-2/4/8 by e(f), oracle-8 +
           uniform-24 context, oracle-4 + 4/12/28 low-value distractors, uniform-32 time-reversed, and
           the joint effect of every pair among the top-6 frames (synergy).
Medium videos are not part of any test set (team protocol), so oracle use is allowed here.
"""
import itertools
import os
import time

import numpy as np

from common.data import item, questions
from common.features import Features
from common.framestore import open_video
from common.paths import exp_dir
from common.probe import as_keys, probe, probe_signals, read_many, seeded_rng
from common.progress import Progress, note
from common.reader import Reader
from common.results import Results
from common.selectors import greedy_logdet, uniform_grid, z
from common.team_protocol import LETTERS

EXP = "exp2_failure_anatomy"


def stage_b_sets(r, video, feats, S0, cands, e):
    T = video.n_sec
    order = [cands[i] for i in np.argsort(-e, kind="stable")]
    top = lambda k: sorted(order[:k])
    low_pool = [c for c, v in zip(cands, e) if v <= np.median(e)]
    rng = seeded_rng(r["qid"], "distractors")
    low = list(rng.permutation(low_pool))
    Fc = feats.video(r["video"])["clip"]
    logdet = greedy_logdet(Fc, 32, logq=0.25 * z(Fc @ feats.q("clip", r["qid"])))
    sets = {
        "blind": [],
        "uniform_32": video.uniform_keys(32),
        "uniform_32_reversed": video.uniform_keys(32)[::-1],
        "clip_logdet_32": as_keys(logdet),
        "oracle_top2": as_keys(top(2)),
        "oracle_top4": as_keys(top(4)),
        "oracle_top8": as_keys(top(8)),
        "oracle8+uniform24": as_keys(sorted(set(top(8)) | set(uniform_grid(T, 24).tolist()))),
    }
    for n in (4, 12, 28):
        sets[f"oracle4+low{n}"] = as_keys(sorted(set(top(4)) | set(int(x) for x in low[:n])))
    return sets


def run(smoke=False, commit=None, deadline=None, videos=None, stride=3, n_questions=None, batch=16):
    d = exp_dir(EXP, smoke)
    name = ("smoke_" if smoke else "") + EXP
    qs = questions("medium_A")
    if videos is not None:
        qs = qs[qs.video.isin(videos)]
    if n_questions:
        qs = qs.head(n_questions)
    rows = [r for _, r in qs.iterrows()]
    feats = Features()
    reader = Reader()
    reads = Results(os.path.join(d, "results", "reads.jsonl"))
    probes = Results(os.path.join(d, "results", "probes.jsonl"), key=("qid", "kind"))
    probe_rows = {(p["qid"], p["kind"]): p for p in probes.rows}
    note(name, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), n_questions=len(rows), stride=stride)
    done_q = sum(1 for r in rows if probes.has(r["qid"], "pairs"))
    prog = Progress(name, "probe+interventions", len(rows), commit=commit, initial=done_q)

    for r in rows:
        if probes.has(r["qid"], "pairs"):
            continue
        if deadline and time.time() > deadline:
            note(name, stopped_early_after=prog.done)
            break
        it = item(r)
        a = LETTERS.index(r["answer"])
        video = open_video(r["video"])
        T = video.n_sec
        S0 = [int(s) for s in uniform_grid(T, 8)]
        assert len(S0) == 8

        # base read (uniform-8 on the 1 fps grid) = the probe context
        if not reads.has(r["qid"], "uniform_8"):
            read_many(reader, [(it, "uniform_8", as_keys(S0), {"T": T})], open_video, reads.write)
        p0 = np.array(next(x for x in reads.rows if x["qid"] == r["qid"] and x["condition"] == "uniform_8")["p"])

        # Stage A: single-frame probes
        if (r["qid"], "single") in probe_rows:
            pr = probe_rows[(r["qid"], "single")]
            cands, P = pr["cands"], np.array(pr["P"])
        else:
            cands = [s for s in range(0, T, stride) if s not in set(S0)]
            t = time.time()
            P, n_tok = probe(reader, it, video, S0, cands, batch=batch)
            pr = {"qid": r["qid"], "kind": "single", "video": r["video"], "task": r["task"], "T": T, "S0": S0,
                  "cands": cands, "p0": p0.round(6).tolist(), "P": P.round(6).tolist(), "n_tokens": n_tok,
                  "seconds": round(time.time() - t, 2)}
            probes.write(pr)
            probe_rows[(r["qid"], "single")] = pr
        sig = probe_signals(p0, P, a)
        e = sig["e"]

        # Stage B: set interventions
        sets = stage_b_sets(r, video, feats, S0, cands, e)
        jobs = [(it, c, keys, {"T": T}) for c, keys in sets.items() if not reads.has(r["qid"], c)]
        read_many(reader, jobs, open_video, reads.write)

        # pair synergy among the top-6 frames by e(f)
        top6 = [cands[i] for i in np.argsort(-e, kind="stable")[:6]]
        pairs = list(itertools.combinations(sorted(top6), 2))
        P2, n_tok2 = probe(reader, it, video, S0, None, batch=batch, extra_pairs=pairs)
        probes.write({"qid": r["qid"], "kind": "pairs", "top6": sorted(top6), "pairs": [list(p) for p in pairs],
                      "P": P2.round(6).tolist(), "n_tokens": n_tok2})
        prog.update()

    prog.close()
    reads.close()
    probes.close()
    note(name, finished=True, reader_calls=reader.n_calls, reader_gpu_min=round(reader.gpu_seconds / 60, 1))
    if commit:
        commit()
    return {"questions": prog.done, "reader_calls": reader.n_calls, "gpu_s": reader.gpu_seconds}
