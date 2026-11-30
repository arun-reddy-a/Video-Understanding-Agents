"""Experiment 3: two new training-free selectors, tuned on Video-MME medium set B (dev), frozen by a fixed
rule, then run once on Video-MME long (test, 900 q, 32 frames).

Method A (hypothesis queries): the reader, text only, writes one visual sentence per option ("what a frame
  would show if this option were true"). Each sentence is a separate retrieval query; frames are chosen
  by log-det over CLIP features with quality from the per-option relevances (union, or a per-option quota).
  Targets midterm failure 1 (option texts collapse onto the shared question) and Idea 2's finding that one
  query reaches only part of the evidence.
Method B (reader-scored second look): read uniform-8, probe C candidates from a log-det pool as duplicated
  pairs, score each by how much it moves the reader's current belief (answer-free), then choose 24 by
  score + log-det diversity; final protocol read of the 32 frames. Targets midterm failure 3 (embedding
  scores barely predict what the reader needs).
Method A+B: Method B with candidates drawn from Method A's pool.

Selection rule (fixed in advance): highest mean log p(correct) on dev; ties to the simpler setting.
The frozen config is written and committed before the first test question is read.
"""
import json
import os
import re
import time

import numpy as np

from common.data import item, questions, strip_option
from common.features import Encoders, Features
from common.framestore import open_video
from common.paths import exp_dir
from common.probe import as_keys, probe, probe_signals, read_many
from common.progress import Progress, note
from common.reader import Reader
from common.results import Results
from common.selectors import greedy_logdet, uniform_grid, z

EXP = "exp3_new_methods"
K = 32
SKIP = re.compile(r"not mentioned|none of the|cannot be determined|can't be determined|not shown|no information|"
                  r"not enough information|impossible to (tell|determine)", re.I)
HYP_PROMPT = (
    "Here is a multiple-choice question about a video and one candidate answer.\n"
    "Question: {q}\nCandidate answer: {o}\n"
    "If this candidate answer were correct, what would a single frame of the video show? Reply with one short "
    "sentence that describes only concrete visible things (people, objects, actions, on-screen text, setting). "
    "Do not restate the question.")
A_CONFIGS = [("siglip", False), ("clip", False), ("siglip", True), ("clip", True)]   # simplest first
B_CONFIGS = [("belief_shift", 0.5), ("entropy_drop", 0.5), ("belief_shift", 2.0), ("entropy_drop", 2.0)]


# ---------------------------------------------------------------- Method A
def generate_hypotheses(reader, rows, res, prog):
    todo = [r for r in rows if not res.has(r["qid"], "hyp")]
    prompts, slots = [], []
    for r in todo:
        for j, o in enumerate(r["options"]):
            o = strip_option(o)
            if not SKIP.search(o):
                prompts.append(HYP_PROMPT.format(q=r["question"], o=o))
                slots.append((r["qid"], j))
    out = {r["qid"]: [None] * len(r["options"]) for r in todo}
    last = {}
    for i, (qid, _) in enumerate(slots):
        last[qid] = i
    by_end = {}
    for qid, i in last.items():
        by_end.setdefault(i // 64, []).append(qid)
    for s in range(0, len(prompts), 64):
        gen = reader.generate(prompts[s:s + 64], max_new_tokens=48, batch=64)
        for (qid, j), h in zip(slots[s:s + 64], gen):
            out[qid][j] = h
        for qid in by_end.get(s // 64, []):      # questions whose last option was in this batch
            if not res.has(qid, "hyp"):
                res.write({"qid": qid, "kind": "hyp", "hyps": out[qid]})
                prog.update()
    for r in todo:   # questions whose options were all skipped
        if not res.has(r["qid"], "hyp"):
            res.write({"qid": r["qid"], "kind": "hyp", "hyps": out[r["qid"]]})
            prog.update()


def hyp_embeddings(enc, hyps):
    """{qid: {"clip": (4, d) or rows of nan, "siglip": ...}} for the given hypotheses."""
    flat = [(qid, j, h) for qid, hs in hyps.items() for j, h in enumerate(hs) if h]
    out = {}
    for name, dim in (("clip", 768), ("siglip", 1152)):
        E = enc.text(name, [h for _, _, h in flat])
        for qid, hs in hyps.items():
            out.setdefault(qid, {})[name] = np.full((len(hs), dim), np.nan, np.float32)
        for (qid, j, _), e in zip(flat, E):
            out[qid][name][j] = e
    return out


def select_A(r, feats, hemb, enc, quota, k=K, init=(), exclude=(), return_order=False):
    f = feats.video(r["video"])
    Fc, Fq = f["clip"], f[enc]
    H = hemb[r["qid"]][enc]
    valid = [j for j in range(len(H)) if not np.isnan(H[j]).any()]
    if not valid:   # no usable hypothesis -> question relevance (= CLIP log-det)
        return greedy_logdet(Fc, k, logq=0.25 * z(Fc @ feats.q("clip", r["qid"])), init=init, exclude=exclude,
                             return_order=return_order)
    Zs = np.stack([z(Fq @ H[j]) for j in valid])            # (n_valid, T) per-option relevance
    if quota:
        return greedy_logdet(Fc, k, logq_steps=lambda i: 0.25 * Zs[i % len(valid)], init=init, exclude=exclude,
                             return_order=return_order)
    return greedy_logdet(Fc, k, logq=0.25 * z(Zs.max(0)), init=init, exclude=exclude, return_order=return_order)


# ---------------------------------------------------------------- Method B
def near(secs, T, r=1):
    return sorted({s + d for s in secs for d in range(-r, r + 1) if 0 <= s + d < T})


def logdet_pool(r, feats, S0, C):
    Fc = feats.video(r["video"])["clip"]
    T = len(Fc)
    return [int(x) for x in greedy_logdet(Fc, C, logq=0.25 * z(Fc @ feats.q("clip", r["qid"])), init=S0,
                                          exclude=near(S0, T), return_order=True)]


def select_B(r, feats, S0, pool, score, beta, k=K - 8):
    """Choose k of the probed pool by beta * z(score) + log-det diversity, conditioned on S0."""
    Fc = feats.video(r["video"])["clip"]
    T = len(Fc)
    logq = np.zeros(T)
    logq[pool] = beta * z(score)
    outside = sorted(set(range(T)) - set(pool))
    chosen = greedy_logdet(Fc, min(k, len(pool)), logq=logq, init=S0, exclude=outside)
    return sorted(set(S0) | set(int(c) for c in chosen))


def probe_pool(reader, r, video, S0, pool, res, kind, p0, batch):
    """Probe each pool frame (cached in res); returns the signal dict."""
    key = (r["qid"], kind)
    row = next((x for x in res.rows if (x["qid"], x["kind"]) == key), None)
    if row is None:
        t = time.time()
        P, n_tok = probe(reader, item(r), video, S0, pool, batch=batch)
        row = {"qid": r["qid"], "kind": kind, "pool": pool, "P": P.round(6).tolist(), "n_tokens": n_tok,
               "seconds": round(time.time() - t, 2)}
        res.write(row)
    return probe_signals(p0, np.array(row["P"])), row["n_tokens"]


def base_read(reader, r, S0, reads):
    if not reads.has(r["qid"], "uniform_8"):
        read_many(reader, [(item(r), "uniform_8", as_keys(S0), {"T": open_video(r["video"]).n_sec})], open_video,
                  reads.write)
    row = next(x for x in reads.rows if x["qid"] == r["qid"] and x["condition"] == "uniform_8")
    return np.array(row["p"]), row["n_tokens"]


def mean_logp(reads, cond, qids):
    v = [x["logp_correct"] for x in reads.rows if x["condition"] == cond and x["qid"] in qids]
    return float(np.mean(v)) if v else -np.inf, len(v)


# ---------------------------------------------------------------- run
def run(smoke=False, commit=None, deadline=None, dev_videos=None, test_videos=None, C=48, n_dev_B=150,
        batch=16, with_AB=False):
    d = exp_dir(EXP, smoke)
    name = ("smoke_" if smoke else "") + EXP
    dev = questions("medium_B")
    test = questions("long_test")
    if dev_videos is not None:
        dev = dev[dev.video.isin(dev_videos)]
    if test_videos is not None:
        test = test[test.video.isin(test_videos)]
    dev_rows = [r for _, r in dev.iterrows()]
    test_rows = [r for _, r in test.iterrows()]
    devB_rows = dev_rows[:n_dev_B]
    feats = Features()
    reader = Reader()
    enc = Encoders()
    side = Results(os.path.join(d, "results", "side.jsonl"), key=("qid", "kind"))   # hypotheses + probes
    dev_reads = Results(os.path.join(d, "results", "dev_reads.jsonl"))
    test_reads = Results(os.path.join(d, "results", "test_reads.jsonl"))
    note(name, started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), n_dev=len(dev_rows),
         n_dev_B=len(devB_rows), n_test=len(test_rows), C=C)

    # 1. hypotheses for dev + test questions
    prog = Progress(name, "hypotheses", len(dev_rows) + len(test_rows), commit=commit,
                    initial=sum(side.has(r["qid"], "hyp") for r in dev_rows + test_rows))
    generate_hypotheses(reader, dev_rows + test_rows, side, prog)
    prog.close()
    hyps = {x["qid"]: x["hyps"] for x in side.rows if x["kind"] == "hyp"}
    hemb = hyp_embeddings(enc, hyps)
    np.savez(os.path.join(d, "results", "hyp_emb.npz"),
             **{f"{e}/{q}": v[e] for q, v in hemb.items() for e in v})

    # 2. dev, Method A sweep (+ reference reads)
    prog = Progress(name, "dev_A_sweep", len(dev_rows), commit=commit)
    for r in dev_rows:
        it, video = item(r), open_video(r["video"])
        sets = {"uniform_32": video.uniform_keys(32),
                "clip_logdet_32": as_keys(greedy_logdet(feats.video(r["video"])["clip"], K,
                                                        logq=0.25 * z(feats.video(r["video"])["clip"] @ feats.q("clip", r["qid"]))))}
        for e_, qt in A_CONFIGS:
            sets[f"A_{e_}_{'quota' if qt else 'union'}"] = as_keys(select_A(r, feats, hemb, e_, qt))
        read_many(reader, [(it, c, k, {"T": video.n_sec}) for c, k in sets.items() if not dev_reads.has(r["qid"], c)],
                  open_video, dev_reads.write)
        prog.update()
    prog.close()
    dev_q = {r["qid"] for r in dev_rows}
    a_scores = [(mean_logp(dev_reads, f"A_{e_}_{'quota' if qt else 'union'}", dev_q)[0], -i, (e_, qt))
                for i, (e_, qt) in enumerate(A_CONFIGS)]
    A_enc, A_quota = max(a_scores)[2]

    # 3. dev, Method B sweep (probes shared across settings)
    prog = Progress(name, "dev_B_sweep", len(devB_rows), commit=commit)
    for r in devB_rows:
        video = open_video(r["video"])
        S0 = [int(s) for s in uniform_grid(video.n_sec, 8)]
        p0, _ = base_read(reader, r, S0, dev_reads)
        pool = logdet_pool(r, feats, S0, C)
        sig, _ = probe_pool(reader, r, video, S0, pool, side, "dev_probe_logdet", p0, batch)
        jobs = []
        for sc, beta in B_CONFIGS:
            cond = f"B_{sc}_b{beta}"
            if not dev_reads.has(r["qid"], cond):
                jobs.append((item(r), cond, as_keys(select_B(r, feats, S0, pool, sig[sc], beta)), {"T": video.n_sec}))
        read_many(reader, jobs, open_video, dev_reads.write)
        prog.update()
        if deadline and time.time() > deadline - 2.4 * 3600 and not smoke:
            note(name, dev_B_truncated_at=prog.done)   # keep enough time for the full test run
            break
    prog.close()
    devB_q = {r["qid"] for r in devB_rows if dev_reads.has(r["qid"], f"B_{B_CONFIGS[0][0]}_b{B_CONFIGS[0][1]}")}
    b_scores = [(mean_logp(dev_reads, f"B_{sc}_b{beta}", devB_q)[0], -i, (sc, beta)) for i, (sc, beta) in enumerate(B_CONFIGS)]
    B_score, B_beta = max(b_scores)[2]

    frozen = {"A": {"encoder": A_enc, "quota": A_quota}, "B": {"score": B_score, "beta": B_beta, "C": C},
              "AB": {"pool": "A", "score": B_score, "beta": B_beta, "C": C} if with_AB else "not run (test cost; decided before launch)",
              "dev_A_mean_logp": {f"A_{e}_{'quota' if q else 'union'}": s for s, _, (e, q) in a_scores},
              "dev_B_mean_logp": {f"B_{sc}_b{b}": s for s, _, (sc, b) in b_scores},
              "dev_refs_mean_logp": {c: mean_logp(dev_reads, c, dev_q)[0] for c in ("uniform_32", "clip_logdet_32")},
              "n_dev_A": len(dev_q), "n_dev_B": len(devB_q),
              "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
              "rule": "highest mean log p(correct) on dev; ties to the simpler setting (listed first)"}
    json.dump(frozen, open(os.path.join(d, "frozen_config.json"), "w"), indent=1)
    open(os.path.join(d, "frozen_config.md"), "w").write(
        "# Frozen Exp 3 configuration\n\nWritten before any test question was read.\n\n```json\n"
        + json.dumps(frozen, indent=1) + "\n```\n")
    if commit:
        commit()
    note(name, frozen=frozen)

    # 4. test (Video-MME long, all questions, each method once)
    last = "AB" if with_AB else "B"
    prog = Progress(name, "test", len(test_rows), commit=commit,
                    initial=sum(test_reads.has(r["qid"], last) for r in test_rows))
    for r in test_rows:
        if test_reads.has(r["qid"], last):
            continue
        it, video = item(r), open_video(r["video"])
        S0 = [int(s) for s in uniform_grid(video.n_sec, 8)]
        if not test_reads.has(r["qid"], "A"):
            read_many(reader, [(it, "A", as_keys(select_A(r, feats, hemb, A_enc, A_quota)), {"T": video.n_sec})],
                      open_video, test_reads.write)
        p0, tok0 = base_read(reader, r, S0, test_reads)
        methods = [("B", "test_probe_logdet", lambda: logdet_pool(r, feats, S0, C))]
        if with_AB:
            methods.append(("AB", "test_probe_A", lambda: [int(x) for x in select_A(
                r, feats, hemb, A_enc, A_quota, k=C, init=S0, exclude=near(S0, video.n_sec), return_order=True)]))
        for cond, kind, pool in methods:
            if test_reads.has(r["qid"], cond):
                continue
            pl = pool()
            sig, ptok = probe_pool(reader, r, video, S0, pl, side, kind, p0, batch)
            keys = as_keys(select_B(r, feats, S0, pl, sig[B_score], B_beta))
            cost = {"reader_calls": 2 + len(pl), "probe_tokens": ptok * len(pl), "base_tokens": tok0}
            read_many(reader, [(it, cond, keys, dict(T=video.n_sec, **cost))], open_video, test_reads.write)
        prog.update()
        if deadline and time.time() > deadline:
            note(name, test_stopped_early_after=prog.done)
            break
    prog.close()
    for x in (side, dev_reads, test_reads):
        x.close()
    note(name, finished=True, reader_calls=reader.n_calls, reader_gpu_min=round(reader.gpu_seconds / 60, 1))
    if commit:
        commit()
    return {"test_q": prog.done, "reader_calls": reader.n_calls, "gpu_s": reader.gpu_seconds, "frozen": frozen}
