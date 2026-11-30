"""Experiment runner. Every result row is appended to results/<name>.csv and skipped on rerun.

  python run.py eval  --split test --k 16 --methods blind uniform relevance ...
  python run.py probe --split test --n 100        # evidence-value probe + oracle set
  python run.py loop  --split test                # belief-targeted two-step pilot (RQ3)
"""
import argparse
import csv
import glob
import json
import os
import time
import zlib

import numpy as np
import pandas as pd

from embed import EMB
from prep import META, frame_dir
from reader import Reader, load_images, margin
from select_frames import scores, select, spread_topk, uniform

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
BATCH = 4


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, split):
        self.qs = pd.read_csv(os.path.join(META, "questions.csv"))
        self.qs["options"] = self.qs.options.apply(json.loads)
        vids = json.load(open(os.path.join(META, "videos.json")))[split]
        self.qs = self.qs[self.qs.videoID.isin(vids)]
        self.qs = self.qs.set_index("videoID").loc[vids].reset_index()  # video order
        self.text = np.load(os.path.join(META, "text_emb.npz"))
        self._cache = {}

    def ready(self, vid):
        return os.path.exists(os.path.join(EMB, f"{vid}.npz"))

    def video(self, vid):
        if vid not in self._cache:
            self._cache = {vid: (np.load(os.path.join(EMB, f"{vid}.npz")),
                                 sorted(glob.glob(os.path.join(frame_dir(vid), "*.jpg"))))}
        return self._cache[vid]

    def q_emb(self, enc, qid, opt):
        return self.text[f"{enc}/{qid}/q"], self.text[f"{enc}/{qid}/{opt}"]


class Log:
    def __init__(self, name, key_fields):
        os.makedirs(RES, exist_ok=True)
        self.path = os.path.join(RES, f"{name}.csv")
        self.key_fields = key_fields
        self.done = set()
        if os.path.exists(self.path):
            for row in csv.DictReader(open(self.path)):
                self.done.add(tuple(row[k] for k in key_fields))
        self.f = None

    def has(self, **kw):
        return tuple(str(kw[k]) for k in self.key_fields) in self.done

    def write(self, row):
        new = not os.path.exists(self.path)
        if self.f is None:
            self.f = open(self.path, "a", newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(row))
            if new:
                self.w.writeheader()
        self.w.writerow(row)
        self.f.flush()
        self.done.add(tuple(str(row[k]) for k in self.key_fields))


def entropy(p):
    p = np.clip(p, 1e-12, 1)
    return float(-(p * np.log(p)).sum())


def eval_row(q, split, method, k, enc, opt, probs, n_tok, idx, t, sel_ms, read_ms):
    ans = int(q.answer_idx)
    return {"question_id": q.question_id, "videoID": q.videoID, "split": split, "task_type": q.task_type,
            "method": method, "k": k, "enc": enc, "opt": opt,
            **{f"p{c}": round(float(x), 5) for c, x in zip("ABCD", probs)},
            "pred": int(np.argmax(probs)), "answer": ans, "correct": int(np.argmax(probs) == ans),
            "margin": round(float(margin(probs, ans)), 4), "entropy": round(entropy(probs), 4),
            "n_tok": int(n_tok), "frames": json.dumps([int(i) for i in idx]),
            "times": json.dumps([round(float(x), 1) for x in t]), "sel_ms": round(sel_ms, 2),
            "read_ms": round(read_ms, 1)}


def read_batch(reader, jobs):
    """jobs: list of (q, idx, paths, times) -> list of (probs, n_tok, ms)."""
    out = []
    for s in range(0, len(jobs), BATCH):
        chunk = jobs[s:s + BATCH]
        items = [(q.question, q.options, load_images([paths[i] for i in idx]), [times[i] for i in idx])
                 for q, idx, paths, times in chunk]
        t0 = time.time()
        probs, ntok = reader.score(items)
        ms = (time.time() - t0) * 1000 / len(chunk)
        out += [(p, n, ms) for p, n in zip(probs, ntok)]
    return out


# ---------------------------------------------------------------- eval
def cmd_eval(a, reader):
    data = Data(a.split)
    log = Log("eval", ["question_id", "method", "k", "enc", "opt"])
    pending = set(data.qs.videoID)
    while pending:
        for vid in [v for v in data.qs.videoID.unique() if v in pending]:
            if not data.ready(vid):
                continue
            emb, paths = data.video(vid)
            F, times = emb[a.enc], emb["t"]
            for q in data.qs[data.qs.videoID == vid].itertuples():
                q_e, O = data.q_emb(a.enc, q.question_id, a.opt)
                jobs, meta = [], []
                for m in a.methods:
                    ks = [0] if m == "blind" else a.k
                    for k in ks:
                        if log.has(question_id=q.question_id, method=m, k=k, enc=a.enc, opt=a.opt):
                            continue
                        t0 = time.time()
                        idx = np.array([], int) if m == "blind" else select(m, F, q_e, O, k)
                        sel_ms = (time.time() - t0) * 1000
                        jobs.append((q, idx, paths, times))
                        meta.append((m, k, idx, sel_ms))
                for (p, n, ms), (m, k, idx, sel_ms) in zip(read_batch(reader, jobs), meta):
                    log.write(eval_row(q, a.split, m, k, a.enc, a.opt, p, n, idx, times[idx], sel_ms, ms))
            pending.discard(vid)
            print(f"eval {vid} done ({len(pending)} videos left)", flush=True)
        if pending:
            time.sleep(20)


# ---------------------------------------------------------------- probe
def probe_pool(sc, base, T, rng, per=8, size=32):
    """Candidates: top-8 by relevance, raw variance, debiased variance, plus random; base excluded."""
    pool, src = [], {}
    for name in ["relevance", "var_raw", "var_z"]:
        for i in np.argsort(-sc[name]):
            if len([p for p in pool if name in src[p]]) >= per:
                break
            if i in base:
                continue
            if i not in src:
                pool.append(int(i))
                src[int(i)] = set()
            src[int(i)].add(name)
    rest = [i for i in rng.permutation(T) if i not in base and i not in src]
    for i in rest[:size - len(pool)]:
        pool.append(int(i))
        src[int(i)] = {"random"}
    return pool, src


def cmd_probe(a, reader):
    data = Data(a.split)
    qs = data.qs.sample(n=min(a.n, len(data.qs)), random_state=0) if a.n < len(data.qs) else data.qs
    qs = qs.set_index("videoID").loc[[v for v in data.qs.videoID.unique() if v in set(qs.videoID)]].reset_index()
    plog = Log("probe", ["question_id", "frame"])
    elog = Log("eval", ["question_id", "method", "k", "enc", "opt"])
    for q in qs.itertuples():
        while not data.ready(q.videoID):
            time.sleep(20)
        emb, paths = data.video(q.videoID)
        F, times = emb[a.enc], emb["t"]
        T = len(F)
        q_e, O = data.q_emb(a.enc, q.question_id, a.opt)
        sc = scores(F, q_e, O)
        base = list(uniform(T, 8))
        rng = np.random.default_rng(zlib.crc32(q.question_id.encode()))
        pool, src = probe_pool(sc, set(base), T, rng)
        if not plog.has(question_id=q.question_id, frame=-1):
            jobs = [(q, np.array(base), paths, times)] + [(q, np.sort(base + [f]), paths, times) for f in pool]
            res = read_batch(reader, jobs)
            ans = int(q.answer_idx)
            m0 = float(margin(res[0][0], ans))
            for f, (p, n, ms) in zip([-1] + pool, res):
                plog.write({"question_id": q.question_id, "videoID": q.videoID, "task_type": q.task_type,
                            "frame": f, "time": -1 if f < 0 else round(float(times[f]), 1),
                            "source": "base" if f < 0 else "+".join(sorted(src[f])),
                            **{k: round(float(sc[k][f]), 5) if f >= 0 else "" for k in
                               ["relevance", "var_raw", "var_centred", "var_z", "margin", "mean_opt", "max_opt"]},
                            **{f"p{c}": round(float(x), 5) for c, x in zip("ABCD", p)},
                            "m": round(float(margin(p, ans)), 4), "e": round(float(margin(p, ans)) - m0, 4),
                            "pred": int(np.argmax(p)), "correct": int(np.argmax(p) == ans), "answer": ans})
        # Oracle set: base + the 8 candidates with the largest evidence value (uses the answer: analysis only).
        if not elog.has(question_id=q.question_id, method="oracle", k=16, enc=a.enc, opt=a.opt):
            pr = pd.read_csv(plog.path)
            pr = pr[(pr.question_id == q.question_id) & (pr.frame >= 0)].sort_values("e", ascending=False)
            idx = np.sort(base + list(pr.frame.astype(int)[:8]))
            (p, n, ms), = read_batch(reader, [(q, idx, paths, times)])
            elog.write(eval_row(q, a.split, "oracle", 16, a.enc, a.opt, p, n, idx, times[idx], 0, ms))
        print(f"probe {q.question_id} done", flush=True)


# ---------------------------------------------------------------- reader-scored selection (no answer)
def cmd_probesel(a, reader):
    """Label-free use of the probe's reader calls: from the 32 probed candidates, add to uniform-8 the 8
    frames (>= 4 s apart) that most reduce the reader's entropy, or most change the log-odds between its
    two leading options under uniform-8; plus 8 random candidates as a control. One extra read each."""
    data = Data(a.split)
    pr = pd.read_csv(os.path.join(RES, "probe.csv"))
    elog = Log("eval", ["question_id", "method", "k", "enc", "opt"])
    for qid, g in pr.groupby("question_id", sort=False):
        q = data.qs[data.qs.question_id == qid].iloc[0]
        emb, paths = data.video(q.videoID)
        times = emb["t"]
        base = list(uniform(len(times), 8))
        cand = g[g.frame >= 0].copy()
        jobs, meta = [], []
        p0 = g[g.frame < 0].iloc[0][["pA", "pB", "pC", "pD"]].to_numpy(float)  # reader on uniform-8
        top_a, top_b = np.argsort(-p0)[:2]
        lp = np.log(np.clip(cand[["pA", "pB", "pC", "pD"]].to_numpy(float), 1e-12, 1))
        ent = -(np.exp(lp) * lp).sum(1)
        lo0 = np.log(p0[top_a] + 1e-12) - np.log(p0[top_b] + 1e-12)
        sc = {"probe_entropy": -ent, "probe_top2": np.abs((lp[:, top_a] - lp[:, top_b]) - lo0),
              "probe_random": np.random.default_rng(zlib.crc32(qid.encode())).random(len(cand))}
        for m, s in sc.items():
            if elog.has(question_id=qid, method=m, k=16, enc=a.enc, opt=a.opt):
                continue
            order = cand.frame.to_numpy()[np.argsort(-s, kind="stable")]
            pick = []
            for f in order:
                if all(abs(int(f) - j) >= 4 for j in pick + base):
                    pick.append(int(f))
                if len(pick) == 8:
                    break
            idx = np.sort(np.array(base + pick))
            jobs.append((q, idx, paths, times))
            meta.append((m, idx))
        for (p, n, ms), (m, idx) in zip(read_batch(reader, jobs), meta):
            elog.write(eval_row(q, a.split, m, 16, a.enc, a.opt, p, n, idx, times[idx], 0, ms))
        print(f"probesel {qid} done", flush=True)


# ---------------------------------------------------------------- loop (RQ3 pilot)
LOOP = ["u8+relevance", "u8+var_z", "u8+top2_raw", "u8+top2_z"]


def cmd_loop(a, reader):
    data = Data(a.split)
    elog = Log("eval", ["question_id", "method", "k", "enc", "opt"])
    for q in data.qs.itertuples():
        while not data.ready(q.videoID):
            time.sleep(20)
        emb, paths = data.video(q.videoID)
        F, times = emb[a.enc], emb["t"]
        T = len(F)
        q_e, O = data.q_emb(a.enc, q.question_id, a.opt)
        sc = scores(F, q_e, O)
        base = list(uniform(T, 8))
        # Step 1: read the uniform-8 context (shared with eval's uniform k=8 when present).
        first = elog.has(question_id=q.question_id, method="uniform", k=8, enc=a.enc, opt=a.opt)
        if not first:
            (p, n, ms), = read_batch(reader, [(q, np.array(base), paths, times)])
            elog.write(eval_row(q, a.split, "uniform", 8, a.enc, a.opt, p, n, base, times[base], 0, ms))
        ev = pd.read_csv(elog.path)
        row = ev[(ev.question_id == q.question_id) & (ev.method == "uniform") & (ev.k == 8)
                 & (ev.enc == a.enc) & (ev.opt == a.opt)].iloc[0]
        p0 = row[["pA", "pB", "pC", "pD"]].to_numpy(float)
        top_a, top_b = np.argsort(-p0)[:2]
        # Step 2: add 8 frames under the same temporal-spread rule for every variant.
        cand = {"u8+relevance": sc["relevance"], "u8+var_z": sc["var_z"],
                "u8+top2_raw": np.abs(sc["S"][:, top_a] - sc["S"][:, top_b]),
                "u8+top2_z": np.abs(sc["Sz"][:, top_a] - sc["Sz"][:, top_b])}
        jobs, meta = [], []
        for m in LOOP:
            if elog.has(question_id=q.question_id, method=m, k=16, enc=a.enc, opt=a.opt):
                continue
            t0 = time.time()
            idx = np.sort(np.concatenate([base, spread_topk(cand[m], 8, base)]))
            jobs.append((q, idx, paths, times))
            meta.append((m, idx, (time.time() - t0) * 1000))
        for (p, n, ms), (m, idx, sel_ms) in zip(read_batch(reader, jobs), meta):
            elog.write(eval_row(q, a.split, m, 16, a.enc, a.opt, p, n, idx, times[idx], sel_ms, ms))
        print(f"loop {q.question_id} done", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "probe", "loop", "probesel"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", nargs="+", default=["blind", "uniform"])
    ap.add_argument("--k", nargs="+", type=int, default=[16])
    ap.add_argument("--enc", default="siglip")
    ap.add_argument("--opt", default="opt_first")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--vision_fp32", action="store_true")
    a = ap.parse_args()
    reader = Reader(vision_fp32=a.vision_fp32)
    {"eval": cmd_eval, "probe": cmd_probe, "loop": cmd_loop, "probesel": cmd_probesel}[a.cmd](a, reader)


if __name__ == "__main__":
    main()
