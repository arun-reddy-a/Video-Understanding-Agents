"""Reading frame sets and probing single frames with the protocol reader.

Qwen2.5-VL fuses consecutive frames in pairs (temporal patch 2). To add one frame f to a base set
without re-pairing the base frames, f is inserted as a duplicated pair (f, f) at the pair boundary
nearest its time. Every probe of a question then has the same length, so probes batch with no padding.
"""
import time
import zlib

import numpy as np

from .reader import Prefetch, entropy, margin
from .team_protocol import LETTERS


def as_keys(secs):
    return [f"g{int(s)}" for s in secs]


def with_pairs(base_secs, extra_secs):
    """base (even length, chronological) + each extra second as a duplicated pair, ordered by time."""
    base = list(base_secs)
    assert len(base) % 2 == 0, "probe base sets must have an even number of frames"
    units = [((base[i] + base[i + 1]) / 2, 0, [base[i], base[i + 1]]) for i in range(0, len(base), 2)]
    units += [(float(f), 1, [f, f]) for f in extra_secs]
    units.sort(key=lambda u: (u[0], u[1]))
    return [s for u in units for s in u[2]]


def row_from_p(item, p, condition, keys, n_tokens, **extra):
    a = LETTERS.index(item["answer"])
    p = np.asarray(p, float)
    pred = LETTERS[int(np.argmax(p))]
    return dict(qid=item["qid"], video=item["video"], task=item["task"], condition=condition,
                n_frames=len(keys), n_tokens=n_tokens, pred=pred, answer=item["answer"],
                correct=bool(pred == item["answer"]), p=[round(float(x), 6) for x in p],
                p_correct=float(p[a]), logp_correct=float(np.log(max(p[a], 1e-12))), margin=margin(p, a),
                entropy=entropy(p), frames=list(keys), **extra)


def read_many(reader, jobs, video_of, on_row, workers=6):
    """jobs: list of (item, condition, keys, extra). Builds inputs on CPU threads, reads on the GPU one
    question at a time (batch 1, protocol). on_row(row) is called for each finished read."""
    def make(item, keys):
        if not keys:
            return reader.inputs(item, None)
        return reader.inputs(item, [video_of(item["video"]).stack(keys)])

    stream = Prefetch(((j, (lambda j=j: make(j[0], j[2]))) for j in jobs), workers=workers)
    for (item, cond, keys, extra), inputs in stream:
        t = time.time()
        p, n_tok = reader.forward(inputs)
        on_row(row_from_p(item, p[0], cond, keys, n_tok, read_ms=round(1000 * (time.time() - t), 1), **(extra or {})))


def probe(reader, item, video, base_secs, cand_secs, batch=16, extra_pairs=None):
    """Letter probabilities for base + (f, f) for each candidate f; or, with extra_pairs (a list of
    tuples of seconds), base + all of each tuple's pairs. Returns (P (n, 4), n_tokens)."""
    sets = [with_pairs(base_secs, [f]) for f in cand_secs] if extra_pairs is None else \
        [with_pairs(base_secs, list(t)) for t in extra_pairs]
    if not sets:
        return np.zeros((0, 4)), 0
    jobs = []
    for s in range(0, len(sets), batch):
        chunk = sets[s:s + batch]
        jobs.append((s, lambda chunk=chunk: reader.inputs(item, [video.stack(as_keys(c)) for c in chunk])))
    out, n_tok = [], 0
    for _, inputs in Prefetch(jobs, workers=4, ahead=4):
        p, n_tok = reader.forward(inputs)
        out.append(p)
    return np.concatenate(out), n_tok


def probe_signals(p0, P, ans_idx=None):
    """Per-candidate signals from the base posterior p0 and probe posteriors P (n, 4).
    Answer-free: entropy drop, belief shift c(f) = sum_o p0(o) |D_o - Dbar|, D_o = log P(o) - log p0(o).
    With the answer: e(f) = margin gain of the correct option."""
    lp0 = np.log(np.clip(p0, 1e-12, 1))
    lP = np.log(np.clip(P, 1e-12, 1))
    D = lP - lp0[None]
    Dbar = (D * p0[None]).sum(1, keepdims=True)
    out = {"entropy_drop": entropy(p0) - np.array([entropy(p) for p in P]),
           "belief_shift": (np.abs(D - Dbar) * p0[None]).sum(1)}
    if ans_idx is not None:
        out["e"] = np.array([margin(p, ans_idx) for p in P]) - margin(p0, ans_idx)
        out["dlogp_correct"] = D[:, ans_idx]
    return out


def seeded_rng(*parts):
    return np.random.default_rng(zlib.crc32("|".join(map(str, parts)).encode()))
