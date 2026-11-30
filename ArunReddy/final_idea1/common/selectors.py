"""Frame selectors over the 1 fps grid. Every selector returns sorted (chronological) second indices.

Log-det selection is the greedy MAP of a determinantal point process (Chen et al., 2018) with kernel
L = diag(q) G diag(q), G = cosine similarity of frame features. Greedy MAP adds the frame maximising
q_t^2 * d_t, where d_t is the frame's residual variance under G given the frames chosen so far, so the
same routine also serves per-step qualities (per-option quotas) and fixed initial frames.
"""
import numpy as np


def z(x, axis=None):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + 1e-8)


def uniform_grid(T, k):
    """k evenly spaced seconds (segment midpoints) on a T-second grid."""
    return np.unique(((np.arange(k) + 0.5) * T / k).astype(int))


def topk(score, k):
    return np.sort(np.argsort(-np.asarray(score, float), kind="stable")[:k])


def greedy_logdet(F, k, logq=None, logq_steps=None, init=(), exclude=(), return_order=False):
    """F: (T, d) unit-norm features. logq: (T,) log-quality (fixed), or logq_steps(i) -> (T,) per step.
    init: indices already in the set (they condition the diversity term but are not returned).
    exclude: indices never chosen. Returns k new indices, sorted (or in selection order)."""
    F = np.asarray(F, dtype=np.float64)
    T = len(F)
    d = np.ones(T)                       # residual variance under G (unit-norm features -> G_tt = 1)
    C = np.zeros((0, T))
    banned = np.zeros(T, bool)
    banned[list(exclude)] = True

    def add(j):
        nonlocal d, C
        e = (F @ F[j] - C[:, j] @ C) / np.sqrt(max(d[j], 1e-12))
        C = np.vstack([C, e])
        d = np.maximum(d - e ** 2, 0.0)
        banned[j] = True

    for j in init:
        add(int(j))
    out = []
    for i in range(min(k, int((~banned).sum()))):
        lq = logq_steps(i) if logq_steps is not None else (logq if logq is not None else np.zeros(T))
        gain = 2.0 * lq + np.log(np.maximum(d, 1e-12))
        gain[banned] = -np.inf
        j = int(np.argmax(gain))
        out.append(j)
        add(j)
    out = np.array(out, dtype=int)
    return out if return_order else np.sort(out)


def logdet_relevance(F, rel, k, beta=0.25, **kw):
    """Team baseline: quality q = exp(beta * z(relevance)), log-det over F."""
    return greedy_logdet(F, k, logq=beta * z(rel), **kw)


def spread_topk(score, k, min_gap):
    """Greedy top-k keeping chosen frames at least min_gap seconds apart (midterm 'spread' fix)."""
    taken = []
    for i in np.argsort(-np.asarray(score, dtype=float), kind="stable"):
        if all(abs(int(i) - j) >= min_gap for j in taken):
            taken.append(int(i))
            if len(taken) == k:
                break
    return np.sort(np.array(taken, dtype=int))


def smooth(x, w=9):
    return np.convolve(x, np.ones(w) / w, mode="same")


def stratified(score, T, k):
    """Split the video into k equal segments and take the best (smoothed) frame in each."""
    s = smooth(np.asarray(score, dtype=float))
    edges = np.linspace(0, T, k + 1).astype(int)
    return np.array([a + int(np.argmax(s[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a])


def option_scores(F, q, O):
    """Midterm per-frame scores. F (T,d), q (d,), O (4,d) option text embeddings (all unit-norm)."""
    r = F @ q
    S = F @ O.T
    return {"relevance": r, "var_raw": S.var(1), "var_z": z(S, axis=0).var(1), "S": S}


def blend(rel, var, alpha=0.75):
    return alpha * z(rel) + (1 - alpha) * z(var)


# ---------------------------------------------------------------- selection geometry (analysis)
def geometry(secs, T, F=None, n_seg=32):
    """Coverage of n_seg equal segments, largest number of frames in any 60 s window, and mean
    pairwise cosine (redundancy) when features are given."""
    secs = np.sort(np.asarray(secs, int))
    out = {"coverage": len(set((secs * n_seg // max(T, 1)).tolist())) / n_seg,
           "burst60": int(max(((secs >= s) & (secs < s + 60)).sum() for s in secs)) if len(secs) else 0,
           "span_frac": float((secs.max() - secs.min()) / max(T, 1)) if len(secs) > 1 else 0.0}
    if F is not None and len(secs) > 1:
        G = F[secs] @ F[secs].T
        out["redundancy"] = float(G[np.triu_indices(len(secs), 1)].mean())
    return out
