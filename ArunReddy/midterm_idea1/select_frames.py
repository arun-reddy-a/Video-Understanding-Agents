"""Frame selectors over cached 1 fps embeddings. All return sorted (chronological) frame indices.

F: (T, d) unit-norm frame embeddings, q: (d,) question embedding, O: (4, d) option embeddings.
"""
import numpy as np


def z(x, axis=None):
    return (x - x.mean(axis=axis, keepdims=True)) / (x.std(axis=axis, keepdims=True) + 1e-8)


def topk(score, k, exclude=()):
    s = np.asarray(score, dtype=float).copy()
    s[list(exclude)] = -np.inf
    return np.sort(np.argsort(-s, kind="stable")[:k])


def uniform(T, k):
    return np.unique(((np.arange(k) + 0.5) * T / k).astype(int))


def scores(F, q, O):
    """Every per-frame score used by the selectors."""
    F, q, O = F.astype(np.float32), q.astype(np.float32), O.astype(np.float32)
    r = F @ q
    S = F @ O.T                                   # (T, 4) frame-option similarity
    Sc = S - S.mean(0, keepdims=True)             # option mean removed (Assignment 2 variant)
    Sz = z(S, axis=0)                             # option z-scored over the video (debiased)
    srt = np.sort(S, axis=1)
    return {
        "relevance": r,
        "mean_opt": S.mean(1),
        "max_opt": S.max(1),
        "var_raw": S.var(1),                      # proposal: variance across option scores
        "var_centred": Sc.var(1),
        "var_z": Sz.var(1),
        "margin": srt[:, -1] - srt[:, -2],        # gap between the two best-matching options
        "S": S, "Sz": Sz,
    }


def per_option(S, k):
    """Equal-budget per-option retrieval: round-robin over options, each taking its best unused frame."""
    order = [list(np.argsort(-S[:, j])) for j in range(S.shape[1])]
    chosen, j = [], 0
    while len(chosen) < min(k, S.shape[0]):
        while order[j][0] in chosen:
            order[j].pop(0)
        chosen.append(order[j].pop(0))
        j = (j + 1) % S.shape[1]
    return np.sort(chosen)


def blend(sc, alpha, var="var_raw"):
    """Proposal baseline: alpha * z(relevance) + (1 - alpha) * z(variance)."""
    return alpha * z(sc["relevance"]) + (1 - alpha) * z(sc[var])


def smooth(x, w=9):
    return np.convolve(x, np.ones(w) / w, mode="same")


def stratified(score, T, k):
    """Split the video into k equal segments and take the best (smoothed) frame in each."""
    s = smooth(np.asarray(score, dtype=float))
    edges = np.linspace(0, T, k + 1).astype(int)
    return np.array([a + int(np.argmax(s[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a])


def score_of(method, sc):
    if method == "maxopt_z":                      # strongest option match relative to that option's baseline
        return sc["Sz"].max(1)
    if method.startswith("blend_a"):
        parts = method[len("blend_a"):].split("_", 1)
        return blend(sc, float(parts[0]), parts[1] if len(parts) > 1 else "var_raw")
    return sc[method]


def select(method, F, q, O, k):
    """method names: uniform, relevance, mean_opt, max_opt, per_option, var_raw, var_centred, var_z,
    margin, blend_a<alpha>[_<var>]; a "+spread" suffix keeps chosen frames >= T/(2k) apart."""
    T = len(F)
    if method == "uniform":
        return uniform(T, k)
    sc = scores(F, q, O)
    if method == "per_option":
        return per_option(sc["S"], k)
    if method.startswith("seg:"):
        return stratified(score_of(method[len("seg:"):], sc), T, k)
    if method.endswith("+spread"):
        return np.sort(spread_topk(score_of(method[:-len("+spread")], sc), k, (), max(1, T // (2 * k))))
    return topk(score_of(method, sc), k)


def spread_topk(score, k, exclude_idx=(), min_gap=4):
    """Greedy top-k with a minimum temporal gap (in frames = seconds at 1 fps) to any chosen
    or excluded frame. Used only by the two-step (belief-targeted) pilot and its controls."""
    taken = list(exclude_idx)
    out = []
    for i in np.argsort(-np.asarray(score, dtype=float), kind="stable"):
        if all(abs(int(i) - j) >= min_gap for j in taken):
            out.append(int(i))
            taken.append(int(i))
            if len(out) == k:
                break
    return np.array(out, dtype=int)
