"""Qualitative failure cases: a review list (results/failure_cases.md) and a figure for one case.

Cases are test questions the blend baseline gets wrong while uniform or the oracle set gets right.
For each: question, options, answer, every method's prediction, and the selected timestamps.
  python examples.py            # list + figure for the first case
  python examples.py --qid X    # figure for question X
"""
import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from analyze import ENC, FIG, OPT, RES, SERIES, INK2, savefig, style
from embed import EMB
from prep import META, frame_dir
from select_frames import scores

L = "ABCD"


def load():
    ev = pd.read_csv(os.path.join(RES, "eval.csv"))
    ev = ev[(ev.split == "test") & (ev.enc == ENC) & (ev.opt == OPT)]
    qs = pd.read_csv(os.path.join(META, "questions.csv")).set_index("question_id")
    alpha = open(os.path.join(RES, "alpha.txt")).read().strip()
    return ev, qs, f"blend_a{alpha}"


def cases(ev, B, n=8):
    piv = ev.pivot_table(index="question_id", columns=["method", "k"], values="correct")
    get = lambda m, k=16: piv.get((m, k), pd.Series(np.nan, index=piv.index))  # noqa: E731
    bad = piv[(get(B) == 0) & ((get("uniform") == 1) | (get("oracle") == 1))]
    # Prefer cases where the oracle succeeds (evidence exists) and variance also fails.
    rank = (get("oracle").reindex(bad.index).fillna(0) * 2 + (1 - get("var_raw").reindex(bad.index).fillna(1)))
    return list(rank.sort_values(ascending=False).index[:n])


def review_md(ev, qs, B, ids):
    out = ["# Flagged failure cases (blend baseline wrong; uniform or oracle right)\n",
           "Check whether the stated cause is right; pick one for the figure.\n"]
    for qid in ids:
        q = qs.loc[qid]
        opts = json.loads(q.options)
        out.append(f"\n## {qid} — {q.task_type} — video {q.videoID}\n\n**Q:** {q.question}\n")
        out += [f"- {L[i]}. {o}{'  ← answer' if i == q.answer_idx else ''}" for i, o in enumerate(opts)]
        out.append("\n| method | pred | p(answer) | frames (s) |\n|---|---|---|---|")
        for m, k in [("blind", 0), ("uniform", 16), ("relevance", 16), ("var_raw", 16), (B, 16), ("oracle", 16),
                     ("u8+top2_z", 16)]:
            r = ev[(ev.question_id == qid) & (ev.method == m) & (ev.k == k)]
            if r.empty:
                continue
            r = r.iloc[0]
            t = json.loads(r.times)
            out.append(f"| {m} | {L[r.pred]}{' ✓' if r.correct else ''} | {r['p' + L[q.answer_idx]]:.2f} | "
                       f"{', '.join(f'{x:.0f}' for x in t[:16])} |")
    open(os.path.join(RES, "failure_cases.md"), "w").write("\n".join(out) + "\n")


def figure(ev, qs, B, qid):
    q = qs.loc[qid]
    opts = json.loads(q.options)
    emb = np.load(os.path.join(EMB, f"{q.videoID}.npz"))
    T = np.load(os.path.join(META, "text_emb.npz"))
    sc = scores(emb[ENC], T[f"{ENC}/{qid}/q"], T[f"{ENC}/{qid}/{OPT}"])
    tm = emb["t"] / 60
    paths = sorted(glob.glob(os.path.join(frame_dir(q.videoID), "*.jpg")))
    row = lambda m, k=16: ev[(ev.question_id == qid) & (ev.method == m) & (ev.k == k)].iloc[0]  # noqa: E731

    def smooth(x, w=15):
        return np.convolve(x, np.ones(w) / w, mode="same")

    def zz(x):
        return (x - x.mean()) / (x.std() + 1e-8)

    fig = plt.figure(figsize=(6.9, 3.6))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.1, 0.9, 1.0], hspace=0.65, wspace=0.25)
    ax = fig.add_subplot(gs[0, :4])
    ax.plot(tm, smooth(zz(sc["relevance"])), color=SERIES[0], label="question relevance")
    ax.plot(tm, smooth(zz(sc["var_raw"])), color=SERIES[1], label="option variance")
    for m, y, c in [("uniform", -2.6, INK2), (B, -3.1, SERIES[1]), ("oracle", -3.6, SERIES[2])]:
        try:
            ax.scatter(np.array(json.loads(row(m).frames)) / 60, np.full(16, y), s=6, color=c, marker="|")
            ax.text(tm[-1] * 1.01, y, {"uniform": "uniform", B: "blend", "oracle": "oracle"}[m], fontsize=6,
                    va="center", color=c)
        except IndexError:
            pass
    ax.set_xlabel("time (min)")
    ax.set_ylabel("z-score (15 s mean)")
    ax.legend(loc="upper left", ncol=2, frameon=False, fontsize=6)
    ax.set_title("(a) per-frame scores and selected frames", loc="left")
    axp = fig.add_subplot(gs[0, 4:])
    meths = [m for m in [("blind", 0), ("uniform", 16), (B, 16), ("oracle", 16)]
             if not ev[(ev.question_id == qid) & (ev.method == m[0]) & (ev.k == m[1])].empty]
    w = 0.8 / len(meths)
    for j, (m, k) in enumerate(meths):
        r = row(m, k)
        axp.bar(np.arange(4) + j * w, [r[f"p{c}"] for c in L], width=w, color=[INK2, SERIES[0], SERIES[1], SERIES[2]][j],
                label={"blind": "blind", "uniform": "uniform", B: "blend", "oracle": "oracle"}[m])
    axp.set_xticks(np.arange(4) + 0.4 - w / 2, [f"{c}{'*' if i == q.answer_idx else ''}" for i, c in enumerate(L)])
    axp.set_ylabel("reader p(option)")
    axp.legend(frameon=False, fontsize=5.5)
    axp.set_title("(b) reader posterior", loc="left")
    # Thumbnails: top-variance frames (what the blend saw) vs top oracle-added frames.
    var_top = np.argsort(-sc["var_raw"])[:3]
    try:
        orc = [f for f in json.loads(row("oracle").frames) if f not in set(json.loads(row("uniform", 8).frames))][:3]
    except IndexError:
        orc = []
    for j, (f, lab, c) in enumerate([(f, "top variance", SERIES[1]) for f in var_top] +
                                    [(f, "oracle-added", SERIES[2]) for f in orc]):
        a = fig.add_subplot(gs[1, j])
        a.imshow(Image.open(paths[f]))
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(c), sp.set_linewidth(1.5)
        best = int(np.argmax(sc["S"][f]))
        a.set_title(f"{lab}\n{tm[f]:.1f} min, best opt {L[best]}", fontsize=5.5)
    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    txt = f"Q ({q.task_type}): {q.question}\n" + "\n".join(
        f"{L[i]}. {o}{'   (answer)' if i == q.answer_idx else ''}" for i, o in enumerate(opts))
    axt.text(0, 1, txt, va="top", fontsize=6, wrap=True)
    savefig(fig, FIG, "fig_example")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid")
    a = ap.parse_args()
    style()
    ev, qs, B = load()
    ids = cases(ev, B)
    review_md(ev, qs, B, ids)
    if a.qid or ids:
        figure(ev, qs, B, a.qid or ids[0])
    print("cases:", ids)


if __name__ == "__main__":
    main()
