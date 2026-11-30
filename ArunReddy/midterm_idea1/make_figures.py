"""Report-ready figures (results/report/fig*.pdf|png) and LaTeX tables (results/report/tab*.tex).

Fig 1  main test accuracy with 95% CIs: references, the proposal baseline, and the diagnosed fixes
Fig 2  diagnosis: (a) temporal coverage, (b) evidence found vs. answered, (c) what top-variance frames vote for
Fig 3  headroom on probe questions: (a) error decomposition, (b) accuracy incl. reader-scored and oracle
Fig 4  qualitative failure case: frame positions per method, frames, and reader posterior
  python make_figures.py [--qid 856-3]
"""
import argparse
import glob
import json
import os
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from analyze import CATEGORY, ENC, INK2, OPT, RES, SERIES, boot, savefig, style
from embed import EMB
from prep import META, frame_dir
from select_frames import scores

OUT = os.path.join(RES, "report")
INK, GRID, GRAY = "#0b0b0b", "#e4e3df", "#8a8984"
REF, BASE, FIX = GRAY, SERIES[1], SERIES[0]          # reference / proposal baseline / diagnosed fix
L = "ABCD"
W1, W2 = 3.25, 6.75                                  # ICML column and page widths (in)


def load():
    ev = pd.read_csv(os.path.join(RES, "eval.csv"))
    ev = ev[ev.split == "test"]
    ev["category"] = ev.task_type.map(CATEGORY)
    a = open(os.path.join(RES, "alpha.txt")).read().strip()
    return ev, f"blend_a{a}", a


def get(ev, m, k, opt=OPT):
    d = ev[(ev.method == m) & (ev.k == k) & (ev.opt == opt) & (ev.enc == ENC)]
    return d.set_index("question_id")


def mcnemar(a, b):
    q = a.index.intersection(b.index)
    x, y = a.loc[q, "correct"], b.loc[q, "correct"]
    n01, n10 = int(((x == 0) & (y == 1)).sum()), int(((x == 1) & (y == 0)).sum())
    n = n01 + n10
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(n01, n10) + 1)) / 2 ** n) if n else 1.0


def nframes(ev):
    return {v: len(glob.glob(os.path.join(frame_dir(v), "*.jpg"))) for v in ev.videoID.unique()}


def coverage(d, T):
    cov, dup = [], []
    for fr, v in zip(d.frames, d.videoID):
        f = np.sort(np.array(json.loads(fr)))
        cov.append(len(np.unique(f * 16 // T[v])) / 16)
        dup.append(float(np.mean(np.diff(f) <= 2)))
    return np.mean(cov), np.mean(dup)


# ------------------------------------------------------------------ methods shown in Fig 1 / Table 1
def rows(B, a):
    return [
        ("References", "Frozen VLM, no frames", "blind", 0, OPT, REF),
        ("References", "Uniform", "uniform", 16, OPT, REF),
        ("References", "Question relevance", "relevance", 16, OPT, REF),
        ("Proposal baseline", "Option variance", "var_raw", 16, OPT, BASE),
        ("Proposal baseline", f"Blend (α={a})", B, 16, OPT, BASE),
        ("Diagnosed fixes", "Variance + spread", "var_raw+spread", 16, OPT, FIX),
        ("Diagnosed fixes", "Variance, option text only", "var_raw", 16, "opt_only", FIX),
        ("Diagnosed fixes", "Segment-strat. variance (z), option only", "seg:var_z", 16, "opt_only", FIX),
        ("Diagnosed fixes", f"Blend (α={a}) + spread", f"{B}+spread", 16, OPT, FIX),
    ]


def fig1(ev, B, a):
    R = rows(B, a)
    fig, ax = plt.subplots(figsize=(W1, 2.9))
    # top-to-bottom order, with a small gap between groups
    gaps = np.cumsum([0] + [0.6 if R[i][0] != R[i - 1][0] else 0 for i in range(1, len(R))])
    y = -(np.arange(len(R)) + gaps)
    y = y - y.min()
    uni = get(ev, "uniform", 16).correct.mean()
    ax.axvline(uni, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=0)
    for yi, (grp, lab, m, k, opt, c) in zip(y, R):
        d = get(ev, m, k, opt)
        mu, lo, hi = boot(d.correct)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter([mu], [yi], s=26, color=c, zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(hi + 0.012, yi, f"{mu * 100:.1f}", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y, [r[1] for r in R], fontsize=6.5)
    ax.set_xlim(0.25, 0.68)
    ax.set_ylim(-0.6, y.max() + 0.6)
    ax.set_xlabel("Test accuracy (120 questions), 95% bootstrap CI\n(dashed: uniform)", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], color=c, lw=2, marker="o", ms=4) for c in (REF, BASE, FIX)],
              ["reference", "proposal baseline", "diagnosed fix"], fontsize=5.5, frameon=False, ncol=3,
              loc="lower center", bbox_to_anchor=(0.35, 1.0), handlelength=1.5, columnspacing=1.0)
    savefig(fig, OUT, "fig1_main")


def fig2(ev, B):
    T = nframes(ev)
    meths = [("Unif.", "uniform", REF), ("Relev.", "relevance", REF), ("Var.", "var_raw", BASE),
             ("Blend", B, BASE), ("Var.\n+spr.", "var_raw+spread", FIX), ("Blend\n+spr.", f"{B}+spread", FIX)]
    cov = [coverage(get(ev, m, 16), T) for _, m, _ in meths]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 1.9), gridspec_kw={"width_ratios": [1.5, 1.15, 0.8], "wspace": 0.45})
    ax = axs[0]
    x = np.arange(len(meths))
    w = 0.38
    b1 = ax.bar(x - w / 2 - 0.01, [c[0] for c in cov], w, color=[c for *_, c in meths])
    b2 = ax.bar(x + w / 2 + 0.01, [c[1] for c in cov], w, color=[c for *_, c in meths], alpha=0.45, hatch="////",
                edgecolor="white", linewidth=0)
    for b, v in list(zip(b1, [c[0] for c in cov])) + list(zip(b2, [c[1] for c in cov])):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.5, color=INK)
    ax.set_xticks(x, [n for n, *_ in meths], fontsize=6)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Fraction")
    ax.set_title("(a) Segments covered (solid), near-\nduplicate frames ≤2 s (hatched)", loc="left", fontsize=7)
    ax.grid(axis="x", visible=False)

    # (b) evidence found vs answered
    pr = pd.read_csv(os.path.join(RES, "probe.csv"))
    cand = pr[pr.frame >= 0]
    evid = cand[cand.e > 0.5].groupby("question_id").frame.apply(list)
    ax = axs[1]
    mb = [("Unif.", "uniform", REF), ("Relev.", "relevance", REF), ("Var.", "var_raw", BASE), ("Blend", B, BASE)]
    hit, acc = [], []
    for _, m, _ in mb:
        d = get(ev, m, 16)
        d = d[d.index.isin(evid.index)]
        hit.append(np.mean([any(abs(f - e) <= 3 for f in json.loads(fr) for e in evid[q])
                            for q, fr in zip(d.index, d.frames)]))
        acc.append(d.correct.mean())
    x = np.arange(len(mb))
    b1 = ax.bar(x - w / 2 - 0.01, hit, w, color=[c for *_, c in mb])
    b2 = ax.bar(x + w / 2 + 0.01, acc, w, color=[c for *_, c in mb], alpha=0.45, hatch="////", edgecolor="white",
                linewidth=0)
    for b, v in list(zip(b1, hit)) + list(zip(b2, acc)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.5, color=INK)
    ax.set_xticks(x, [n for n, *_ in mb], fontsize=6)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"(b) Picked an evidence frame (solid)\nvs. correct (hatched), n={len(evid)}",
                 loc="left", fontsize=7)
    ax.grid(axis="x", visible=False)

    # (c) what top-variance frames vote for
    dg = pd.read_csv(os.path.join(RES, "tables", "diagnose_scores.csv"), index_col=0).iloc[:, 0]
    ax = axs[2]
    vals = [dg["top-var vote = answer"], dg["top-var vote = odd-one-out"]]
    bars = ax.bar([0, 1], vals, 0.6, color=[BASE, BASE])
    bars[1].set_hatch("////")
    bars[1].set_alpha(0.45)
    ax.axhline(0.25, color=INK2, lw=0.8, ls=(0, (3, 2)))
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.5)
    ax.set_xticks([0, 1], ["correct\nanswer", "textual\nodd-one-out"], fontsize=6)
    ax.set_ylim(0, 0.45)
    ax.set_title("(c) Top-16 variance frames\nvote for (dashed: chance)", loc="left", fontsize=7)
    ax.grid(axis="x", visible=False)
    savefig(fig, OUT, "fig2_diagnosis")
    return cov, hit, acc


def fig3(ev, B):
    t = pd.read_csv(os.path.join(RES, "tables", "table_rq1.csv")).set_index("category")
    order = ["prior-solvable", "solved by uniform frames", "evidence-limited", "reader-limited"]
    cols = [GRAY, SERIES[0], SERIES[2], SERIES[1]]
    fig, axs = plt.subplots(1, 2, figsize=(W2, 1.75), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.55})
    ax = axs[0]
    idx = ["All", "Perception", "Reasoning", "Synopsis"]
    left = np.zeros(len(idx))
    for c, col in zip(order, cols):
        v = t.loc[idx, c].to_numpy()
        ax.barh(idx[::-1], v[::-1], left=left[::-1], color=col, height=0.62, edgecolor="white", linewidth=1.5, label=c)
        for yi, (l0, vi) in enumerate(zip(left[::-1], v[::-1])):
            if vi >= 0.08:
                ax.text(l0 + vi / 2, yi, f"{vi * 100:.0f}", ha="center", va="center", fontsize=5.5,
                        color="white" if col != GRAY else INK)
        left += v
    ax.set_yticks(range(len(idx)), [f"{i} (n={int(t.loc[i, 'n'])})" for i in idx[::-1]], fontsize=6)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of probe questions (bar labels in %)")
    ax.legend(ncol=2, fontsize=5.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.38))
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Where accuracy is lost", loc="left", fontsize=7)

    pq = pd.read_csv(os.path.join(RES, "probe.csv")).question_id.unique()
    ms = [("Blind", "blind", 0, REF), ("Uniform-8", "uniform", 8, REF), ("Uniform-16", "uniform", 16, REF),
          ("Blend", B, 16, BASE), ("U8 + 8 random", "probe_random", 16, FIX),
          ("U8 + 8 reader-scored", "probe_entropy", 16, FIX), ("Oracle", "oracle", 16, SERIES[2])]
    ax = axs[1]
    y = np.arange(len(ms))[::-1]
    for yi, (lab, m, k, c) in zip(y, ms):
        d = get(ev, m, k)
        d = d[d.index.isin(pq)]
        mu, lo, hi = boot(d.correct)
        ax.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.scatter([mu], [yi], s=22, color=c, zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(hi + 0.012, yi, f"{mu * 100:.1f}", va="center", fontsize=6)
    ax.set_yticks(y, [m[0] for m in ms], fontsize=6)
    ax.set_xlim(0.2, 0.92)
    ax.set_xlabel(f"Accuracy on the {len(pq)} probe questions, 95% CI")
    ax.grid(axis="y", visible=False)
    ax.set_title("(b) Headroom: oracle vs. answer-free selection", loc="left", fontsize=7)
    savefig(fig, OUT, "fig3_headroom")


def fig4(ev, B, qid):
    qs = pd.read_csv(os.path.join(META, "questions.csv")).set_index("question_id")
    q = qs.loc[qid]
    opts = json.loads(q.options)
    paths = sorted(glob.glob(os.path.join(frame_dir(q.videoID), "*.jpg")))
    Tn = len(paths)
    emb = np.load(os.path.join(EMB, f"{q.videoID}.npz"))
    TE = np.load(os.path.join(META, "text_emb.npz"))
    sc = scores(emb[ENC], TE[f"{ENC}/{qid}/q"], TE[f"{ENC}/{qid}/{OPT}"])
    ms = [("Uniform", "uniform", REF), ("Relevance", "relevance", REF), ("Variance", "var_raw", BASE),
          ("Blend", B, BASE), ("Blend + spread", f"{B}+spread", FIX), ("Oracle", "oracle", SERIES[2])]
    row = {m: get(ev, m, 16).loc[qid] for _, m, _ in ms}

    fig = plt.figure(figsize=(W2, 2.7))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.3, 0.62, 0.16], hspace=0.5, wspace=0.18,
                          left=0.155, right=0.99, top=0.93, bottom=0.02)
    ax = fig.add_subplot(gs[0, :4])
    labels = []
    for i, (lab, m, c) in enumerate(ms[::-1]):
        f = np.array(json.loads(row[m].frames)) / 60
        ax.scatter(f, np.full(len(f), i), marker="|", s=90, color=c, linewidths=1.6)
        r = row[m]
        labels.append(f"{lab}  p={r['p' + L[q.answer_idx]]:.2f}" + (" ✓" if r.correct else " ✗"))
    ax.set_yticks(range(len(ms)), labels, fontsize=6)
    ax.set_xlim(0, Tn / 60)
    ax.set_ylim(-0.7, len(ms) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.set_title("(a) Frames selected (k=16), time in min; p = VLM's p(answer)", loc="left", fontsize=7)

    axp = fig.add_subplot(gs[0, 4:])
    show = [("Uniform", "uniform", REF), ("Variance", "var_raw", BASE), ("Oracle", "oracle", SERIES[2])]
    w = 0.26
    for j, (lab, m, c) in enumerate(show):
        r = row[m]
        axp.bar(np.arange(4) + (j - 1) * w, [r[f"p{x}"] for x in L], w, color=c, label=lab)
    axp.set_xticks(range(4), [f"{x}{' (ans.)' if i == q.answer_idx else ''}" for i, x in enumerate(L)], fontsize=6)
    axp.set_ylim(0, 1)
    axp.legend(fontsize=5.5, frameon=False, loc="upper left")
    axp.grid(axis="x", visible=False)
    axp.set_title("(b) VLM posterior p(option)", loc="left", fontsize=7)

    var_f = np.array(json.loads(row["var_raw"].frames))
    var_show = var_f[np.linspace(0, len(var_f) - 1, 3).astype(int)]
    u8 = set(json.loads(get(ev, "uniform", 8).loc[qid].frames))
    orc = [f for f in json.loads(row["oracle"].frames) if f not in u8]
    orc_show = [orc[i] for i in np.linspace(0, len(orc) - 1, 3).astype(int)]
    for j, (f, lab, c) in enumerate([(f, "variance pick", BASE) for f in var_show] +
                                    [(f, "oracle-added", SERIES[2]) for f in orc_show]):
        a = fig.add_subplot(gs[1, j])
        a.imshow(Image.open(paths[f]))
        a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True), sp.set_color(c), sp.set_linewidth(1.8)
        best = int(np.argmax(sc["S"][f]))
        a.set_title(f"{'(c) ' if j == 0 else ''}{lab} {f // 60}:{f % 60:02d}\nbest option {L[best]}",
                    fontsize=5.5, pad=2)
    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    txt = f"Q ({q.task_type}): {q.question}\n" + "    ".join(
        f"{L[i]}. {o}{' (answer)' if i == q.answer_idx else ''}" for i, o in enumerate(opts))
    axt.text(-0.18, 1.0, txt, va="top", fontsize=6, transform=axt.transAxes)
    savefig(fig, OUT, f"fig4_example_{qid}")


# ------------------------------------------------------------------ LaTeX tables
def pct(x):
    return f"{100 * x:.1f}"


def tab_main(ev, B, a):
    R = rows(B, a)
    uni, var = get(ev, "uniform", 16), get(ev, "var_raw", 16)
    T = nframes(ev)
    L_ = [r"\begin{table*}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{3.5pt}",
          r"\caption{Video-MME long, test split (120 questions, 40 videos), $k{=}16$ frames, frozen VLM (Qwen2.5-VL-3B). "
          r"Accuracy (\%) with 95\% bootstrap CI; Perc./Reas./Syn. are Video-MME's three categories (n=25/76/19). "
          r"$p_U$, $p_V$: exact McNemar test against uniform and against option variance. Cov.: fraction of the 16 "
          r"equal video segments that contain a selected frame. Fixes were evaluated on test after the diagnosis and "
          r"are diagnostic ablations, not tuned methods.}",
          r"\label{tab:idea1-main}",
          r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
          r"Method & Acc. [95\% CI] & Perc. & Reas. & Syn. & $p_U$ & $p_V$ & Cov. \\", r"\midrule"]
    last = None
    for grp, lab, m, k, opt, _ in R:
        d = get(ev, m, k, opt)
        mu, lo, hi = boot(d.correct)
        if last and grp != last:
            L_.append(r"\midrule")
        last = grp
        cat = [d[d.category == c].correct.mean() for c in ["Perception", "Reasoning", "Synopsis"]]
        pU = "--" if m == "uniform" and opt == OPT else f"{mcnemar(uni, d):.2f}"
        pV = "--" if m == "var_raw" and opt == OPT else f"{mcnemar(var, d):.3f}" if m != "blind" else "--"
        cv = "--" if m == "blind" else f"{coverage(d, T)[0]:.2f}"
        name = lab.replace("α", r"$\alpha$")
        if m == B and opt == OPT:
            name = r"\textbf{" + name + r"} (baseline)"
        L_.append(f"{name} & {pct(mu)} [{pct(lo)}, {pct(hi)}] & {pct(cat[0])} & {pct(cat[1])} & {pct(cat[2])} & "
                  f"{pU} & {pV} & {cv} \\\\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(OUT, "tab1_main.tex"), "w").write("\n".join(L_) + "\n")


def tab_ablation(ev, B, a):
    items = [("Option variance (raw), proposal", "var_raw", OPT), ("Variance, option-centred", "var_centred", OPT),
             ("Variance, option z-scored (debiased)", "var_z", OPT), ("Top-2 option margin", "margin", OPT),
             ("Max option similarity", "max_opt", OPT), ("Mean option similarity", "mean_opt", OPT),
             ("Per-option retrieval", "per_option", OPT),
             ("Variance, question-first template", "var_raw", "opt_tmpl"),
             ("Segment-strat. relevance", "seg:relevance", OPT), (f"Segment-strat. blend", f"seg:{B}", OPT),
             ("Segment-strat. variance (z)", "seg:var_z", OPT), ("Segment-strat. max option (z)", "seg:maxopt_z", OPT)]
    uni = get(ev, "uniform", 16)
    L_ = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\caption{Ablations of the selection score (test, $k{=}16$, 120 questions). Margin: mean of "
          r"$\log p(o^*)-\max_{o\neq o^*}\log p(o)$ under the frozen VLM. $p_U$: McNemar vs.\ uniform (47.5\%).}",
          r"\label{tab:idea1-ablation}", r"\begin{tabular}{@{}lccc@{}}", r"\toprule",
          r"Score & Acc. (\%) & Margin & $p_U$ \\", r"\midrule"]
    for lab, m, opt in items:
        d = get(ev, m, 16, opt)
        if d.empty:
            continue
        L_.append(f"{lab} & {pct(d.correct.mean())} & {d.margin.mean():+.2f} & {mcnemar(uni, d):.2f} \\\\")
        if m == "per_option":
            L_.append(r"\midrule")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "tab2_ablation.tex"), "w").write("\n".join(L_) + "\n")


def tab_diag(cov, hit, acc, dev_txt):
    dg = pd.read_csv(os.path.join(RES, "tables", "diagnose_scores.csv"), index_col=0).iloc[:, 0]
    r2 = pd.read_csv(os.path.join(RES, "tables", "table_rq2.csv")).set_index("score")
    src = pd.read_csv(os.path.join(RES, "tables", "table_rq2_source.csv")).set_index("source")
    pr = pd.read_csv(os.path.join(RES, "probe.csv"))
    cand = pr[pr.frame >= 0]
    L_ = [r"\begin{table}[t]", r"\centering", r"\small", r"\setlength{\tabcolsep}{4pt}",
          r"\caption{Diagnostics of option-variance selection (test). Top: properties of the score. Bottom: the "
          r"VLM-grounded evidence value $e(f)$ of probed frames (60 questions, 32 candidates each), and how well "
          r"cheap scores rank it.}",
          r"\label{tab:idea1-diag}", r"\begin{tabular}{@{}lc@{}}", r"\toprule", r"Quantity & Value \\", r"\midrule",
          f"Spearman(variance, question relevance), mean over questions & {dg['rho(var,relevance)']:+.2f} \\\\",
          f"Relevance z-score of the top-16 variance frames & {dg['relevance z of top-var frames']:+.2f} \\\\",
          f"Top-16 variance frames vote for the answer (chance 0.25) & {dg['top-var vote = answer']:.2f} \\\\",
          f"Top-16 variance frames vote for the textual odd-one-out & {dg['top-var vote = odd-one-out']:.2f} \\\\",
          r"\midrule",
          f"Mean $e(f)$: top relevance / top variance / random frames & {src.loc['relevance', 'mean_e']:.3f} / "
          f"{src.loc['var_raw', 'mean_e']:.3f} / {src.loc['random', 'mean_e']:.3f} \\\\",
          f"Share of candidates with $e(f)>0.5$ (helpful) / $<-0.5$ (misleading) & "
          f"{(cand.e > 0.5).mean():.2f} / {(cand.e < -0.5).mean():.2f} \\\\",
          f"Spearman($e(f)$, relevance) / (variance) / (top-2 margin) & {r2.loc['Question relevance', 'mean per-question Spearman']:+.2f} / "
          f"{r2.loc['Option variance', 'mean per-question Spearman']:+.2f} / {r2.loc['Top-2 option margin', 'mean per-question Spearman']:+.2f} \\\\",
          f"AUC for $e(f)>0.5$: relevance / variance / max option & {r2.loc['Question relevance', 'AUC (e>0.5)']:.2f} / "
          f"{r2.loc['Option variance', 'AUC (e>0.5)']:.2f} / {r2.loc['Max option sim.', 'AUC (e>0.5)']:.2f} \\\\",
          r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, "tab3_diagnostics.tex"), "w").write("\n".join(L_) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qid", default="856-3")
    args = ap.parse_args()
    style()
    os.makedirs(OUT, exist_ok=True)
    ev, B, a = load()
    fig1(ev, B, a)
    cov, hit, acc = fig2(ev, B)
    fig3(ev, B)
    fig4(ev, B, args.qid)
    tab_main(ev, B, a)
    tab_ablation(ev, B, a)
    tab_diag(cov, hit, acc, open(os.path.join(RES, "alpha_dev.txt")).read())
    print("written:", sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
