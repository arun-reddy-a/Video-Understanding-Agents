"""Tables and figures for the Idea 1 midterm section, from results/eval.csv and results/probe.csv.

Writes results/tables/*.csv (+ a combined summary.md) and results/figures/*.{pdf,png}.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_assignment_2"))
from common import INK2, SERIES, savefig, style  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
TAB = os.path.join(RES, "tables")
FIG = os.path.join(RES, "figures")
META = os.path.join(HERE, "meta")
ENC, OPT = "siglip", "opt_first"

# Video-MME's own three top-level categories.
CATEGORY = {
    "Temporal Perception": "Perception", "Spatial Perception": "Perception",
    "Attribute Perception": "Perception", "Action Recognition": "Perception",
    "Object Recognition": "Perception", "OCR Problems": "Perception",
    "Counting Problem": "Reasoning", "Temporal Reasoning": "Reasoning", "Spatial Reasoning": "Reasoning",
    "Action Reasoning": "Reasoning", "Object Reasoning": "Reasoning",
    "Information Synopsis": "Synopsis",
}
NAMES = {
    "blind": "Blind reader (no frames)", "uniform": "Uniform", "relevance": "Question relevance",
    "mean_opt": "Mean option sim.", "max_opt": "Max option sim.", "per_option": "Per-option retrieval",
    "var_raw": "Option variance", "var_centred": "Variance (option-centred)",
    "var_z": "Variance (option z-scored)", "margin": "Top-2 option margin", "oracle": "Oracle (probe)",
    "u8+relevance": "U8 + relevance", "u8+var_z": "U8 + static contrast (4 options)",
    "u8+top2_raw": "U8 + top-2 contrast (raw)", "u8+top2_z": "U8 + top-2 contrast (debiased)",
    "maxopt_z": "Max option match (z-scored)", "probe_random": "U8 + 8 random probed candidates",
    "probe_entropy": "U8 + 8 reader-scored (entropy drop)", "probe_top2": "U8 + 8 reader-scored (top-2 shift)",
}
md = []


def name(m):
    if m.startswith("seg:"):
        return "Segment-stratified " + name(m[len("seg:"):]).lower()
    if m.endswith("+spread"):
        return name(m[:-len("+spread")]) + " + spread"
    if m.startswith("blend_a"):
        rest = m[len("blend_a"):].split("_", 1)
        return f"Blend a={rest[0]}" + (f" ({rest[1]})" if len(rest) > 1 else "")
    return NAMES.get(m, m)


def boot(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x))).mean(1)
    return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


def mcnemar(a, b):
    """Exact McNemar on paired 0/1 vectors."""
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    return binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0, n01, n10


def emit(title, df, fname):
    os.makedirs(TAB, exist_ok=True)
    df.to_csv(os.path.join(TAB, fname), index=False)
    md.append(f"\n## {title}\n\n" + df.to_markdown(index=False, floatfmt=".3f"))


def acc_table(ev, methods, ref="uniform", ref_k=None):
    rows = []
    for m, k in methods:
        d = ev[(ev.method == m) & (ev.k == k)]
        if d.empty:
            continue
        mu, lo, hi = boot(d.correct)
        row = {"method": name(m), "k": k, "n": len(d), "acc": mu, "ci_lo": lo, "ci_hi": hi}
        for c in ["Perception", "Reasoning", "Synopsis"]:
            row[c] = d[d.category == c].correct.mean()
        row["Counting"] = d[d.task_type == "Counting Problem"].correct.mean()
        row["Temporal R."] = d[d.task_type == "Temporal Reasoning"].correct.mean()
        r = ev[(ev.method == ref) & (ev.k == (ref_k if ref_k is not None else k))]
        j = d.merge(r[["question_id", "correct"]], on="question_id", suffixes=("", "_ref"))
        if m != ref and len(j):
            p, n01, n10 = mcnemar(j.correct_ref.to_numpy(), j.correct.to_numpy())
            row.update({"vs_uniform_p": p, "wins": n01, "losses": n10})
        row.update({"mean_margin": d.margin.mean(), "tokens": d.n_tok.mean(), "sel_ms": d.sel_ms.mean(),
                    "read_ms": d.read_ms.mean()})
        rows.append(row)
    return pd.DataFrame(rows)


def odd_one_out(qs):
    """Option whose text embedding is least similar to the other three (Assignment 2 definition)."""
    T = np.load(os.path.join(META, "text_emb.npz"))
    out = {}
    for qid in qs.question_id:
        E = T[f"{ENC}/{qid}/opt_only"].astype(np.float32)
        C = E @ E.T
        np.fill_diagonal(C, np.nan)
        out[qid] = int(np.nanmean(C, 1).argmin())
    return out


def coverage(frames, T, k):
    f = np.array(json.loads(frames))
    if len(f) == 0:
        return np.nan, np.nan
    seg = len(np.unique((f * k // max(T, 1)).astype(int)))
    near_dup = float(np.mean(np.diff(np.sort(f)) <= 2)) if len(f) > 1 else 0.0
    return seg / k, near_dup


def main():
    style()
    os.makedirs(FIG, exist_ok=True)
    ev = pd.read_csv(os.path.join(RES, "eval.csv"))
    ev["category"] = ev.task_type.map(CATEGORY)
    alpha = open(os.path.join(RES, "alpha.txt")).read().strip()
    B = f"blend_a{alpha}"
    md.append(f"# Idea 1 midterm results\n\nalpha* (dev) = {alpha}\n\n```\n"
              + open(os.path.join(RES, "alpha_dev.txt")).read() + "```")
    dev = ev[(ev.split == "dev") & (ev.enc == ENC) & (ev.opt == OPT)]
    test = ev[(ev.split == "test") & (ev.enc == ENC) & (ev.opt == OPT)]
    emit("Dev split (alpha tuning, k=16)", acc_table(dev, [("blind", 0)] + [(m, 16) for m in sorted(
        dev.method.unique()) if m != "blind"]), "dev.csv")

    # ---- Table 1: main test results
    main_m = [("blind", 0)] + [(m, 16) for m in
                               ["uniform", "relevance", "mean_opt", "max_opt", "per_option", "var_raw", B]]
    main_m += [(m, 8) for m in ["uniform", "relevance", "var_raw", B]]
    emit("Table 1: test accuracy (Video-MME long, Qwen2.5-VL-3B reader, SigLIP selector)", acc_table(test, main_m),
         "table1_main.csv")

    # ---- Table 2: ablations
    abl = [(m, 16) for m in ["var_raw", "var_centred", "var_z", "margin"]]
    abl += [(f"blend_a{a}", 16) for a in ["0.0", "0.25", "0.5", "0.75", "1.0"]] + [(f"{B}_var_z", 16)]
    t2 = acc_table(test, abl)
    parts = [t2]
    for opt, tag in [("opt_tmpl", "question-first template"), ("opt_only", "option text only")]:
        oo = ev[(ev.split == "test") & (ev.opt == opt) & (ev.enc == ENC)]
        t = acc_table(pd.concat([oo, test[test.method == "uniform"]]), [("var_raw", 16), (B, 16)])
        if len(t):
            t["method"] = t.method + f" [{tag}]"
            parts.append(t)
    emit("Table 2: ablations (test, k=16)", pd.concat(parts), "table2_ablation.csv")

    # ---- Failure analysis: odd-one-out bias, temporal coverage
    ooo = odd_one_out(test.drop_duplicates("question_id"))
    nframes = {v: len(glob.glob(os.path.join(HERE, "data", "frames", v, "*.jpg")))
               for v in test.videoID.unique()}
    rows = []
    for m in ["uniform", "relevance", "mean_opt", "max_opt", "per_option", "var_raw", "var_centred", "var_z",
              "margin", B]:
        d = test[(test.method == m) & (test.k == 16)].copy()
        if d.empty:
            continue
        d["ooo"] = d.question_id.map(ooo)
        wrong = d[d.correct == 0]
        cov = np.array([coverage(f, nframes[v], 16) for f, v in zip(d.frames, d.videoID)])
        rows.append({"method": name(m), "pred=odd-one-out (all)": (d.pred == d.ooo).mean(),
                     "pred=odd-one-out (errors)": (wrong.pred == wrong.ooo).mean(),
                     "answer=odd-one-out": (d.answer == d.ooo).mean(),
                     "segment coverage (of 16)": np.nanmean(cov[:, 0]),
                     "near-duplicate rate": np.nanmean(cov[:, 1])})
    emit("Failure analysis: text odd-one-out bias and temporal coverage (test, k=16)", pd.DataFrame(rows),
         "failure_bias_coverage.csv")

    # Do frames help at all? flips relative to the blind reader, per category
    bl = test[test.method == "blind"][["question_id", "correct", "category", "task_type"]]
    rows = []
    for m in ["uniform", "var_raw", B]:
        d = test[(test.method == m) & (test.k == 16)][["question_id", "correct"]]
        j = bl.merge(d, on="question_id", suffixes=("_blind", ""))
        for c, g in [("All", j)] + list(j.groupby("category")):
            rows.append({"method": name(m), "category": c, "n": len(g), "blind acc": g.correct_blind.mean(),
                         "acc": g.correct.mean(), "frames fix": ((g.correct_blind == 0) & (g.correct == 1)).mean(),
                         "frames break": ((g.correct_blind == 1) & (g.correct == 0)).mean()})
    emit("Language prior: blind vs. with frames (test, k=16)", pd.DataFrame(rows), "failure_prior.csv")

    # ---- RQ3: belief-targeted two-step pilot
    loop_m = [("uniform", 8), ("uniform", 16), ("u8+relevance", 16), ("u8+var_z", 16), ("u8+top2_raw", 16),
              ("u8+top2_z", 16)]
    t3 = acc_table(test, loop_m, ref="uniform", ref_k=16)
    u8 = test[(test.method == "uniform") & (test.k == 8)].set_index("question_id")
    if len(u8):
        p0 = u8[["pA", "pB", "pC", "pD"]].to_numpy()
        top2 = np.argsort(-p0, 1)[:, :2]
        in_top2 = (top2 == u8.answer.to_numpy()[:, None]).any(1)
        hi = u8.entropy > u8.entropy.median()
        extra = []
        for m, k in loop_m:
            d = test[(test.method == m) & (test.k == k)]
            if d.empty:
                continue
            d = d.set_index("question_id").reindex(u8.index)
            extra.append({"acc | uncertain half": d.correct[hi.to_numpy()].mean(),
                          "acc | confident half": d.correct[~hi.to_numpy()].mean(),
                          "fixed vs U8": ((u8.correct == 0) & (d.correct == 1)).mean(),
                          "broken vs U8": ((u8.correct == 1) & (d.correct == 0)).mean()})
        t3 = pd.concat([t3.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
        md.append(f"\nAnswer in reader's top-2 after uniform-8: {in_top2.mean():.3f} (n={len(u8)})")
    emit("RQ3 pilot: belief-targeted second look (test; p-values vs uniform k=16)", t3, "table3_rq3.csv")

    # ---- Adjacent ideas after the diagnosis: coverage fixes
    adj = [(m, 16) for m in ["uniform", "relevance", B, "var_raw", "seg:relevance", f"seg:{B}", "seg:var_z",
                             "seg:maxopt_z", f"{B}+spread", "var_raw+spread"]]
    adj += [(m, 8) for m in ["uniform", "relevance", B, f"seg:{B}"]]
    emit("Adjacent ideas: coverage fixes (test; p-values vs uniform at the same k)", acc_table(test, adj),
         "table4_adjacent.csv")
    oo = ev[(ev.split == "test") & (ev.opt == "opt_only") & (ev.enc == ENC)]
    if len(oo):
        emit("Adjacent ideas: option text alone (test, k=16)",
             acc_table(pd.concat([oo, test[test.method == "uniform"]]), [(m, 16) for m in ["var_raw", B, "seg:var_z"]]),
             "table4b_optonly.csv")

    probe_path = os.path.join(RES, "probe.csv")
    if not os.path.exists(probe_path):
        write_md()
        return
    pr = pd.read_csv(probe_path)
    cand = pr[pr.frame >= 0].copy()
    pq = cand.question_id.unique()

    # ---- RQ1: where does accuracy go?
    get = lambda m, k: test[(test.method == m) & (test.k == k)].set_index("question_id").correct  # noqa: E731
    b, u, o, u8c = get("blind", 0), get("uniform", 16), get("oracle", 16), get("uniform", 8)
    qinfo = test.drop_duplicates("question_id").set_index("question_id").loc[pq]
    cats = []
    for q in pq:
        if b.get(q, 0) == 1:
            c = "prior-solvable"
        elif u.get(q, 0) == 1:
            c = "solved by uniform frames"
        elif o.get(q, 0) == 1:
            c = "evidence-limited"
        else:
            c = "reader-limited"
        cats.append(c)
    qinfo = qinfo.assign(rq1=cats)
    order = ["prior-solvable", "solved by uniform frames", "evidence-limited", "reader-limited"]
    t = pd.crosstab(qinfo.category, qinfo.rq1, normalize="index").reindex(columns=order, fill_value=0)
    t.loc["All"] = qinfo.rq1.value_counts(normalize=True).reindex(order, fill_value=0)
    t["n"] = list(qinfo.category.value_counts().reindex(t.index[:-1])) + [len(qinfo)]
    emit("RQ1: headroom decomposition on probe questions", t.reset_index(), "table_rq1.csv")
    head = pd.DataFrame([{"n": len(pq), "uniform8": u8c.reindex(pq).mean(), "uniform16": u.reindex(pq).mean(),
                          f"{B}16": get(B, 16).reindex(pq).mean(), "oracle16": o.reindex(pq).mean(),
                          "blind": b.reindex(pq).mean()}])
    emit("RQ1: accuracy on probe questions", head, "table_rq1_acc.csv")
    sub = test[test.question_id.isin(pq)]
    emit("Adjacent idea: reader-scored selection without the answer (probe questions; p vs uniform k=16)",
         acc_table(sub, [("uniform", 8), ("uniform", 16), (B, 16), (f"seg:{B}", 16), ("probe_random", 16),
                         ("probe_entropy", 16), ("probe_top2", 16), ("oracle", 16)], ref="uniform", ref_k=16),
         "table5_readerscored.csv")

    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    left = np.zeros(len(t))
    for i, c in enumerate(order):
        ax.barh(t.index, t[c], left=left, color=SERIES[i], label=c, height=0.6)
        left += t[c].to_numpy()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of questions")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.45, -0.32), frameon=False)
    ax.grid(axis="y", visible=False)
    savefig(fig, FIG, "fig_rq1_headroom")

    # ---- RQ2: do cheap scores predict reader-grounded evidence value?
    score_cols = ["relevance", "mean_opt", "max_opt", "var_raw", "var_centred", "var_z", "margin"]
    rows = []
    for s in score_cols:
        rho = [spearmanr(g[s], g.e).statistic for _, g in cand.groupby("question_id") if g.e.std() > 0]
        cand["_rank"] = cand.groupby("question_id")[s].rank(pct=True)
        pos = cand.e > 0.5
        from sklearn.metrics import roc_auc_score  # noqa: E402
        auc = roc_auc_score(pos, cand["_rank"]) if pos.any() and (~pos).any() else np.nan
        rows.append({"score": name(s), "mean per-question Spearman": np.nanmean(rho),
                     "frac questions rho>0": np.nanmean(np.array(rho) > 0), "AUC (e>0.5)": auc})
    rq2 = pd.DataFrame(rows)
    emit("RQ2: cheap score vs. reader-grounded evidence value e(f)", rq2, "table_rq2.csv")
    src = cand.assign(source=cand.source.str.split("+")).explode("source")
    bys = src.groupby("source").agg(n=("e", "size"), mean_e=("e", "mean"), frac_pos=("e", lambda x: (x > 0.5).mean()),
                                    frac_misleading=("e", lambda x: (x < -0.5).mean())).reset_index()
    emit("RQ2: evidence value by candidate source", bys, "table_rq2_source.csv")
    ev_q = cand.groupby("question_id").e.agg(["max", "min"])
    md.append(f"\nQuestions with at least one frame e>0.5: {(ev_q['max'] > 0.5).mean():.3f}; "
              f"with at least one misleading frame e<-0.5: {(ev_q['min'] < -0.5).mean():.3f}")

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 1.9), gridspec_kw={"width_ratios": [1.4, 1]})
    axs[0].barh(rq2.score, rq2["mean per-question Spearman"], color=[SERIES[0]] * 3 + [SERIES[1]] * 3 + [SERIES[2]])
    axs[0].axvline(0, color=INK2, lw=0.8)
    axs[0].set_xlabel("Spearman(score, e(f)), mean over questions")
    axs[0].grid(axis="y", visible=False)
    bys2 = bys.set_index("source").reindex(["relevance", "var_raw", "var_z", "random"]).dropna()
    axs[1].bar([name(s) if s != "random" else "Random" for s in bys2.index], bys2.mean_e,
               color=[SERIES[0], SERIES[1], SERIES[1], INK2][:len(bys2)])
    axs[1].axhline(0, color=INK2, lw=0.8)
    axs[1].set_ylabel("Mean e(f) of top-8 frames")
    axs[1].tick_params(axis="x", rotation=25)
    savefig(fig, FIG, "fig_rq2_proxy")

    # Reader-grounded hit rate: does a method's k=16 set contain a probed evidence frame (+-3 s)?
    evid = cand[cand.e > 0.5].groupby("question_id").frame.apply(list)
    rows = []
    for m in ["uniform", "relevance", "var_raw", "var_z", B]:
        d = test[(test.method == m) & (test.k == 16) & test.question_id.isin(evid.index)]
        hit = [any(abs(f - e) <= 3 for f in json.loads(fr) for e in evid[q]) for q, fr in zip(d.question_id, d.frames)]
        rows.append({"method": name(m), "n": len(d), "hit rate": np.mean(hit) if hit else np.nan})
    emit("Reader-grounded evidence hit rate (questions with >=1 frame e>0.5)", pd.DataFrame(rows), "table_hit.csv")
    write_md()


def write_md():
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
