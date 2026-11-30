"""Experiment 3 analysis: dev sweep, frozen test results, cost, and the mechanisms behind wins and losses."""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.data import questions, strip_option
from common.features import Features
from common.framestore import key_time, open_video
from common.paths import exp_dir
from common.plotting import color, frame_strip, label, save, size
from common.probe import probe_signals
from common.report import Report
from common.stats import fmt_ci, mean_ci, paired
from common.team_protocol import LETTERS, read_resumable

REF = "clip_logdet_b0.25"
METHODS = ["uniform_8", "uniform", REF, "A", "B", "AB", "uniform_64", "uniform_128"]
OPT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#e87ba4"]


def pairwise_cos(E):
    E = E[~np.isnan(E).any(1)]
    if len(E) < 2:
        return np.nan
    G = E @ E.T
    return float(G[np.triu_indices(len(E), 1)].mean())


def main(d, smoke=False):
    rep = Report(d, "exp3", "Experiment 3 — New training-free selectors: hypothesis queries (A) and a reader-scored second look (B)")
    frozen = json.load(open(os.path.join(d, "frozen_config.json")))
    dev = pd.DataFrame(read_resumable(os.path.join(d, "results", "dev_reads.jsonl")))
    test = pd.DataFrame(read_resumable(os.path.join(d, "results", "test_reads.jsonl")))
    side = read_resumable(os.path.join(d, "results", "side.jsonl"))
    hyps = {s["qid"]: s["hyps"] for s in side if s["kind"] == "hyp"}
    probes = {(s["qid"], s["kind"]): s for s in side if s["kind"].startswith(("dev_probe", "test_probe"))}
    e1 = pd.DataFrame(read_resumable(os.path.join(exp_dir("exp1_selectors_at_scale", smoke), "results", "reads.jsonl")))
    refs = e1[e1.condition.isin(["uniform", REF, "uniform_64", "uniform_128"])] if len(e1) else pd.DataFrame()
    T = pd.concat([test, refs], ignore_index=True) if len(refs) else test.copy()
    done_q = set(test[test.condition == "B"].qid)
    T = T[T.qid.isin(done_q)].copy()
    for x in (T, dev):
        x["correct"] = x.correct.astype(float)
    ql = questions("long_test").set_index("qid")
    qm = questions("medium_B").set_index("qid")
    T["midterm_touched"] = T.qid.map(ql.midterm_touched)
    feats = Features()
    rep.data["frozen"] = frozen
    rep.text(f"Dev: Video-MME medium set B ({frozen['n_dev_A']} questions for A, {frozen['n_dev_B']} for B). "
             f"Test: Video-MME long, {len(done_q)} questions, each frozen method run once. Frozen: A = "
             f"{frozen['A']['encoder']} queries, {'per-option quota' if frozen['A']['quota'] else 'union'}; "
             f"B = score {frozen['B']['score']}, β = {frozen['B']['beta']}, C = {frozen['B']['C']} probed candidates. "
             f"The configuration was written at {frozen['frozen_at']}, before the first test question.")

    # ---------------------------------------------------------------- 1. dev sweep
    rep.text("## 1. Dev sweep (medium set B) and the frozen choice")
    rows = []
    for c in sorted(dev.condition.unique()):
        x = dev[dev.condition == c]
        m, lo, hi = mean_ci(x.correct, x.video)
        v = paired(dev, c, "clip_logdet_32", "logp_correct")
        chosen = (c == f"A_{frozen['A']['encoder']}_{'quota' if frozen['A']['quota'] else 'union'}" or
                  c == f"B_{frozen['B']['score']}_b{frozen['B']['beta']}")
        rows.append({"config": c, "n": len(x), "acc [95% CI]": fmt_ci(m, lo, hi), "mean log p(correct)": x.logp_correct.mean(),
                     "Δ log p vs CLIP log-det": fmt_ci(v["diff"], v["lo"], v["hi"], 1, 3, True), "frozen": "✓" if chosen else "",
                     "_m": m, "_lp": x.logp_correct.mean()})
    dv = pd.DataFrame(rows)
    rep.table(dv.drop(columns=["_m", "_lp"]), "dev_sweep", "Every dev configuration; the frozen one per method "
              "(highest mean log p(correct)) is ticked. Uniform-8 is Method B's first look.")

    def fig_dev(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 5.0, 2.6))
        x = dv.sort_values("_lp")
        cols = ["#eb6834" if c.startswith("A_") else "#e34948" if c.startswith("B_") else "#8a8986" for c in x.config]
        ax.barh(range(len(x)), x._lp, color=cols, edgecolor=["#0b0b0b" if f else "none" for f in x.frozen])
        ax.set_yticks(range(len(x)))
        ax.set_yticklabels(x.config, fontsize="small")
        ax.set_xlabel("Mean log p(correct) on dev (higher is better)")
        ax.set_title("Dev sweep; outlined = frozen for test")
        return fig
    save(fig_dev, "fig5_dev_sweep", d, rep.figures, "Mean log-probability of the correct answer for each dev "
         "configuration (orange: Method A, red: Method B, grey: references).")

    # ---------------------------------------------------------------- 2. test results
    rep.text("## 2. Test results (Video-MME long)")
    tok = T.n_tokens.astype(float).copy()
    if "probe_tokens" in T:
        tok = tok + T.probe_tokens.fillna(0) + T.base_tokens.fillna(0)
    T["total_tokens"] = tok
    T["calls"] = T.get("reader_calls", pd.Series(1, index=T.index)).fillna(1)
    rows = []
    for c in [m for m in METHODS if m in set(T.condition)]:
        x = T[T.condition == c]
        m, lo, hi = mean_ci(x.correct, x.video)
        vr, vu = paired(T, c, REF), paired(T, c, "uniform")
        vl = paired(T, c, REF, "logp_correct")
        rows.append({"method": label(c), "n": len(x), "acc [95% CI]": fmt_ci(m, lo, hi),
                     "vs CLIP log-det": "–" if c == REF else fmt_ci(vr["diff"], vr["lo"], vr["hi"], signed=True),
                     "vs uniform": "–" if c == "uniform" else fmt_ci(vu["diff"], vu["lo"], vu["hi"], signed=True),
                     "Δ log p vs CLIP log-det": "–" if c == REF else fmt_ci(vl["diff"], vl["lo"], vl["hi"], 1, 3, True),
                     "reader calls/q": x.calls.mean(), "tokens/q": x.total_tokens.mean()})
        rep.data.setdefault("test", {})[c] = dict(acc=m, lo=lo, hi=hi, vs_ref=vr, vs_uniform=vu, vs_ref_logp=vl,
                                                  calls=float(x.calls.mean()), tokens=float(x.total_tokens.mean()), n=len(x))
    rep.table(pd.DataFrame(rows), "test_main", "Video-MME long test results with paired differences (points); "
              "uniform, CLIP log-det and uniform-64/128 rows come from Experiment 1 on the same questions.", "{:.0f}")

    def fig_main(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 4.8, 2.8))
        ms = [m for m in ("uniform", REF, "A", "B", "AB") if m in rep.data.get("test", {})]
        for i, m in enumerate(ms):
            r = rep.data["test"][m]
            ax.bar(i, 100 * r["acc"], color=color(m), width=0.65)
            ax.errorbar(i, 100 * r["acc"], yerr=[[100 * (r["acc"] - r["lo"])], [100 * (r["hi"] - r["acc"])]],
                        fmt="none", ecolor="#0b0b0b", capsize=3)
            if m != REF:
                ax.text(i, 100 * r["hi"] + 0.6, f"{100 * r['vs_ref']['diff']:+.1f}", ha="center", fontsize="small")
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([label(m).replace(": ", ":\n") for m in ms], fontsize="small")
        lo = min(100 * rep.data["test"][m]["lo"] for m in ms) if ms else 0
        ax.set_ylim(max(0, lo - 8), None)
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Video-MME long, 32 frames (numbers: vs CLIP log-det)")
        return fig
    if rep.data.get("test"):
        save(fig_main, "fig1_test_accuracy", d, rep.figures, "Test accuracy with 95% video-bootstrap intervals; the "
             "number above each new method is its paired difference from CLIP log-det in points.")
        rep.figure("fig1_test_accuracy")

    un = T[~T.midterm_touched.astype(bool)]
    if 0 < un.qid.nunique() < T.qid.nunique():
        rows = []
        for c in [m for m in ("uniform", REF, "A", "B", "AB") if m in set(un.condition)]:
            x = un[un.condition == c]
            m, lo, hi = mean_ci(x.correct, x.video)
            v = paired(un, c, REF)
            rows.append({"method": label(c), "n": len(x), "acc [95% CI]": fmt_ci(m, lo, hi),
                         "vs CLIP log-det": "–" if c == REF else fmt_ci(v["diff"], v["lo"], v["hi"], signed=True)})
        rep.table(pd.DataFrame(rows), "test_untouched", "Test results on videos the midterm never used.")

    # cost
    cost = T.groupby("condition").agg(acc=("correct", "mean"), tokens=("total_tokens", "mean"))

    def fig_cost(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 3.8, 2.8))
        u = cost.loc[[c for c in ("uniform", "uniform_64", "uniform_128") if c in cost.index]]
        if len(u):
            ax.plot(u.tokens, 100 * u.acc, "-o", color="#8a8986", label="Uniform 32 / 64 / 128")
        for c in ("uniform_8", REF, "A", "B", "AB"):
            if c in cost.index:
                ax.scatter(cost.tokens[c], 100 * cost.acc[c], color=color(c), s=50 if mode == "report" else 220, zorder=3,
                           label=label(c))
        ax.set_xscale("log")
        ax.set_xlabel("Reader tokens per question, incl. probes (log)")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(fontsize="x-small", frameon=False)
        ax.set_title("Accuracy vs reader compute")
        return fig
    save(fig_cost, "fig2_cost_accuracy", d, rep.figures, "Accuracy against total reader tokens per question. Method B "
         "and A+B include the tokens of their probe reads; uniform-64/128 show what the same compute buys by reading more frames.")
    rep.figure("fig2_cost_accuracy")

    # per task
    acc_task = T.pivot_table(index=T.qid.map(ql.task), columns="condition", values="correct", aggfunc="mean") * 100
    keep = [c for c in ("uniform", REF, "A", "B", "AB") if c in acc_task]
    if keep:
        at = acc_task[keep].round(1)
        at["n"] = T[T.condition == "A"].qid.map(ql.task).value_counts()
        rep.table(at.reset_index().rename(columns={"qid": "task"}), "test_by_task", "Test accuracy (%) per task type.", "{:.1f}")

    # ---------------------------------------------------------------- 3. Method A mechanism
    rep.text("## 3. Method A: do per-option hypotheses fix the collapsed option texts?")
    hrows, sep_rows = [], []
    emb_all = np.load(os.path.join(d, "results", "hyp_emb.npz"))
    emb_files = set(emb_all.files)
    emb = {k: emb_all[k] for k in emb_files if k.startswith("siglip/")}
    for qid, hs in hyps.items():
        if qid not in ql.index and qid not in qm.index:
            continue
        if f"siglip/{qid}" not in emb:
            continue
        H = emb[f"siglip/{qid}"]
        valid = ~np.isnan(H).any(1)
        of, oo = feats.q("siglip", qid, "opt_first"), feats.q("siglip", qid, "opt_only")
        hrows.append({"qid": qid, "split": "test" if qid in ql.index else "dev", "n_hyp": int(valid.sum()),
                      "cos_option_with_question": pairwise_cos(of[valid]) if valid.sum() > 1 else np.nan,
                      "cos_option_only": pairwise_cos(oo[valid]) if valid.sum() > 1 else np.nan,
                      "cos_hypotheses": pairwise_cos(H)})
        if qid in ql.index and valid.sum() >= 2:
            F = feats.video(ql.video[qid])["siglip"]
            Tn = len(F)
            th = [int(np.argmax(F @ H[j])) for j in np.where(valid)[0]]
            to = [int(np.argmax(F @ of[j])) for j in np.where(valid)[0]]
            dist = lambda t: np.mean([abs(a - b) for i, a in enumerate(t) for b in t[i + 1:]]) / Tn
            sep_rows.append({"qid": qid, "sep_hyp": dist(th), "sep_option_text": dist(to)})
    hd = pd.DataFrame(hrows)
    sp = pd.DataFrame(sep_rows)
    if len(hd):
        summ = pd.DataFrame([{"text used as query": "option with question (midterm)", "mean pairwise cosine": hd.cos_option_with_question.mean()},
                             {"text used as query": "option text only", "mean pairwise cosine": hd.cos_option_only.mean()},
                             {"text used as query": "reader-written hypotheses (A)", "mean pairwise cosine": hd.cos_hypotheses.mean()}])
        if len(sp):
            summ["best-frame separation (share of video)"] = [sp.sep_option_text.mean(), np.nan, sp.sep_hyp.mean()]
        rep.table(summ, "hypothesis_distinctness", "How distinct the four per-option queries are (SigLIP text "
                  "embeddings; lower cosine = more distinct), and how far apart in the video their best-matching "
                  "frames are (test questions).", "{:.3f}")
        rep.data["hypotheses"] = {"share_options_with_hypothesis": float(hd.n_hyp.sum() / (4 * len(hd))),
                                  "cos": summ.to_dict(orient="records")}

        def fig_hyp(mode):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=size(mode, 3.8, 2.6))
            data = [hd.cos_option_with_question.dropna(), hd.cos_option_only.dropna(), hd.cos_hypotheses.dropna()]
            bp = ax.boxplot(data, vert=False, widths=0.5, patch_artist=True, showfliers=False)
            for patch, c in zip(bp["boxes"], ("#8a8986", "#2a78d6", "#eb6834")):
                patch.set_facecolor(c)
                patch.set_alpha(0.7)
            ax.set_yticks([1, 2, 3])
            ax.set_yticklabels(["option + question\n(midterm)", "option only", "A: hypotheses"])
            ax.set_xlabel("Mean pairwise cosine of the 4 queries")
            ax.set_title("Hypotheses spread the queries apart")
            return fig
        save(fig_hyp, "fig3_hypothesis_distinctness", d, rep.figures, "Per question, the mean pairwise cosine between "
             "the four per-option query embeddings: the midterm's option texts nearly coincide, reader-written "
             "hypotheses are further apart.")
        rep.figure("fig3_hypothesis_distinctness")
    ex_rows = []
    for qid in list(ql.index[ql.index.isin(list(hyps))])[:4]:
        for j, o in enumerate(ql.options[qid]):
            ex_rows.append({"qid": qid, "option": strip_option(o)[:60], "correct": "✓" if LETTERS[j] == ql.answer[qid] else "",
                            "hypothesis": (hyps[qid][j] or "(skipped)")[:110]})
    if ex_rows:
        rep.table(pd.DataFrame(ex_rows), "hypothesis_examples", "Example reader-written hypotheses (test questions).")

    # ---------------------------------------------------------------- 4. Method B mechanism
    rep.text("## 4. Method B: what the second look does to the reader's belief")
    W = T.pivot_table(index="qid", columns="condition", values="correct", aggfunc="first")
    Pc = T.pivot_table(index="qid", columns="condition", values="p_correct", aggfunc="first")
    Pred = T.pivot_table(index="qid", columns="condition", values="pred", aggfunc="first")
    trans = []
    for m in [x for x in ("B", "AB", REF) if x in W]:
        if "uniform_8" not in W:
            break
        for a0 in (1.0, 0.0):
            for a1 in (1.0, 0.0):
                trans.append({"method": label(m), "first look (uniform-8)": "right" if a0 else "wrong",
                              "final": "right" if a1 else "wrong",
                              "n": int(((W["uniform_8"] == a0) & (W[m] == a1)).sum())})
    if trans:
        tr = pd.DataFrame(trans)
        rep.table(tr, "belief_transitions", "Answer transitions from the first look (uniform-8) to the final 32-frame "
                  "read. CLIP log-det is shown as the same transition for a method that ignores the first look.", "{:.0f}")
        rep.data["transitions"] = tr.to_dict(orient="records")
    lock = {}
    base = T[T.condition == "uniform_8"].set_index("qid")
    if "B" in Pred and len(base):
        p0max = base.p.apply(max)
        wrong_conf = base.index[(base.correct == 0) & (p0max >= 0.6)]
        for m in [x for x in ("B", "AB", REF) if x in Pred]:
            same = (Pred.loc[Pred.index.intersection(wrong_conf), m] == base.loc[Pred.index.intersection(wrong_conf), "pred"])
            lock[m] = {"n_confidently_wrong_first": int(len(same)), "kept_same_wrong_answer": float(same.mean()) if len(same) else np.nan}
        rep.data["lock_in"] = lock
        rep.text("Lock-in: among questions where the first look was confidently wrong (p ≥ 0.6), the share whose final "
                 "answer stayed the same wrong option — " + "; ".join(
                     f"{label(m)}: {100 * v['kept_same_wrong_answer']:.0f}% of {v['n_confidently_wrong_first']}" for m, v in lock.items()
                     if not np.isnan(v["kept_same_wrong_answer"])) + ".")

    def fig_traj(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=size(mode, 6.4, 2.7), sharey=True)
        for ax, m in zip(axs, ("B", REF)):
            if m not in Pc or "uniform_8" not in Pc:
                continue
            x0, x1 = Pc["uniform_8"], Pc[m]
            for a, b in zip(x0, x1):
                ax.plot([0, 1], [a, b], color="#1baf7a" if b > a else "#e34948", alpha=0.08 if mode == "report" else 0.1, lw=0.8)
            ax.plot([0, 1], [x0.mean(), x1.mean()], color="#0b0b0b", lw=2.2, marker="o")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["first look\n(uniform-8)", f"final\n({label(m)})"])
            ax.set_title(label(m), fontsize="small")
        axs[0].set_ylabel("p(correct answer)")
        fig.suptitle("Per-question belief before and after (black: mean)", y=1.02)
        return fig
    if "B" in Pc:
        save(fig_traj, "fig4_belief_trajectories", d, rep.figures, "Each line is a test question: the reader's "
             "probability of the correct answer after the 8-frame first look and after the final read (green = rose).")
        rep.figure("fig4_belief_trajectories")

    # validity of B's answer-free score on test (analysis only: uses the answer)
    vrows = []
    for (qid, kind), pr in probes.items():
        if not kind.startswith("test_probe") or qid not in ql.index or qid not in base.index:
            continue
        p0 = np.array(base.loc[qid, "p"])
        sig = probe_signals(p0, np.array(pr["P"]), LETTERS.index(ql.answer[qid]))
        for sname in ("belief_shift", "entropy_drop"):
            rho = spearmanr(sig[sname], sig["dlogp_correct"]).correlation if np.std(sig[sname]) > 0 else np.nan
            vrows.append({"pool": kind, "signal": sname, "rho": rho, "p0_right": float(np.argmax(p0) == LETTERS.index(ql.answer[qid]))})
    if vrows:
        vr = pd.DataFrame(vrows).groupby(["pool", "signal", "p0_right"]).rho.agg(["mean", "count"]).reset_index()
        vr["p0_right"] = vr.p0_right.map({1.0: "first look right", 0.0: "first look wrong"})
        rep.table(vr, "score_validity", "Spearman correlation, within each question's probed pool, between the "
                  "answer-free score and the actual change in log p(correct) — split by whether the first look was right.", "{:.3f}")
        rep.data["score_validity"] = vr.to_dict(orient="records")

    # ---------------------------------------------------------------- 5. per-option retrieval timelines + cases
    ex = [q for q in ql.index if q in done_q and f"siglip/{q}" in emb][:3]

    def fig_opt(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(ex), 1, figsize=size(mode, 7.0, 1.2 * len(ex)), squeeze=False)
        for ax, qid in zip(axs[:, 0], ex):
            F = feats.video(ql.video[qid])["siglip"]
            H = emb[f"siglip/{qid}"]
            for j in range(len(H)):
                if np.isnan(H[j]).any():
                    continue
                s = F @ H[j]
                top = np.argsort(-s)[:5]
                ax.scatter(top / 60, np.full(5, j), color=OPT_COLORS[j % 4], s=30 if mode == "report" else 140,
                           marker="*" if LETTERS[j] == ql.answer[qid] else "o")
            a = T[(T.qid == qid) & (T.condition == "A")]
            if len(a):
                fps = open_video(ql.video[qid]).index["native_fps"]
                ax.scatter(np.array([key_time(k, fps) for k in a.frames.iloc[0]]) / 60, np.full(len(a.frames.iloc[0]), -1),
                           marker="|", color=color("A"), s=60 if mode == "report" else 240)
            ax.set_yticks([-1, 0, 1, 2, 3])
            ax.set_yticklabels(["A's 32 frames", "opt A", "opt B", "opt C", "opt D"], fontsize="x-small")
            ax.set_xlim(0, len(F) / 60)
            ax.set_title(f"{qid}: {ql.question[qid][:95]} (★ = correct option)", fontsize="x-small", loc="left")
        axs[-1, 0].set_xlabel("Video time (minutes)")
        fig.tight_layout()
        return fig
    if ex:
        save(fig_opt, "fig6_per_option_retrieval", d, rep.figures, "For each option, the five frames that best match "
             "its reader-written hypothesis (★ = correct option), and the 32 frames Method A finally selects.")
        rep.figure("fig6_per_option_retrieval")

    if "B" in Pc and REF in Pc:
        dd = (Pc["B"] - Pc[REF]).dropna().sort_values()
        cases = list(dd.index[-2:][::-1]) + list(dd.index[:2])
        for n, qid in enumerate(cases):
            def strip(mode, qid=qid):
                import matplotlib.pyplot as plt
                v = open_video(ql.video[qid])
                fig, axs = plt.subplots(3, 1, figsize=size(mode, 7.0, 3.6))
                for ax, c in zip(axs, ("uniform_8", REF, "B")):
                    x = T[(T.qid == qid) & (T.condition == c)].iloc[0]
                    ax.imshow(frame_strip(v, x.frames, 8))
                    ax.set_axis_off()
                    ax.set_title(f"{label(c)}: answer {x.pred} ({'correct' if x.correct else 'wrong'}), p(correct)={x.p_correct:.2f}",
                                 fontsize="small", loc="left")
                fig.suptitle(f"{qid}: {ql.question[qid][:110]} (correct: {ql.answer[qid]})", fontsize="small", x=0.01, ha="left")
                return fig
            save(strip, f"case{n + 1}_{qid}", os.path.join(d, "cases"), None)
        rep.data["case_qids"] = cases
        rep.text(f"Case strips (`cases/figures/`): two largest wins and two largest losses of Method B against CLIP "
                 f"log-det: {', '.join(cases)}.")
    rep.figure("fig5_dev_sweep")
    rep.write()
    return rep.data
