"""Experiment 2 analysis: where accuracy is lost, what evidence looks like, and which signals find it."""
import json
import os
import zlib

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.data import questions
from common.features import Features
from common.framestore import key_time, open_video
from common.plotting import CATEGORY_COLORS, color, frame_strip, label, save, size
from common.probe import probe_signals
from common.reader import margin
from common.report import Report
from common.selectors import option_scores, topk, z
from common.stats import fmt_ci, mean_ci
from common.team_protocol import LETTERS

TAU_E = 0.5      # a frame is "decisive" if adding it raises the correct-answer margin by >= 0.5 nats
GAP_S = 30       # decisive frames more than 30 s apart belong to different evidence moments
TAU_SYN = 0.5    # a pair is synergistic if its joint margin gain exceeds the sum of single gains by 0.5 nats
OUTCOMES = ["Answerable without frames", "Solved by uniform-32", "Selection-limited (oracle frames fix it)",
            "Reader-limited (no frame set fixes it)"]
OUT_COLORS = ["#b4b3af", "#2a78d6", "#1baf7a", "#e34948"]
STRUCT = ["No decisive frame", "Single moment", "Multiple moments", "Compositional (pair synergy)"]
SIGNALS = ["clip_relevance", "siglip_relevance", "siglip_option_variance", "siglip_optonly_varz", "entropy_drop",
           "belief_shift", "random"]
SIG_LABEL = {"clip_relevance": "CLIP question relevance", "siglip_relevance": "SigLIP question relevance",
             "siglip_option_variance": "SigLIP option variance (midterm)", "siglip_optonly_varz": "SigLIP option-only z-variance",
             "entropy_drop": "Reader entropy drop (no answer)", "belief_shift": "Reader belief shift c(f) (no answer)",
             "random": "Random"}
INTERVENTIONS = ["blind", "uniform_8", "uniform_32", "uniform_32_reversed", "clip_logdet_32", "oracle_top2",
                 "oracle_top4", "oracle_top8", "oracle8+uniform24", "oracle4+low4", "oracle4+low12", "oracle4+low28"]
INT_LABEL = {"blind": "No frames", "uniform_8": "Uniform-8", "uniform_32": "Uniform-32",
             "uniform_32_reversed": "Uniform-32, time-reversed", "clip_logdet_32": "CLIP log-det-32",
             "oracle_top2": "Oracle top-2 alone", "oracle_top4": "Oracle top-4 alone", "oracle_top8": "Oracle top-8 alone",
             "oracle8+uniform24": "Oracle-8 + uniform-24 context", "oracle4+low4": "Oracle-4 + 4 low-value",
             "oracle4+low12": "Oracle-4 + 12 low-value", "oracle4+low28": "Oracle-4 + 28 low-value"}


def moments(cands, e, stride):
    hi = sorted(c for c, v in zip(cands, e) if v >= TAU_E)
    out = []
    for c in hi:
        if out and c - out[-1][1] <= GAP_S:
            out[-1][1] = c
        else:
            out.append([c, c])
    return [(a - stride, b + stride) for a, b in out]


def secs_of(keys, fps):
    return [key_time(k, fps) for k in keys]


def main(d, smoke=False):
    rep = Report(d, "exp2", "Experiment 2 — Where is accuracy lost? Reader-grounded failure anatomy")
    reads = pd.DataFrame([json.loads(l) for l in open(os.path.join(d, "results", "reads.jsonl"))])
    probes = [json.loads(l) for l in open(os.path.join(d, "results", "probes.jsonl"))]
    singles = {p["qid"]: p for p in probes if p["kind"] == "single"}
    pairs = {p["qid"]: p for p in probes if p["kind"] == "pairs"}
    qids = [q for q in singles if q in pairs]
    qs = questions("medium_A").set_index("qid")
    reads = reads[reads.qid.isin(qids)].copy()
    reads["correct"] = reads.correct.astype(float)
    reads["category"] = reads.qid.map(qs.category)
    feats = Features()
    stride = int(np.median([np.diff(singles[q]["cands"]).min() if len(singles[q]["cands"]) > 1 else 3 for q in qids])) if qids else 3
    rep.text(f"Video-MME **medium** set A (dev; not a test set), {len(qids)} questions on "
             f"{reads.video.nunique()} videos, frozen Qwen2.5-VL-7B. Probe: uniform-8 base plus each candidate frame "
             f"(every {stride} s) as a duplicated pair. e(f) = gain in the correct answer's log-probability margin "
             f"(uses the answer; analysis only). Thresholds: decisive frame e ≥ {TAU_E}, moments split by > {GAP_S} s, "
             f"synergy ≥ {TAU_SYN} nats.")

    W = reads.pivot_table(index="qid", columns="condition", values="correct", aggfunc="first")
    P = reads.pivot_table(index="qid", columns="condition", values="p_correct", aggfunc="first")
    per_q, audit, conf, hits = [], [], [], []
    for qid in qids:
        s, pr = singles[qid], pairs[qid]
        r = qs.loc[qid]
        a = LETTERS.index(r.answer)
        cands, p0, Pm = s["cands"], np.array(s["p0"]), np.array(s["P"])
        sig = probe_signals(p0, Pm, a)
        e = sig["e"]
        mom = moments(cands, e, stride)
        # pair synergy
        idx = {c: i for i, c in enumerate(cands)}
        m0 = margin(p0, a)
        syn = [margin(p2, a) - m0 - e[idx[i]] - e[idx[j]] for (i, j), p2 in zip(pr["pairs"], np.array(pr["P"]))
               if i in idx and j in idx]
        max_syn = float(max(syn)) if syn else 0.0
        oracle_ok = any(W.loc[qid].get(c, 0) == 1 for c in ("oracle_top2", "oracle_top4", "oracle_top8", "oracle8+uniform24"))
        if W.loc[qid].get("blind", 0) == 1:
            outcome = OUTCOMES[0]
        elif W.loc[qid].get("uniform_32", 0) == 1:
            outcome = OUTCOMES[1]
        elif oracle_ok:
            outcome = OUTCOMES[2]
        else:
            outcome = OUTCOMES[3]
        struct = STRUCT[3] if max_syn >= TAU_SYN else STRUCT[0] if not mom else STRUCT[1] if len(mom) == 1 else STRUCT[2]
        per_q.append({"qid": qid, "video": r.video, "task": r.task, "category": r.category, "outcome": outcome,
                      "structure": struct, "n_moments": len(mom), "max_synergy": max_syn,
                      "n_decisive": int((e >= TAU_E).sum()), "frac_decisive": float((e >= TAU_E).mean()),
                      "max_e": float(e.max()), "p0_correct": float(p0[a]), "p0_right": int(np.argmax(p0) == a),
                      "p0_max": float(p0.max()), "T": s["T"]})

        # signal audit at the probed candidates
        f = feats.video(r.video)
        cs = np.array(cands)
        sc = option_scores(f["siglip"], feats.q("siglip", qid), feats.q("siglip", qid, "opt_first"))
        so = option_scores(f["siglip"], feats.q("siglip", qid), feats.q("siglip", qid, "opt_only"))
        rng = np.random.default_rng(zlib.crc32(qid.encode()))
        signals = {"clip_relevance": (f["clip"] @ feats.q("clip", qid))[cs], "siglip_relevance": sc["relevance"][cs],
                   "siglip_option_variance": sc["var_raw"][cs], "siglip_optonly_varz": so["var_z"][cs],
                   "entropy_drop": sig["entropy_drop"], "belief_shift": sig["belief_shift"], "random": rng.random(len(cs))}
        top = e >= np.quantile(e, 0.95)
        for name, v in signals.items():
            from common.stats import auroc
            rho = spearmanr(v, e).correlation if np.std(v) > 0 and np.std(e) > 0 else np.nan
            t8 = np.argsort(-v)[:8]
            audit.append({"qid": qid, "video": r.video, "signal": name, "spearman": rho, "auroc_top5": auroc(v, top),
                          "top8_mean_e": float(e[t8].mean()), "top8_has_decisive": float((e[t8] >= TAU_E).any()),
                          "outcome": outcome, "category": r.category})
        # confirmation bias: what the answer-free belief-shift signal picks when the reader starts out wrong
        lead_wrong = int(np.argsort(-p0)[0] if np.argmax(p0) != a else np.argsort(-p0)[1])
        t8 = np.argsort(-sig["belief_shift"])[:8]
        D = np.log(np.clip(Pm, 1e-12, 1)) - np.log(np.clip(p0, 1e-12, 1))
        group = "initially right" if np.argmax(p0) == a else ("initially wrong, confident (p ≥ 0.6)" if p0.max() >= 0.6
                                                               else "initially wrong, unsure")
        conf.append({"qid": qid, "video": r.video, "group": group, "d_logp_correct": float(D[t8, a].mean()),
                     "d_logp_lead_wrong": float(D[t8, lead_wrong].mean()), "raise_correct": float((D[t8, a] > 0).mean()),
                     "top8_e": float(e[t8].mean()), "oracle8_e": float(np.sort(e)[-8:].mean()),
                     "random8_e": float(e[rng.permutation(len(e))[:8]].mean())})
        # moment hit rate of selectors (frames within a moment's span, padded by the probe stride)
        if mom:
            v = open_video(r.video)
            fps = v.index["native_fps"]
            T = s["T"]
            sel = {"uniform_8": s["S0"], "uniform_32": secs_of(v.uniform_keys(32), fps),
                   "clip_logdet_32": secs_of(reads[(reads.qid == qid) & (reads.condition == "clip_logdet_32")].frames.iloc[0], fps)
                   if ((reads.qid == qid) & (reads.condition == "clip_logdet_32")).any() else [],
                   "siglip_topk_32": topk(sc["relevance"], 32).tolist(),
                   "clip_topk_32": topk(f["clip"] @ feats.q("clip", qid), 32).tolist()}
            for name, secs in sel.items():
                hit = [any(lo <= t <= hi for t in secs) for lo, hi in mom]
                hits.append({"qid": qid, "video": r.video, "selector": name, "share_hit": float(np.mean(hit)),
                             "all_hit": float(all(hit)), "n_moments": len(mom)})
    pq, audit, conf, hits = pd.DataFrame(per_q), pd.DataFrame(audit), pd.DataFrame(conf), pd.DataFrame(hits)
    pq.to_csv(os.path.join(d, "results", "per_question.csv"), index=False)

    # ---------------------------------------------------------------- 1. where accuracy is lost
    rep.text("## 1. Where accuracy is lost")
    tab = pd.crosstab(pq.category, pq.outcome, normalize="index").reindex(columns=OUTCOMES, fill_value=0) * 100
    tab.loc["All"] = pq.outcome.value_counts(normalize=True).reindex(OUTCOMES, fill_value=0) * 100
    tab["n"] = list(pq.category.value_counts().reindex(tab.index[:-1]).fillna(0).astype(int)) + [len(pq)]
    rep.table(tab.reset_index().rename(columns={"category": "Video-MME category"}).round(1), "outcomes",
              "Share of questions (%) in each outcome: answered with no frames; else answered by uniform-32; else fixed "
              "by some oracle frame set (selection-limited); else no frame set we tried fixes it (reader-limited).", "{:.1f}")
    rep.data["outcomes_overall"] = tab.loc["All", OUTCOMES].to_dict()
    task_tab = pd.crosstab(pq.task, pq.outcome, normalize="index").reindex(columns=OUTCOMES, fill_value=0) * 100
    task_tab["n"] = pq.task.value_counts()
    rep.table(task_tab.reset_index().round(1), "outcomes_by_task", "Outcome shares (%) per task type.", "{:.1f}")

    def fig_outcomes(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 6.4, 2.3))
        rows = list(tab.index)
        for i, row in enumerate(rows[::-1]):
            left = 0
            for c, col in zip(OUTCOMES, OUT_COLORS):
                v = tab.loc[row, c]
                ax.barh(i, v, left=left, color=col, height=0.62, label=c if i == 0 else None)
                if v >= 7:
                    ax.text(left + v / 2, i, f"{v:.0f}%", ha="center", va="center", color="white", fontsize="small")
                left += v
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{r} (n={int(tab.loc[r, 'n'])})" for r in rows[::-1]])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of questions (%)")
        ax.legend(ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.32), fontsize="small")
        ax.set_title("Where accuracy is lost (reader-grounded, medium videos)")
        ax.grid(False)
        return fig
    save(fig_outcomes, "fig1_where_accuracy_is_lost", d, rep.figures,
         "Each question is assigned to the first outcome that applies. Green is the headroom a better selector can "
         "recover; red is lost even with the frames the reader itself finds most helpful.")
    rep.figure("fig1_where_accuracy_is_lost")

    # evidence structure
    st = pd.crosstab(pq.outcome, pq.structure, normalize="index").reindex(index=OUTCOMES, columns=STRUCT, fill_value=0) * 100
    st["n"] = pq.outcome.value_counts().reindex(OUTCOMES).fillna(0).astype(int)
    rep.table(st.reset_index().round(1), "evidence_structure", "Evidence structure (%) per outcome: no single frame "
              f"raises the margin by ≥ {TAU_E}; one moment; several moments > {GAP_S} s apart; or a pair of frames "
              f"that helps more together than apart (≥ {TAU_SYN} nats).", "{:.1f}")
    rep.data["structure_overall"] = pq.structure.value_counts(normalize=True).to_dict()
    rep.data["decisive_frames"] = {"median_share": float(pq.frac_decisive.median()),
                                   "median_count": float(pq.n_decisive.median())}

    # ---------------------------------------------------------------- 2. interventions
    rep.text("## 2. Controlled frame sets: how much do the right frames, context, distractors and order matter?")
    rows = []
    for c in INTERVENTIONS:
        x = reads[reads.condition == c]
        if not len(x):
            continue
        m, lo, hi = mean_ci(x.correct, x.video)
        pm, plo, phi = mean_ci(x.p_correct, x.video)
        rows.append({"frame set": INT_LABEL[c], "frames": int(x.n_frames.median()), "acc [95% CI]": fmt_ci(m, lo, hi),
                     "mean p(correct)": pm, "_c": c, "_m": m, "_lo": lo, "_hi": hi})
        rep.data.setdefault("interventions", {})[c] = dict(acc=m, lo=lo, hi=hi, p_correct=pm)
    it = pd.DataFrame(rows)
    rep.table(it.drop(columns=["_c", "_m", "_lo", "_hi"]), "interventions",
              "Accuracy for each controlled frame set (oracle = frames with the largest e(f)).", "{:.3f}")

    def fig_dose(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 3, figsize=size(mode, 7.2, 2.4), sharey=True)
        g = it.set_index("_c")

        def pt(ax, x, c, col, lab=None):
            if c in g.index:
                r = g.loc[c]
                ax.errorbar(x, 100 * r._m, yerr=[[100 * (r._m - r._lo)], [100 * (r._hi - r._m)]], fmt="o", color=col,
                            capsize=3, label=lab)
        for k, c in ((2, "oracle_top2"), (4, "oracle_top4"), (8, "oracle_top8")):
            pt(axs[0], k, c, "#1baf7a")
        pt(axs[0], 8, "uniform_8", "#8a8986", "Uniform-8")
        pt(axs[0], 32, "uniform_32", "#52514e", "Uniform-32")
        pt(axs[0], 32, "oracle8+uniform24", "#9b2c2c", "Oracle-8 + uniform-24")
        axs[0].set_xscale("log", base=2)
        axs[0].set_xlabel("Frames")
        axs[0].set_title("Right frames vs more frames")
        axs[0].legend(fontsize="x-small", frameon=False)
        for n, c in ((0, "oracle_top4"), (4, "oracle4+low4"), (12, "oracle4+low12"), (28, "oracle4+low28")):
            pt(axs[1], n, c, "#e34948")
        axs[1].set_xlabel("Low-value frames added to oracle-4")
        axs[1].set_title("Dilution by distractors")
        for i, c in enumerate(("uniform_32", "uniform_32_reversed")):
            pt(axs[2], i, c, "#2a78d6" if i == 0 else "#eb6834")
        axs[2].set_xticks([0, 1])
        axs[2].set_xticklabels(["in order", "reversed"])
        axs[2].set_xlim(-0.6, 1.6)
        axs[2].set_title("Frame order (uniform-32)")
        axs[0].set_ylabel("Accuracy (%)")
        return fig
    save(fig_dose, "fig2_dose_response", d, rep.figures, "Left: a few reader-chosen frames against uniform frames "
         "and against the same frames with uniform context. Middle: accuracy as low-value frames are added to the "
         "four best frames. Right: effect of reversing frame order.")
    rep.figure("fig2_dose_response")

    # ---------------------------------------------------------------- 3. signal audit
    rep.text("## 3. Which signals find the frames the reader needs?")
    au = []
    for sname in SIGNALS:
        x = audit[audit.signal == sname]
        if not len(x):
            continue
        a1 = mean_ci(x.spearman.fillna(0), x.video)
        a2 = mean_ci(x.auroc_top5.dropna(), x.loc[x.auroc_top5.notna(), "video"])
        a3 = mean_ci(x.top8_has_decisive, x.video)
        au.append({"signal": SIG_LABEL[sname], "Spearman with e(f)": fmt_ci(*a1, scale=1, digits=3, signed=True),
                   "AUROC, top-5% frames": fmt_ci(*a2, scale=1, digits=3),
                   "top-8 contains a decisive frame (%)": fmt_ci(*a3), "_s": sname, "_rho": a1, "_auc": a2})
        rep.data.setdefault("signal_audit", {})[sname] = {"spearman": a1, "auroc_top5": a2, "top8_decisive": a3}
    au = pd.DataFrame(au)
    rep.table(au.drop(columns=["_s", "_rho", "_auc"]), "signal_audit",
              "How well each per-frame signal ranks frames by their measured value e(f), averaged over questions.")

    def fig_audit(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=size(mode, 7.0, 2.6), sharey=True)
        cols = {"entropy_drop": "#e34948", "belief_shift": "#9b2c2c", "random": "#b4b3af"}
        for i, r in enumerate(au.iloc[::-1].itertuples()):
            c = cols.get(r._5, "#2a78d6")
            for ax, v in ((axs[0], r._6), (axs[1], r._7)):
                ax.barh(i, v[0], color=c, height=0.6)
                ax.errorbar(v[0], i, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="none", ecolor="#0b0b0b", capsize=2)
        axs[0].set_yticks(range(len(au)))
        axs[0].set_yticklabels(au.signal[::-1])
        axs[0].set_xlabel("Spearman ρ with e(f)")
        axs[1].set_xlabel("AUROC for the top-5% frames")
        axs[1].axvline(0.5, color="#52514e", lw=0.8, ls="--")
        fig.suptitle("Cheap embedding signals vs the reader's own answer-free signals", y=1.02)
        return fig
    if len(au):
        save(fig_audit, "fig3_signal_audit", d, rep.figures, "Blue: frozen-embedding scores; red: signals computed "
             "from the reader's response without the answer. Higher is better; dashed line = chance AUROC.")
        rep.figure("fig3_signal_audit")

    # ---------------------------------------------------------------- 4. confirmation bias
    rep.text("## 4. Does the answer-free belief-shift signal reinforce a wrong first impression?")
    cb = conf.groupby("group").agg(n=("qid", "size"), d_logp_correct=("d_logp_correct", "mean"),
                                   d_logp_lead_wrong=("d_logp_lead_wrong", "mean"), raise_correct=("raise_correct", "mean"),
                                   top8_e=("top8_e", "mean"), oracle8_e=("oracle8_e", "mean"), random8_e=("random8_e", "mean"))
    rep.table(cb.reset_index(), "confirmation_bias", "For the 8 frames with the largest belief shift: mean change in "
              "log p(correct) and in log p(leading wrong option), share that raise p(correct), and their mean e(f) "
              "compared with the 8 best (oracle) and 8 random candidates.", "{:.3f}")
    rep.data["confirmation_bias"] = cb.to_dict(orient="index")

    def fig_conf(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 4.6, 2.6))
        g = list(cb.index)
        x = np.arange(len(g))
        w = 0.38
        ax.bar(x - w / 2, cb.d_logp_correct, w, color="#1baf7a", label="Δ log p(correct)")
        ax.bar(x + w / 2, cb.d_logp_lead_wrong, w, color="#e34948", label="Δ log p(leading wrong option)")
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n(n={int(cb.n[s])})" for s in g], fontsize="small")
        ax.set_ylabel("Mean change from top-8 frames")
        ax.legend(frameon=False, fontsize="small")
        ax.set_title("What the belief-shift frames do to the reader")
        return fig
    if len(cb):
        save(fig_conf, "fig4_confirmation_bias", d, rep.figures, "Frames chosen by the answer-free belief-shift "
             "signal, split by whether the reader's 8-frame answer was right: do they move it toward the correct "
             "answer or further toward its wrong favourite?")
        rep.figure("fig4_confirmation_bias")

    # ---------------------------------------------------------------- 5. moments and synergy
    rep.text("## 5. Evidence moments, selector coverage and frame synergy")
    if len(hits):
        ht = hits.groupby("selector").agg(n=("qid", "size"), share_hit=("share_hit", "mean"))
        multi = hits[hits.n_moments >= 2].groupby("selector").all_hit.mean()
        ht["all moments hit (≥2 moments)"] = multi
        ht = ht.reindex([s for s in ("uniform_8", "uniform_32", "clip_logdet_32", "clip_topk_32", "siglip_topk_32") if s in ht.index])
        rep.table(ht.reset_index(), "moment_hits", "Share of reader-defined evidence moments that contain at least "
                  "one selected frame, and for questions with two or more moments, the share where every moment is hit.", "{:.3f}")
        rep.data["moment_hits"] = ht.to_dict(orient="index")

        def fig_hits(mode):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=size(mode, 4.0, 2.4))
            names = {"uniform_8": "Uniform-8", "uniform_32": "Uniform-32", "clip_logdet_32": "CLIP log-det-32",
                     "clip_topk_32": "CLIP top-32", "siglip_topk_32": "SigLIP top-32"}
            x = np.arange(len(ht))
            ax.bar(x - 0.2, 100 * ht.share_hit, 0.4, color="#2a78d6", label="moments hit")
            ax.bar(x + 0.2, 100 * ht["all moments hit (≥2 moments)"].fillna(0), 0.4, color="#eb6834",
                   label="all moments hit (≥2)")
            ax.set_xticks(x)
            ax.set_xticklabels([names.get(s, s) for s in ht.index], rotation=20, ha="right")
            ax.set_ylabel("%")
            ax.legend(frameon=False, fontsize="small")
            ax.set_title("Do selectors reach the evidence?")
            return fig
        save(fig_hits, "fig5_moment_hits", d, rep.figures, "Evidence moments are found from the reader's own frame "
             "values, so no human annotation is needed.")
        rep.figure("fig5_moment_hits")
    syn = {"share_synergistic": float((pq.max_synergy >= TAU_SYN).mean()) if len(pq) else np.nan,
           "median_max_synergy": float(pq.max_synergy.median()) if len(pq) else np.nan}
    rep.data["synergy"] = syn
    rep.text(f"Pair synergy: {100 * syn['share_synergistic']:.1f}% of questions have a pair among their top-6 frames "
             f"whose joint gain exceeds the sum of single gains by ≥ {TAU_SYN} nats (median max synergy "
             f"{syn['median_max_synergy']:.2f}).")

    def fig_syn(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 3.6, 2.4))
        for cat, g in pq.groupby("category"):
            ax.hist(np.clip(g.max_synergy, -3, 3), bins=24, alpha=0.6, color=CATEGORY_COLORS.get(cat, "#8a8986"), label=cat)
        ax.axvline(TAU_SYN, color="#0b0b0b", lw=0.8, ls="--")
        ax.set_xlabel("Max pair synergy (nats, clipped to ±3)")
        ax.set_ylabel("Questions")
        ax.legend(frameon=False, fontsize="small")
        ax.set_title("Do frames help more together?")
        return fig
    if len(pq):
        save(fig_syn, "fig6_synergy", d, rep.figures, "Distribution of the largest pair synergy per question, by "
             "Video-MME category; right of the dashed line = evidence that needs two frames together.")
        rep.figure("fig6_synergy")

    # ---------------------------------------------------------------- 6. evidence maps (examples)
    ex = []
    for oc in OUTCOMES[1:]:
        g = pq[pq.outcome == oc].sort_values("max_e", ascending=False)
        ex += list(g.qid[:2])
    ex = ex[:6]

    def fig_maps(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(len(ex), 1, figsize=size(mode, 7.0, 1.25 * len(ex)), squeeze=False)
        for ax, qid in zip(axs[:, 0], ex):
            s = singles[qid]
            r = qs.loc[qid]
            a = LETTERS.index(r.answer)
            e = probe_signals(np.array(s["p0"]), np.array(s["P"]), a)["e"]
            ax.plot(np.array(s["cands"]) / 60, e, color="#2a78d6", lw=0.9)
            for lo, hi in moments(s["cands"], e, stride):
                ax.axvspan(lo / 60, hi / 60, color="#1baf7a", alpha=0.25)
            v = open_video(r.video)
            ax.scatter(np.array(secs_of(v.uniform_keys(32), v.index["native_fps"])) / 60, np.full(32, e.min()),
                       marker="|", color="#8a8986", s=40 if mode == "report" else 200, label="uniform-32")
            ax.axhline(TAU_E, color="#52514e", lw=0.6, ls="--")
            row = pq[pq.qid == qid].iloc[0]
            ax.set_title(f"{qid} · {r.task} · {row.outcome}: {r.question[:80]}", fontsize="x-small", loc="left")
            ax.set_ylabel("e(f)")
        axs[-1, 0].set_xlabel("Video time (minutes)")
        fig.tight_layout()
        return fig
    if ex:
        save(fig_maps, "fig7_evidence_maps", d, rep.figures, "Measured frame value e(f) over each video (blue), evidence "
             "moments (green), and where uniform-32 samples (grey ticks).")
        rep.figure("fig7_evidence_maps")

    # case strips: selection-limited questions (oracle frames vs uniform-32)
    sl = pq[pq.outcome == OUTCOMES[2]].sort_values("max_e", ascending=False).qid[:2].tolist()
    for n, qid in enumerate(sl):
        def strip(mode, qid=qid):
            import matplotlib.pyplot as plt
            r = qs.loc[qid]
            v = open_video(r.video)
            fig, axs = plt.subplots(2, 1, figsize=size(mode, 7.0, 2.6))
            for ax, c in zip(axs, ("uniform_32", "oracle_top8")):
                x = reads[(reads.qid == qid) & (reads.condition == c)].iloc[0]
                ax.imshow(frame_strip(v, x.frames, 8))
                ax.set_axis_off()
                ax.set_title(f"{INT_LABEL[c]}: answer {x.pred} ({'correct' if x.correct else 'wrong'}), p(correct)={x.p_correct:.2f}",
                             fontsize="small", loc="left")
            fig.suptitle(f"{qid}: {r.question[:110]} (correct: {r.answer})", fontsize="small", x=0.01, ha="left")
            return fig
        save(strip, f"case{n + 1}_{qid}", os.path.join(d, "cases"), None)
    rep.data["case_qids"] = sl
    rep.write()
    return rep.data
