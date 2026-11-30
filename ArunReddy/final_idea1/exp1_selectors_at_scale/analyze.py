"""Experiment 1 analysis: tables, figures, summary.md and report_data.json from results/reads.jsonl."""
import json
import os

import numpy as np
import pandas as pd

from common.data import CATEGORY, questions
from common.features import Features
from common.framestore import key_time, open_video
from common.paths import CODE_META
from common.plotting import color, frame_strip, label, save, size
from common.report import Report
from common.selectors import geometry
from common.stats import clustered_ols, fmt_ci, mean_ci, paired, wide
from common.team_protocol import LETTERS

from .run import CONDITIONS

REF = "clip_logdet_b0.25"
SELECTORS = ["siglip_relevance_topk", "siglip_logdet_b0.25", "blend_a0.75+spread", "seg_varz_optonly",
             "clip_logdet_optaware"]
CONTRASTS = [
    ("Encoder: SigLIP vs CLIP (same log-det rule)", "siglip_logdet_b0.25", "clip_logdet_b0.25"),
    ("Option-aware quality in CLIP log-det", "clip_logdet_optaware", "clip_logdet_b0.25"),
    ("Set rule: log-det vs top-k (SigLIP relevance)", "siglip_logdet_b0.25", "siglip_relevance_topk"),
    ("Midterm spread fix vs top-k", "blend_a0.75+spread", "siglip_relevance_topk"),
    ("Option-only stratified variance vs uniform", "seg_varz_optonly", "uniform"),
    ("Log-det (CLIP) vs uniform", "clip_logdet_b0.25", "uniform"),
    ("64 vs 32 uniform frames", "uniform_64", "uniform"),
    ("128 vs 32 uniform frames", "uniform_128", "uniform"),
]


def load(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "results", "reads.jsonl"))]
    df = pd.DataFrame(rows)
    q = questions("long_test").set_index("qid")
    df["category"] = df.qid.map(q.category)
    df["midterm_touched"] = df.qid.map(q.midterm_touched)
    df["correct"] = df.correct.astype(float)
    team = pd.DataFrame([json.loads(l) for l in open(os.path.join(CODE_META, "team_long_results.jsonl"))])
    team["pred_argmax"] = team.p.apply(lambda p: LETTERS[int(np.argmax(p))])
    team["correct_argmax"] = (team.pred_argmax == team.answer).astype(float)
    return df, team, q


def frame_secs(keys, fps):
    return np.array([key_time(k, fps) for k in keys])


def main(d, smoke=False):
    df, team, q = load(d)
    rep = Report(d, "exp1", "Experiment 1 — Existing selectors at full scale, and what drives their gains")
    conds = [c for c in CONDITIONS if c in set(df.condition)]
    nq = df.groupby("condition").qid.nunique()
    rep.data["n_questions"] = nq.to_dict()
    rep.text(f"Video-MME long (test), {int(nq.max())} questions on {df.video.nunique()} videos, frozen "
             f"Qwen2.5-VL-7B reader, 32 frames unless named. Conditions were pre-registered (PREREGISTRATION.md).")

    # ---------------------------------------------------------------- 1. reproduction of the team runs
    rep.text("## 1. Reproduction of the team's saved runs (protocol rule 5)")
    rp = []
    for ours, theirs in (("uniform", "uniform"), (REF, "clip_logdet_b0.25"), ("uniform", "blind")):
        if theirs == "blind":
            continue
        a = df[df.condition == ours].set_index("qid")
        b = team[team.condition == theirs].set_index("qid")
        s = a.index.intersection(b.index)
        if len(s) == 0:
            continue
        pa = np.stack(a.loc[s, "p"].to_numpy())
        pb = np.stack(b.loc[s, "p"].to_numpy())
        rp.append({"ours": ours, "team": theirs, "n": len(s),
                   "argmax agreement %": 100 * float((pa.argmax(1) == pb.argmax(1)).mean()),
                   "mean |dp|": float(np.abs(pa - pb).mean()),
                   "acc ours %": 100 * a.loc[s, "correct"].mean(), "acc team %": 100 * b.loc[s, "correct_argmax"].mean()})
    rp = pd.DataFrame(rp)
    if len(rp):
        rep.table(rp, "reproduction", "Agreement with the team's saved Video-MME long runs (same questions).", "{:.2f}")
        rep.data["reproduction"] = rp.to_dict(orient="records")

    # ---------------------------------------------------------------- 2. main table
    rep.text("## 2. Main results")
    main_rows = []
    team_blind = team[team.condition == "blind"]
    if len(team_blind):
        m, lo, hi = mean_ci(team_blind.correct_argmax, team_blind.video)
        main_rows.append({"method": "No frames (team run)", "n": len(team_blind), "acc [95% CI]": fmt_ci(m, lo, hi),
                          "log p(correct)": float(np.log(np.clip(team_blind.p_correct, 1e-12, 1)).mean()),
                          "vs CLIP log-det": "–", "vs uniform": "–", "Δ log p vs CLIP log-det": "–", "tokens": np.nan})
    for c in conds:
        x = df[df.condition == c]
        m, lo, hi = mean_ci(x.correct, x.video)
        lm, llo, lhi = mean_ci(x.logp_correct, x.video)
        vr, vu, vl = paired(df, c, REF), paired(df, c, "uniform"), paired(df, c, REF, "logp_correct")
        main_rows.append({"method": label(c), "n": len(x), "acc [95% CI]": fmt_ci(m, lo, hi),
                          "log p(correct)": lm,
                          "vs CLIP log-det": "–" if c == REF else fmt_ci(vr["diff"], vr["lo"], vr["hi"], signed=True),
                          "vs uniform": "–" if c == "uniform" else fmt_ci(vu["diff"], vu["lo"], vu["hi"], signed=True),
                          "Δ log p vs CLIP log-det": "–" if c == REF else fmt_ci(vl["diff"], vl["lo"], vl["hi"], 1, 3, True),
                          "tokens": float(x.n_tokens.mean())})
        rep.data.setdefault("main", {})[c] = dict(acc=m, lo=lo, hi=hi, logp=lm, vs_ref=vr, vs_uniform=vu, vs_ref_logp=vl,
                                                  tokens=float(x.n_tokens.mean()), n=len(x))
    rep.table(pd.DataFrame(main_rows), "main", "Accuracy on Video-MME long with paired differences (points) "
              "against our CLIP log-det and uniform; intervals resample videos.", "{:.3f}")

    def forest(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=size(mode, 7.0, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
        names = [c for c in conds if c != REF]
        for i, c in enumerate(names[::-1]):
            for ax, val, sc in ((axs[0], "correct", 100), (axs[1], "logp_correct", 1)):
                p = paired(df, c, REF, val)
                ax.errorbar(sc * p["diff"], i, xerr=[[sc * (p["diff"] - p["lo"])], [sc * (p["hi"] - p["diff"])]],
                            fmt="o", color=color(c), capsize=3)
        for ax in axs:
            ax.axvline(0, color="#52514e", lw=0.8)
        axs[0].set_yticks(range(len(names)))
        axs[0].set_yticklabels([label(c) for c in names[::-1]])
        axs[0].set_xlabel("Accuracy difference vs CLIP log-det (points)")
        axs[1].set_xlabel("Δ log p(correct) vs CLIP log-det")
        fig.suptitle("Paired differences against the strongest team baseline (95% video-bootstrap CI)", y=1.02)
        return fig
    save(forest, "fig1_forest_vs_logdet", d, rep.figures,
         "Each selector minus CLIP log-det on the same questions: accuracy (left) and log-probability of the correct "
         "answer (right). Intervals crossing zero are not significant under the protocol.")
    rep.figure("fig1_forest_vs_logdet")

    # untouched subset
    un = df[~df.midterm_touched.astype(bool)]
    if un.qid.nunique() and un.qid.nunique() < df.qid.nunique():
        rows = []
        for c in conds:
            x = un[un.condition == c]
            m, lo, hi = mean_ci(x.correct, x.video)
            v = paired(un, c, REF)
            rows.append({"method": label(c), "n": len(x), "acc [95% CI]": fmt_ci(m, lo, hi),
                         "vs CLIP log-det": "–" if c == REF else fmt_ci(v["diff"], v["lo"], v["hi"], signed=True)})
        rep.table(pd.DataFrame(rows), "main_untouched", "Same comparison on the questions whose videos the midterm "
                  "never used (no possible tuning leakage).")

    # ---------------------------------------------------------------- 3. attribution
    rep.text("## 3. Attribution: encoder, option information, set rule, frame count")
    at = []
    for name, a, b in CONTRASTS:
        if a in set(df.condition) and b in set(df.condition):
            p, pl = paired(df, a, b), paired(df, a, b, "logp_correct")
            at.append({"contrast": name, "a": label(a), "b": label(b), "Δ acc [95% CI]": fmt_ci(p["diff"], p["lo"], p["hi"], signed=True),
                       "Δ log p [95% CI]": fmt_ci(pl["diff"], pl["lo"], pl["hi"], 1, 3, True), "n": p["n"],
                       "_d": p["diff"], "_lo": p["lo"], "_hi": p["hi"]})
    at = pd.DataFrame(at)
    if len(at):
        rep.table(at.drop(columns=["_d", "_lo", "_hi"]), "attribution", "Controlled contrasts: each row changes one factor.")
        rep.data["attribution"] = at.drop(columns=["a", "b"]).to_dict(orient="records")

        def attr(mode):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=size(mode, 5.6, 2.8))
            for i, (_, r) in enumerate(at.iloc[::-1].iterrows()):
                ax.errorbar(100 * r["_d"], i, xerr=[[100 * (r["_d"] - r["_lo"])], [100 * (r["_hi"] - r["_d"])]], fmt="s",
                            color="#2a78d6" if r["_d"] >= 0 else "#e34948", capsize=3)
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_yticks(range(len(at)))
            ax.set_yticklabels(at.contrast[::-1])
            ax.set_xlabel("Accuracy difference (points), 95% CI")
            ax.set_title("What changes accuracy? One factor at a time")
            return fig
        save(attr, "fig2_attribution", d, rep.figures, "Each contrast changes a single factor (encoder, option "
             "information, selection rule, or number of frames) and reports the paired accuracy difference.")
        rep.figure("fig2_attribution")

    # ---------------------------------------------------------------- 4. per task / category
    rep.text("## 4. Where each selector helps or hurts (task types)")
    acc_task = df.pivot_table(index="task", columns="condition", values="correct", aggfunc="mean") * 100
    acc_task = acc_task[[c for c in conds if c in acc_task]]
    acc_task["n"] = df[df.condition == "uniform"].groupby("task").size()
    rep.table(acc_task.reset_index().round(1), "acc_by_task", "Accuracy (%) per Video-MME task type.", "{:.1f}")
    delta = acc_task[[c for c in conds if c != REF and c in acc_task]].sub(acc_task[REF], axis=0)

    def heat(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 6.4, 3.6))
        v = np.nanmax(np.abs(delta.to_numpy())) if delta.size else 1
        im = ax.imshow(delta.to_numpy(), cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(delta.shape[1]))
        ax.set_xticklabels([label(c) for c in delta.columns], rotation=35, ha="right")
        ax.set_yticks(range(delta.shape[0]))
        ax.set_yticklabels([f"{t} (n={int(acc_task.n.get(t, 0))})" for t in delta.index])
        for i in range(delta.shape[0]):
            for j in range(delta.shape[1]):
                val = delta.iat[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:+.0f}", ha="center", va="center", fontsize="x-small")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Accuracy vs CLIP log-det (points)")
        ax.set_title("Per-task accuracy difference against CLIP log-det")
        return fig
    if delta.size:
        save(heat, "fig3_task_heatmap", d, rep.figures, "Accuracy difference against CLIP log-det per task type "
             "(blue = better). Small tasks have wide uncertainty; n is shown per row.")
        rep.figure("fig3_task_heatmap")

    # ---------------------------------------------------------------- 5. selection geometry
    rep.text("## 5. Selection geometry: how spread out, bursty and redundant each selector is")
    feats = Features()
    geo = []
    ref_sets = {}
    for (qid, vid), g in df.groupby(["qid", "video"]):
        v = open_video(vid)
        fps = v.index["native_fps"]
        F = feats.video(vid)["clip"]
        T = len(F)
        sets = {r.condition: np.clip(np.round(frame_secs(r.frames, fps)).astype(int), 0, T - 1) for r in g.itertuples()}
        ref = set(sets.get(REF, []).tolist())
        for c, secs in sets.items():
            if not len(secs):
                continue
            gm = geometry(secs, T, F)
            gm.update(qid=qid, video=vid, condition=c,
                      overlap_ref=len(ref & set(secs.tolist())) / max(len(set(secs.tolist())), 1) if ref else np.nan)
            geo.append(gm)
        ref_sets[qid] = sets
    geo = pd.DataFrame(geo)
    gs = geo.groupby("condition")[["coverage", "burst60", "span_frac", "redundancy", "overlap_ref"]].mean()
    gs = gs.reindex([c for c in conds if c in gs.index])
    accs = df.groupby("condition").correct.mean() * 100
    gs["accuracy %"] = accs
    gt = gs.reset_index()
    gt["condition"] = gt.condition.map(label)
    rep.table(gt, "geometry", "Mean selection geometry per method: share of 32 equal segments covered, most frames "
              "in any 60 s window, span, mean pairwise CLIP similarity, and overlap with CLIP log-det's frames.", "{:.3f}")
    rep.data["geometry"] = gs.to_dict(orient="index")

    def geo_fig(mode):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, 2, figsize=size(mode, 7.0, 2.8))
        for c, r in gs.iterrows():
            for ax, x in ((axs[0], "coverage"), (axs[1], "redundancy")):
                ax.scatter(r[x], r["accuracy %"], s=60 if mode == "report" else 260, color=color(c), zorder=3)
                ax.annotate(label(c), (r[x], r["accuracy %"]), fontsize="x-small", xytext=(4, 3), textcoords="offset points")
        axs[0].set_xlabel("Segment coverage (share of 32 segments hit)")
        axs[1].set_xlabel("Redundancy (mean pairwise CLIP cosine)")
        axs[0].set_ylabel("Accuracy (%)")
        fig.suptitle("Spread-out, non-redundant sets read better", y=1.02)
        return fig
    save(geo_fig, "fig4_geometry_vs_accuracy", d, rep.figures, "Each point is a method: accuracy against how much "
         "of the video its frames cover (left) and how redundant they are (right).")
    rep.figure("fig4_geometry_vs_accuracy")

    # ---------------------------------------------------------------- 6. what predicts a win over CLIP log-det
    rep.text("## 6. What predicts whether a selector beats CLIP log-det on a question")
    lp = wide(df, "logp_correct")
    team_blind_c = team[team.condition == "blind"].set_index("qid").correct_argmax
    spread = {}
    for qid in df.qid.unique():
        O = feats.q("siglip", qid, "opt_only")
        G = O @ O.T
        spread[qid] = 1 - G[np.triu_indices(len(O), 1)].mean()
    reg = []
    gi = geo.set_index(["qid", "condition"])
    for c in SELECTORS:
        if c not in lp or REF not in lp:
            continue
        for (qid, vid), row in lp.iterrows():
            try:
                g1, g0 = gi.loc[(qid, c)], gi.loc[(qid, REF)]
            except KeyError:
                continue
            reg.append({"y": row[c] - row[REF], "video": vid, "condition": c,
                        "d_coverage": g1.coverage - g0.coverage, "d_burst60": g1.burst60 - g0.burst60,
                        "d_redundancy": g1.redundancy - g0.redundancy,
                        "blind_correct": float(team_blind_c.get(qid, np.nan)),
                        "option_spread": spread[qid], "reasoning": float(q.category.get(qid) == "Reasoning"),
                        "synopsis": float(q.category.get(qid) == "Synopsis")})
    reg = pd.DataFrame(reg).dropna()
    if len(reg) > 30:
        X = reg[["d_coverage", "d_burst60", "d_redundancy", "blind_correct", "option_spread", "reasoning", "synopsis"]]
        X = (X - X.mean()) / (X.std() + 1e-9)
        X = pd.concat([X, pd.get_dummies(reg.condition, drop_first=True, dtype=float)], axis=1)
        coef, fit = clustered_ols(reg.y, X, reg.video)
        ct = coef.reset_index().rename(columns={"index": "predictor"})
        rep.table(ct, "win_predictors", "OLS of Δ log p(correct) (selector − CLIP log-det), pooled over the five "
                  "selectors, standardised predictors, condition fixed effects, errors clustered by video.", "{:.4f}")
        rep.data["win_predictors"] = ct.to_dict(orient="records")
        keep = ct[ct.predictor.isin(["d_coverage", "d_burst60", "d_redundancy", "blind_correct", "option_spread",
                                     "reasoning", "synopsis"])]

        def coef_fig(mode):
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=size(mode, 4.6, 2.6))
            for i, r in enumerate(keep.itertuples()):
                ax.errorbar(r.coef, i, xerr=[[r.coef - r.lo], [r.hi - r.coef]], fmt="o",
                            color="#2a78d6" if r.coef >= 0 else "#e34948", capsize=3)
            ax.axvline(0, color="#52514e", lw=0.8)
            ax.set_yticks(range(len(keep)))
            ax.set_yticklabels(["Δ coverage", "Δ burstiness (60 s)", "Δ redundancy", "answerable without frames",
                                "option-text spread", "reasoning question", "synopsis question"][:len(keep)])
            ax.set_xlabel("Effect on Δ log p(correct) per 1 SD (95% CI)")
            ax.set_title("What predicts beating CLIP log-det")
            return fig
        save(coef_fig, "fig5_win_predictors", d, rep.figures, "Standardised regression coefficients: which question "
             "and selection properties predict a selector doing better than CLIP log-det on a question.")
        rep.figure("fig5_win_predictors")

    # option-text spread tertiles and blind-answerable split
    rows = []
    sp = pd.Series(spread)
    terc = pd.qcut(sp.rank(method="first"), 3, labels=["low", "mid", "high"])
    for c in SELECTORS:
        for grp_name, grp in (("option spread", terc), ("answerable w/o frames", team_blind_c.map({1.0: "yes", 0.0: "no"}))):
            for lvl in grp.dropna().unique():
                ids = set(grp[grp == lvl].index)
                sub = df[df.qid.isin(ids)]
                p = paired(sub, c, REF)
                rows.append({"method": label(c), "split": grp_name, "group": str(lvl), "n": p["n"],
                             "Δ acc vs CLIP log-det": fmt_ci(p["diff"], p["lo"], p["hi"], signed=True)})
    if rows:
        rep.table(pd.DataFrame(rows), "subgroups", "Paired accuracy difference against CLIP log-det by option-text "
                  "spread tertile (1 − mean pairwise SigLIP cosine of the option-only texts) and by whether the "
                  "no-frames reader already answers the question.")

    # ---------------------------------------------------------------- 7. accuracy vs tokens
    cost = df.groupby("condition").agg(acc=("correct", "mean"), tokens=("n_tokens", "mean")).reindex(conds)

    def cost_fig(mode):
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=size(mode, 3.6, 2.8))
        u = cost.loc[[c for c in ("uniform", "uniform_64", "uniform_128") if c in cost.index]]
        ax.plot(u.tokens, 100 * u.acc, "-o", color="#8a8986", label="Uniform 32/64/128")
        for c, r in cost.iterrows():
            if not c.startswith("uniform"):
                ax.scatter(r.tokens, 100 * r.acc, color=color(c), s=40 if mode == "report" else 200, zorder=3, label=label(c))
        ax.set_xscale("log")
        ax.set_xlabel("Reader tokens per question (log)")
        ax.set_ylabel("Accuracy (%)")
        ax.legend(fontsize="x-small", frameon=False, loc="lower right")
        ax.set_title("Selection vs simply reading more frames")
        return fig
    save(cost_fig, "fig6_accuracy_vs_tokens", d, rep.figures, "Accuracy against reader tokens: 32 selected frames "
         "compared with reading 64 or 128 uniform frames.")
    rep.figure("fig6_accuracy_vs_tokens")

    # ---------------------------------------------------------------- 8. frame timelines + case strips
    corr = wide(df, "correct")
    if len(corr):
        var = corr[[c for c in conds if c in corr and not c.startswith("uniform_")]].std(axis=1).sort_values(ascending=False)
        examples = list(var.index[:3])

        def timeline(mode):
            import matplotlib.pyplot as plt
            fig, axs = plt.subplots(len(examples), 1, figsize=size(mode, 7.0, 1.5 * len(examples)), squeeze=False)
            for ax, (qid, vid) in zip(axs[:, 0], examples):
                g = df[df.qid == qid]
                fps = open_video(vid).index["native_fps"]
                T = open_video(vid).n_sec
                show = [c for c in conds if c in set(g.condition) and not c.startswith("uniform_")]
                for i, c in enumerate(show):
                    r = g[g.condition == c].iloc[0]
                    ax.scatter(frame_secs(r.frames, fps) / 60, np.full(len(r.frames), i), marker="|",
                               s=80 if mode == "report" else 400, color=color(c))
                    ax.text(T / 60 * 1.01, i, f"{'✓' if r.correct else '✗'} p={r.p_correct:.2f}", va="center", fontsize="x-small")
                ax.set_yticks(range(len(show)))
                ax.set_yticklabels([label(c) for c in show], fontsize="x-small")
                ax.set_xlim(0, T / 60 * 1.12)
                ax.set_title(f"{qid} ({q.task.get(qid, '')}): {q.question.get(qid, '')[:90]}", fontsize="small", loc="left")
            axs[-1, 0].set_xlabel("Video time (minutes)")
            fig.tight_layout()
            return fig
        save(timeline, "fig7_frame_timelines", d, rep.figures, "Where each method's 32 frames fall in three videos on "
             "which the methods disagree most; right: correct/incorrect and p(correct).")
        rep.figure("fig7_frame_timelines")

        # case strips: biggest wins / losses of the option-aware log-det vs CLIP log-det
        lpw = wide(df, "p_correct")
        best = max(SELECTORS, key=lambda c: rep.data["main"].get(c, {}).get("acc", -1)) if rep.data.get("main") else None
        if best and best in lpw and REF in lpw:
            dd = (lpw[best] - lpw[REF]).sort_values()
            cases = list(dd.index[-2:][::-1]) + list(dd.index[:2])
            for n, (qid, vid) in enumerate(cases):
                def strip(mode, qid=qid, vid=vid):
                    import matplotlib.pyplot as plt
                    fig, axs = plt.subplots(2, 1, figsize=size(mode, 7.0, 2.6))
                    v = open_video(vid)
                    for ax, c in zip(axs, (REF, best)):
                        r = df[(df.qid == qid) & (df.condition == c)].iloc[0]
                        ax.imshow(frame_strip(v, r.frames, 8))
                        ax.set_axis_off()
                        ax.set_title(f"{label(c)}: answer {r.pred} ({'correct' if r.correct else 'wrong'}), "
                                     f"p(correct)={r.p_correct:.2f}", fontsize="small", loc="left")
                    fig.suptitle(f"{qid}: {q.question.get(qid, '')[:110]} (correct: {q.answer.get(qid, '')})",
                                 fontsize="small", x=0.01, ha="left")
                    return fig
                save(strip, f"case{n + 1}_{qid}", os.path.join(d, "cases"), None)
            rep.data["cases"] = {"method": best, "qids": [c[0] for c in cases]}
            rep.text(f"Case strips (`cases/figures/`): two largest wins and two largest losses of **{label(best)}** "
                     f"against CLIP log-det: {', '.join(c[0] for c in cases)}.")
    rep.write()
    return rep.data
