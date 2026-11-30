"""Why does option-variance selection fail? CPU-only diagnostics on the k=16 test runs.

1. Where the selected frames are: temporal coverage, span, near-duplicates.
2. What variance measures: its correlation with relevance and with overall option similarity.
3. Which option the top-variance frames point to (the odd-one-out text bias).
4. Per-task accuracy against uniform, and accuracy vs. coverage within a method.
Writes results/tables/diagnose_*.csv and prints a summary.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from analyze import CATEGORY, ENC, OPT, RES, TAB
from embed import EMB
from prep import META
from select_frames import scores, z

ev = pd.read_csv(os.path.join(RES, "eval.csv"))
ev = ev[(ev.split == "test") & (ev.enc == ENC) & (ev.opt == OPT)]
alpha = open(os.path.join(RES, "alpha.txt")).read().strip()
B = f"blend_a{alpha}"
qs = pd.read_csv(os.path.join(META, "questions.csv")).set_index("question_id")
T_EMB = np.load(os.path.join(META, "text_emb.npz"))
os.makedirs(TAB, exist_ok=True)
METHODS = ["uniform", "relevance", "var_raw", B, "max_opt", "per_option"]

rows, qrows = [], []
cache = {}
for qid in ev.question_id.unique():
    q = qs.loc[qid]
    if q.videoID not in cache:
        cache = {q.videoID: np.load(os.path.join(EMB, f"{q.videoID}.npz"))[ENC]}
    F = cache[q.videoID]
    T = len(F)
    sc = scores(F, T_EMB[f"{ENC}/{qid}/q"], T_EMB[f"{ENC}/{qid}/{OPT}"])
    opt_only = T_EMB[f"{ENC}/{qid}/opt_only"].astype(np.float32)
    C = opt_only @ opt_only.T
    np.fill_diagonal(C, np.nan)
    ooo = int(np.nanmean(C, 1).argmin())
    rz = z(sc["relevance"])
    top_var = np.argsort(-sc["var_raw"])[:16]
    vote = np.bincount(sc["S"][top_var].argmax(1), minlength=4).argmax()
    vote_z = np.bincount(sc["Sz"][np.argsort(-sc["var_z"])[:16]].argmax(1), minlength=4).argmax()
    qrows.append({
        "question_id": qid, "task_type": q.task_type, "category": CATEGORY[q.task_type],
        "rho(var,relevance)": spearmanr(sc["var_raw"], sc["relevance"]).statistic,
        "rho(var,mean_opt)": spearmanr(sc["var_raw"], sc["mean_opt"]).statistic,
        "rho(var_z,relevance)": spearmanr(sc["var_z"], sc["relevance"]).statistic,
        "relevance z of top-var frames": rz[top_var].mean(),
        "top-var vote = answer": int(vote == q.answer_idx), "top-var vote = odd-one-out": int(vote == ooo),
        "top-var_z vote = answer": int(vote_z == q.answer_idx),
        "option text spread": float(1 - np.nanmean(C)),
        "frac frames whose best option = odd-one-out": float((sc["S"].argmax(1) == ooo).mean()),
    })
    for m in METHODS:
        r = ev[(ev.question_id == qid) & (ev.method == m) & (ev.k == 16)]
        if r.empty:
            continue
        r = r.iloc[0]
        f = np.sort(np.array(json.loads(r.frames)))
        rows.append({"question_id": qid, "method": m, "correct": r.correct,
                     "coverage": len(np.unique(f * 16 // T)) / 16, "span": (f[-1] - f[0]) / T,
                     "near_dup": float(np.mean(np.diff(f) <= 2)),
                     "relevance_z": float(rz[f].mean())})

fr = pd.DataFrame(rows)
qd = pd.DataFrame(qrows)
g = fr.groupby("method").agg(acc=("correct", "mean"), coverage=("coverage", "mean"), span=("span", "mean"),
                              near_dup=("near_dup", "mean"), relevance_z=("relevance_z", "mean")).reindex(METHODS)
g.to_csv(os.path.join(TAB, "diagnose_frames.csv"))
print("== where the selected frames are (k=16)\n", g.round(3).to_string())

# accuracy vs coverage inside each similarity method
cov = []
for m in METHODS[1:]:
    d = fr[fr.method == m]
    hi = d.coverage > d.coverage.median()
    cov.append({"method": m, "acc | low coverage": d[~hi].correct.mean(), "acc | high coverage": d[hi].correct.mean(),
                "n_low": int((~hi).sum())})
cov = pd.DataFrame(cov)
cov.to_csv(os.path.join(TAB, "diagnose_coverage_acc.csv"), index=False)
print("\n== accuracy vs coverage within method\n", cov.round(3).to_string(index=False))

s = qd.drop(columns=["question_id", "task_type", "category"]).mean()
s.to_csv(os.path.join(TAB, "diagnose_scores.csv"))
print("\n== what option variance measures (mean over questions)\n", s.round(3).to_string())

piv = fr.pivot_table(index="question_id", columns="method", values="correct")
piv = piv.join(qs[["task_type"]])
piv["category"] = piv.task_type.map(CATEGORY)
per = piv.groupby("task_type")[METHODS].mean()
per["n"] = piv.groupby("task_type").size()
per.to_csv(os.path.join(TAB, "diagnose_per_task.csv"))
print("\n== accuracy per task type\n", per.round(2).to_string())
