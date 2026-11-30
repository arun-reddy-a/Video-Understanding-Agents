"""Smoke-test checks and runtime projections. check(exp, smoke) returns a dict; 'passed' is False if any
hard check fails. Projections scale the measured per-read and per-probe GPU times to the full run."""
import glob
import json
import os

import numpy as np

from .data import questions
from .framestore import is_packed, key_time, pack_paths
from .paths import exp_dir
from .team_protocol import read_resumable

EXPS = {1: "exp1_selectors_at_scale", 2: "exp2_failure_anatomy", 3: "exp3_new_methods"}


def _chron(row):
    if "reversed" in row["condition"]:
        return True
    t = [float(k[1:]) if k[0] == "g" else int(k[1:]) for k in row["frames"] if k[0] == row["frames"][0][0]]
    mixed = len({k[0] for k in row["frames"]}) > 1
    return mixed or all(b > a for a, b in zip(t, t[1:]))


def _read_checks(rows, budgets):
    bad = {"budget": [], "order": [], "p": []}
    for r in rows:
        b = budgets(r["condition"])
        if b is not None and not (b - 2 <= r["n_frames"] <= b):
            bad["budget"].append((r["qid"], r["condition"], r["n_frames"]))
        if not _chron(r):
            bad["order"].append((r["qid"], r["condition"]))
        p = np.asarray(r["p"], float)
        if not np.isfinite(p).all() or abs(p.sum() - 1) > 1e-3:
            bad["p"].append((r["qid"], r["condition"]))
    return {k: v[:5] for k, v in bad.items() if v}


def _outputs(d):
    figs = glob.glob(os.path.join(d, "figures", "*.pdf"))
    posters = glob.glob(os.path.join(d, "poster", "*.png"))
    tables = glob.glob(os.path.join(d, "tables", "*.tex"))
    return {"figures_pdf": len(figs), "poster_png": len(posters), "tables_tex": len(tables),
            "summary_md": os.path.exists(os.path.join(d, "summary.md")),
            "report_data": os.path.exists(os.path.join(d, "report_data.json"))}


def _mean_T(split):
    Ts = []
    for v in questions(split).video.unique():
        if is_packed(v):
            Ts.append(json.load(open(pack_paths(v)[1]))["n_sec"])
    return float(np.mean(Ts)) if Ts else 560.0


def check(exp, smoke=True):
    d = exp_dir(EXPS[exp], smoke)
    out = {"exp": exp, "outputs": _outputs(d)}
    hard = []
    o = out["outputs"]
    hard.append(o["summary_md"] and o["report_data"] and o["figures_pdf"] >= 3 and o["tables_tex"] >= 2
                and o["poster_png"] >= 3)

    if exp == 1:
        from exp1_selectors_at_scale.run import CONDITIONS
        rows = read_resumable(os.path.join(d, "results", "reads.jsonl"))
        qids = {r["qid"] for r in rows}
        missing = [(q, c) for q in qids for c in CONDITIONS if not any(r["qid"] == q and r["condition"] == c for r in rows)]
        budget = lambda c: {"uniform_64": 64, "uniform_128": 128}.get(c, 32)
        bad = _read_checks(rows, budget)
        out.update(questions=len(qids), rows=len(rows), missing=missing[:5], bad=bad)
        hard += [not missing, not bad]
        rd = json.load(open(os.path.join(d, "report_data.json"))) if o["report_data"] else {}
        rp = rd.get("reproduction", [])
        uni = next((r for r in rp if r["ours"] == "uniform"), None)
        out["uniform_reproduction"] = uni
        if uni:
            hard.append(uni["argmax agreement %"] >= 93.0)
        ms = {c: np.mean([r["read_ms"] for r in rows if r["condition"] == c]) for c in CONDITIONS}
        out["read_ms"] = {c: round(v) for c, v in ms.items()}
        out["projected_full_hours"] = round(1.15 * 900 * sum(ms.values()) / 1000 / 3600, 2)

    if exp == 2:
        reads = read_resumable(os.path.join(d, "results", "reads.jsonl"))
        probes = read_resumable(os.path.join(d, "results", "probes.jsonl"))
        singles = [p for p in probes if p["kind"] == "single"]
        pairs = [p for p in probes if p["kind"] == "pairs"]
        qids = {p["qid"] for p in singles}
        conds = {"blind", "uniform_8", "uniform_32", "uniform_32_reversed", "clip_logdet_32", "oracle_top2",
                 "oracle_top4", "oracle_top8", "oracle8+uniform24", "oracle4+low4", "oracle4+low12", "oracle4+low28"}
        missing = [(q, c) for q in qids for c in conds if not any(r["qid"] == q and r["condition"] == c for r in reads)]
        shape_ok = all(len(p["P"]) == len(p["cands"]) for p in singles) and all(len(p["P"]) == 15 for p in pairs)
        bad = _read_checks(reads, lambda c: None)
        out.update(questions=len(qids), reads=len(reads), missing=missing[:5], probe_shapes_ok=shape_ok, bad=bad,
                   pair_rows=len(pairs))
        hard += [not missing, shape_ok, not bad, len(pairs) == len(qids)]
        per_cand = np.mean([p["seconds"] / max(len(p["cands"]), 1) for p in singles])
        read_s = np.mean([r["read_ms"] for r in reads]) / 1000
        T = _mean_T("medium_A")
        out["probe_s_per_candidate"] = round(float(per_cand), 4)
        out["read_s"] = round(float(read_s), 3)
        out["mean_T_medium_A"] = round(T)
        proj = {}
        for stride in (3, 4, 5, 6):
            per_q = (T / stride) * per_cand + 12 * read_s + 15 * per_cand * 1.2
            proj[stride] = {n: round(1.1 * n * per_q / 3600, 2) for n in (450, 300)}
        out["projected_full_hours"] = proj

    if exp == 3:
        side = read_resumable(os.path.join(d, "results", "side.jsonl"))
        dev = read_resumable(os.path.join(d, "results", "dev_reads.jsonl"))
        test = read_resumable(os.path.join(d, "results", "test_reads.jsonl"))
        frozen = os.path.exists(os.path.join(d, "frozen_config.json"))
        tq = {r["qid"] for r in test}
        complete = all(any(r["qid"] == q and r["condition"] == c for r in test) for q in tq for c in ("A", "B", "uniform_8"))
        hyps = [s for s in side if s["kind"] == "hyp"]
        bad = _read_checks(dev + test, lambda c: 8 if c == "uniform_8" else 32 if c not in ("blind",) else None)
        out.update(hyp_rows=len(hyps), dev_reads=len(dev), test_questions=len(tq), test_complete=complete,
                   frozen_config=frozen, bad=bad,
                   example_hyps=[h["hyps"] for h in hyps[:2]])
        hard += [frozen, complete, not bad, len(hyps) > 0]
        probes = [s for s in side if s["kind"].endswith(("logdet", "_A"))]
        per_cand = np.mean([p["seconds"] / max(len(p["pool"]), 1) for p in probes]) if probes else np.nan
        read_s = np.mean([r["read_ms"] for r in dev + test]) / 1000
        out["probe_s_per_candidate"] = round(float(per_cand), 4)
        out["read_s"] = round(float(read_s), 3)
        proj = {}
        for C in (48, 40, 32):
            for nB in (150, 100):
                hyp_h = 0.15
                dev_h = (450 * 6 * read_s + nB * (5 * read_s + C * per_cand)) / 3600
                test_h = 900 * (3 * read_s + C * per_cand) / 3600       # A, base read, B (A+B not run)
                proj[f"C={C},devB={nB}"] = round(1.1 * (hyp_h + dev_h + test_h), 2)
        out["projected_full_hours"] = proj

    out["passed"] = bool(all(hard))
    return out
