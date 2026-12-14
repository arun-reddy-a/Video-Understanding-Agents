"""Reproduces the Idea 3 numbers in the final report (Table 5, RQ1/RQ2 text, Figure 5) from the saved reader rows.

    python analysis/report_numbers.py            # run from SaiChaganty/idea3_final

Video-MME CLIP log-det comes from Karan's saved rows (kept in ../idea3_search_reader/reader_karan/example);
uniform is our own run through the same frame pipeline (condition `uniform_check`). CG-Bench and LVBench rows
hold all conditions, re-run on our video copies. Intervals: 1,000 video-level bootstrap resamples, seed 0.
"""
import collections
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
KARAN = os.path.join(HERE, "..", "..", "idea3_search_reader", "reader_karan", "example", "qwen25_long_results.jsonl")
SWEEP = ["tree_new_vo", "mix8_new_vo", "mix16_new_vo", "mix24_new_vo", "uniform"]  # B_u = 0, 8, 16, 24, 32


def rows(path):
    return [json.loads(line) for line in open(path)]


def by_condition(rs):
    out = collections.defaultdict(dict)
    for r in rs:
        out[r["condition"].replace("uniform_check", "uniform")][r["qid"]] = r
    return out


def boot(by, f, n=1000, seed=0):
    """Mean of f(qid) over questions shared by all conditions, with a video-level bootstrap interval (in %)."""
    qs = sorted(set.intersection(*(set(v) for v in by.values())))
    video = {q: next(iter(by.values()))[q]["video"] for q in qs}
    vids = sorted(set(video.values()))
    groups = [np.array([f(q) for q in qs if video[q] == v], float) for v in vids]
    s = np.array([g.sum() for g in groups])
    c = np.array([len(g) for g in groups])
    pick = np.random.default_rng(seed).integers(0, len(s), size=(n, len(s)))
    res = s[pick].sum(1) / c[pick].sum(1)
    return 100 * s.sum() / c.sum(), 100 * np.percentile(res, 2.5), 100 * np.percentile(res, 97.5)


def load():
    vm = by_condition(rows(os.path.join(RESULTS, "videomme_reader_results.jsonl")))
    vm["logdet"] = {r["qid"]: r for r in rows(KARAN) if r["condition"] == "clip_logdet_b0.25"}
    cg = by_condition(rows(os.path.join(RESULTS, "cgbench_test_reader_results.jsonl")))
    lv = by_condition(rows(os.path.join(RESULTS, "lvbench_test_reader_results.jsonl")))
    return {"Video-MME": vm, "CG-Bench": cg, "LVBench": lv}


def main():
    data = load()
    fmt = "{:+.1f} [{:+.1f}, {:+.1f}]"
    for name, by in data.items():
        by = {c: v for c, v in by.items() if c in SWEEP + ["logdet", "tree_old_vo"]}
        print(f"\n== {name} ==")
        for c in ["uniform", "logdet", "tree_old_vo"] + SWEEP[:-1]:
            print(f"{c:14} {boot(by, lambda q: by[c][q]['correct'])[0]:.1f}")
        for a, b in [("tree_new_vo", "uniform"), ("tree_new_vo", "logdet"), ("tree_new_vo", "tree_old_vo"),
                     ("mix16_new_vo", "tree_new_vo"), ("mix24_new_vo", "logdet")]:
            print(f"{a} - {b}: " + fmt.format(*boot(by, lambda q: by[a][q]["correct"] - by[b][q]["correct"])))
        d = boot(by, lambda q: np.log(by["tree_new_vo"][q]["p_correct"]) - np.log(by["tree_old_vo"][q]["p_correct"]))
        print("log p(correct), new - old tree: {:+.3f} [{:+.3f}, {:+.3f}]".format(*(x / 100 for x in d)))

    vm = data["Video-MME"]
    for task in ["Temporal Reasoning", "Information Synopsis"]:
        qs = [q for q, r in vm["uniform"].items() if r["task"] == task]
        print(f"\nVideo-MME {task} ({len(qs)} q): " +
              ", ".join(f"{c} {100 * np.mean([vm[c][q]['correct'] for q in qs]):.1f}"
                        for c in ["uniform", "logdet"] + SWEEP[:-1]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [0, 8, 16, 24, 32]
    plt.rcParams.update({"font.size": 9})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for i, (name, by) in enumerate(data.items()):
        by = {c: by[c] for c in SWEEP + ["logdet"]}
        r = np.array([boot(by, lambda q, c=c: by[c][q]["correct"] - by["logdet"][q]["correct"]) for c in SWEEP])
        ax.errorbar(np.array(xs) + (i - 1) * 0.6, r[:, 0], yerr=[r[:, 0] - r[:, 1], r[:, 2] - r[:, 0]],
                    fmt=["o-", "s-", "^-"][i], ms=4, capsize=2, lw=1.2, label=name)
    ax.axhline(0, ls="--", c="gray", lw=0.8)
    ax.text(9, 0.6, "CLIP log-det", color="gray", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(["0\n(tree only)", "8", "16", "24", "32\n(uniform)"])
    ax.set_xlabel("Uniform frames $B_u$ of $B=32$")
    ax.set_ylabel("Accuracy $-$ log-det (pts)")
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "idea3_allocation.pdf"))
    print("\nwrote analysis/idea3_allocation.pdf")


if __name__ == "__main__":
    main()
