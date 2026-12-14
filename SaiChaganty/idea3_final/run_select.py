"""Write frame selections for every condition in conditions.json (no GPU, no reader).

Output: data/selections/<condition>.jsonl, one row per Video-MME long question:
  qid, video (YouTube id), video_id (601-900), task, condition, frames [{key, native_frame, second, source}],
  chapters, sections, section_spans, covered_seconds, top_chapter_score_gap
Usage: python run_select.py [--conditions a b ...] [--subtitle-sims data/subtitle_sims.json]
"""
import argparse, json, os, time
import numpy as np
import search

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="*")
    ap.add_argument("--subtitle-sims", default=None)
    args = ap.parse_args()
    cfg = json.load(open(os.path.join(HERE, "conditions.json")))
    conds = {**cfg["conditions"], **(cfg["pending_subtitle_scores"] if args.subtitle_sims else {})}
    if args.conditions:
        conds = {k: conds[k] for k in args.conditions}
    sub = json.load(open(args.subtitle_sims)) if args.subtitle_sims else {}
    index = json.load(open(os.path.join(HERE, "data", "index.json")))
    os.makedirs(os.path.join(HERE, "data", "selections"), exist_ok=True)
    outs = {c: open(os.path.join(HERE, "data", "selections", f"{c}.jsonl"), "w") for c in conds}
    trees_cache, t0 = {}, time.time()
    for n, (vid, v) in enumerate(sorted(index.items())):
        feats = np.load(os.path.join(ROOT, v["clip_features"]), allow_pickle=True)
        for qi, qid in enumerate(feats["q_id"]):
            sims = search.frame_relevance(feats["clip"], feats["q"][qi])
            for cname, c in conds.items():
                tree = None
                if c["tree"]:
                    key = (vid, c["tree"])
                    if key not in trees_cache:
                        trees_cache[key] = json.load(open(os.path.join(ROOT, v["trees"][c["tree"]])))
                    tree = trees_cache[key]
                else:
                    tree = {"nodes": [{"id": "n0", "level": 0, "start": 0.0, "end": v["duration"], "children": []}]}
                sub_sims = sub.get(c["tree"], {}).get(str(qid), {}) if c["subtitle_search"] else None
                out = search.select(tree, sims, v["native_fps"], v["num_frames"], budget=cfg["budget"],
                                    n_uniform=c["n_uniform"], subtitle_sims=sub_sims,
                                    use_subtitles=c["subtitle_search"])
                row = {"qid": str(qid), "video": v["youtube_id"], "video_id": vid, "task": str(feats["q_task"][qi]),
                       "condition": cname, **out}
                outs[cname].write(json.dumps(row) + "\n")
        trees_cache = {k: t for k, t in trees_cache.items() if k[0] == vid}
        if n % 50 == 0:
            print(f"{n}/300 videos, {time.time() - t0:.0f}s", flush=True)
    for f in outs.values():
        f.close()
    print("done", list(conds), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
