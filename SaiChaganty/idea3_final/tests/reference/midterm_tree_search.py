"""Midterm search (SaiChaganty/idea3_search_reader/tree_search.py, commit e1371be), kept verbatim in logic
as the reference that the final search's tree-only endpoint must reproduce."""
import numpy as np

K_CHAPTERS, K_SECTIONS, FRAMES_PER_SECTION, MIN_GAP_S, TOP_FRAMES = 3, 4, 8, 2, 8
BUDGET = K_SECTIONS * FRAMES_PER_SECTION


def zscore(values):
    values = np.asarray(values, dtype=float)
    spread = values.std()
    if len(values) < 2 or spread < 1e-8:
        return np.zeros_like(values)
    return (values - values.mean()) / spread


def node_seconds(node, num_seconds):
    start = max(0, int(np.floor(node["start"])))
    end = min(num_seconds, int(np.ceil(node["end"])))
    return np.arange(start, max(start + 1, end)) if start < num_seconds else np.array([], dtype=int)


def visual_score(node, frame_sims):
    seconds = node_seconds(node, len(frame_sims))
    if len(seconds) == 0:
        return -1.0
    return float(np.sort(frame_sims[seconds])[::-1][:TOP_FRAMES].mean())


def rank_nodes(nodes, frame_sims, subtitle_sims, use_subtitles):
    visual = zscore([visual_score(n, frame_sims) for n in nodes])
    combined = visual.copy()
    if use_subtitles:
        has_text = np.array([bool(n.get("subtitle_text", "").strip()) for n in nodes])
        raw = np.array([subtitle_sims.get(n["id"], 0.0) for n in nodes])
        text = np.zeros(len(nodes))
        if has_text.sum() >= 2:
            text[has_text] = zscore(raw[has_text])
        combined = visual + text
    order = np.argsort(-combined, kind="stable")
    return [nodes[i] for i in order], combined[order]


def pick_frames_in_section(section, frame_sims, k, taken):
    seconds = node_seconds(section, len(frame_sims))
    chosen = []
    for second in seconds[np.argsort(-frame_sims[seconds], kind="stable")]:
        if len(chosen) == k:
            break
        if all(abs(int(second) - other) >= MIN_GAP_S for other in taken + chosen):
            chosen.append(int(second))
    return chosen


def search(tree, frame_sims, subtitle_sims=None, use_subtitles=False, budget=BUDGET):
    frame_sims = np.asarray(frame_sims, dtype=float)
    subtitle_sims = subtitle_sims or {}
    by_id = {n["id"]: n for n in tree["nodes"]}
    chapters = [n for n in tree["nodes"] if n["level"] == 1]
    ranked_chapters, _ = rank_nodes(chapters, frame_sims, subtitle_sims, use_subtitles)
    kept = ranked_chapters[:K_CHAPTERS]
    cands = [by_id[c] for ch in kept for c in ch["children"]]
    ranked_sections, _ = rank_nodes(cands, frame_sims, subtitle_sims, use_subtitles)
    others = [n for n in tree["nodes"] if n["level"] == 2 and n["id"] not in {s["id"] for s in cands}]
    ranked_other = rank_nodes(others, frame_sims, subtitle_sims, use_subtitles)[0] if others else []
    taken, used = [], []
    for section in ranked_sections[:K_SECTIONS]:
        taken += pick_frames_in_section(section, frame_sims, FRAMES_PER_SECTION, taken)
        used.append(section["id"])
    for section in ranked_sections[K_SECTIONS:] + ranked_other:
        if len(taken) >= budget:
            break
        got = pick_frames_in_section(section, frame_sims, budget - len(taken), taken)
        if got:
            taken += got
            used.append(section["id"])
    return {"seconds": sorted(taken[:budget]), "sections": used}
