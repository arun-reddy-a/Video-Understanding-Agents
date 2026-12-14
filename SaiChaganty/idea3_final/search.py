"""Idea 3 final search: a fixed frame budget split between uniform overview frames and tree-selected frames.

For one question:
  1. Uniform part (B_uniform frames): evenly spaced picks from lmms-eval's own 32 uniform frames for the
     video, so B_uniform = 32 reproduces the team's `uniform` baseline frame for frame.
  2. Tree part (B_tree = B - B_uniform frames): the midterm coarse-to-fine search over a temporal tree
     (score chapters, keep K_CHAPTERS; score their sections, keep K_SECTIONS; take the best frames in
     each kept section), with the per-section quota derived from B_tree instead of fixed at 8.
     Tree frames skip any second within MIN_GAP_S of a frame already chosen (uniform or tree).
  3. If the kept sections cannot fill B_tree, the next-best sections fill the rest (deterministic).
  4. All frames are returned in chronological order; the reader sees no timestamps.

Scores (unchanged from the midterm except the frame encoder):
  frame relevance  = cosine(CLIP-L/14 question text, CLIP-L/14 frame), Karan's 1 fps features, L2-normalised
  node visual      = mean of the node's TOP_FRAMES highest frame relevances
  node subtitle    = MiniLM cosine(question + options, node subtitle summary)  [multimodal search only]
  node score       = z(visual) [+ z(subtitle)], z-scored across the nodes being compared
The midterm used SigLIP for frame relevance; the final uses the same CLIP features as the CLIP log-det
baseline so the comparison isolates selection, not the encoder.

Settings are fixed before any reader result (see PREREGISTRATION.md) and are not tuned on Video-MME.
"""
from __future__ import annotations

import math
import numpy as np

K_CHAPTERS = 3
K_SECTIONS = 4
MIN_GAP_S = 2
TOP_FRAMES = 8
LMMS_NUM_FRAMES = 32


# ---------------------------------------------------------------- lmms-eval uniform frames
def qwen_decode_count(total_frames, native_fps):
    """qwen-vl-utils smart_nframes with no fps/nframes given: 2 fps, capped at 768, even."""
    n = total_frames / native_fps * 2.0
    n = min(max(n, 4), 768, total_frames)
    return int(n // 2 * 2)


def _torch_linspace_round(start, end, steps):
    """numpy copy of torch.linspace(start, end, steps).round() in float32 (torch's CPU kernel fills the
    first half forward from start and the second half backward from end). Checked identical to torch
    on all 300 Video-MME long videos; the Colab reader step re-derives the frames with Karan's torch
    function and asserts they match."""
    start, end = np.float32(start), np.float32(end)
    step = np.float32((end - start) / np.float32(steps - 1))
    i = np.arange(steps)
    half = steps // 2
    out = np.where(i < half, start + step * i.astype(np.float32),
                   end - step * (steps - i - 1).astype(np.float32)).astype(np.float32)
    return np.round(out).astype(np.int64)  # round half to even, like torch.round


def lmms_uniform_indices(total_frames, native_fps):
    """Native frame numbers of lmms-eval's 32 uniform frames (Karan's lmms_protocol, without torch)."""
    num_decoded = qwen_decode_count(total_frames, native_fps)
    decoded = _torch_linspace_round(0, total_frames - 1, num_decoded)
    kept = np.unique(np.linspace(0, num_decoded - 1, LMMS_NUM_FRAMES, dtype=int))
    if num_decoded - 1 not in kept:
        kept = np.unique(np.append(kept, num_decoded - 1))
    return decoded[kept]


def uniform_slots(n_uniform, n_available=LMMS_NUM_FRAMES):
    """Which of lmms-eval's uniform frames to keep when only n_uniform are allowed: evenly spaced,
    always including the first and last."""
    if n_uniform <= 0:
        return np.array([], dtype=int)
    if n_uniform >= n_available:
        return np.arange(n_available)
    return np.unique(np.round(np.linspace(0, n_available - 1, n_uniform)).astype(int))


# ---------------------------------------------------------------- tree search
def zscore(values):
    values = np.asarray(values, dtype=float)
    spread = values.std()
    if len(values) < 2 or spread < 1e-8:
        return np.zeros_like(values)
    return (values - values.mean()) / spread


def node_seconds(node, num_seconds):
    """1 fps grid seconds inside a node's [start, end) span."""
    start = max(0, int(math.floor(node["start"])))
    end = min(num_seconds, int(math.ceil(node["end"])))
    if start >= num_seconds:
        return np.array([], dtype=int)
    return np.arange(start, max(start + 1, end))


def visual_score(node, frame_sims):
    seconds = node_seconds(node, len(frame_sims))
    if len(seconds) == 0:
        return -1.0
    return float(np.sort(frame_sims[seconds])[::-1][:TOP_FRAMES].mean())


def rank_nodes(nodes, frame_sims, subtitle_sims, use_subtitles):
    """(nodes best-first, combined scores in the same order); stable, so ties keep tree order."""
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


def far_enough(second, taken):
    return all(abs(second - t) >= MIN_GAP_S for t in taken)


def pick_in_section(section, frame_sims, k, taken):
    """Greedy best-relevance seconds in a section, skipping any within MIN_GAP_S of a taken second."""
    seconds = node_seconds(section, len(frame_sims))
    chosen = []
    for s in seconds[np.argsort(-frame_sims[seconds], kind="stable")]:
        if len(chosen) == k:
            break
        if far_enough(float(s), taken + chosen):
            chosen.append(float(s))
    return chosen


def section_quotas(n_tree, n_sections=K_SECTIONS):
    """Split the tree budget across the kept sections; the higher-ranked sections get any remainder."""
    base, extra = divmod(n_tree, n_sections)
    return [base + (1 if i < extra else 0) for i in range(n_sections)]


def tree_search(tree, frame_sims, n_tree, taken, subtitle_sims=None, use_subtitles=False):
    """Pick n_tree seconds from the tree, avoiding `taken`; returns (seconds, trace)."""
    subtitle_sims = subtitle_sims or {}
    if n_tree <= 0:
        return [], {"chapters": [], "sections": [], "section_spans": [], "top_chapter_score_gap": 0.0}
    by_id = {n["id"]: n for n in tree["nodes"]}
    chapters = [n for n in tree["nodes"] if n["level"] == 1]
    ranked_ch, ch_scores = rank_nodes(chapters, frame_sims, subtitle_sims, use_subtitles)
    kept_ch = ranked_ch[:K_CHAPTERS]
    candidates = [by_id[c] for ch in kept_ch for c in ch["children"]]
    ranked_sec, _ = rank_nodes(candidates, frame_sims, subtitle_sims, use_subtitles)
    cand_ids = {s["id"] for s in candidates}
    others = [n for n in tree["nodes"] if n["level"] == 2 and n["id"] not in cand_ids]
    ranked_other = rank_nodes(others, frame_sims, subtitle_sims, use_subtitles)[0] if others else []

    picked, used = [], []
    if n_tree > 0:
        for section, quota in zip(ranked_sec[:K_SECTIONS], section_quotas(n_tree)):
            got = pick_in_section(section, frame_sims, quota, taken + picked)
            picked += got
            used.append(section["id"])
        for section in ranked_sec[K_SECTIONS:] + ranked_other:
            if len(picked) >= n_tree:
                break
            got = pick_in_section(section, frame_sims, n_tree - len(picked), taken + picked)
            if got:
                picked += got
                used.append(section["id"])
    trace = {
        "chapters": [c["id"] for c in kept_ch] if n_tree > 0 else [],
        "sections": used,
        "section_spans": [(by_id[s]["start"], by_id[s]["end"]) for s in used],
        "top_chapter_score_gap": float(ch_scores[0] - ch_scores[1]) if len(ch_scores) > 1 else 0.0,
    }
    return picked[:n_tree], trace


# ---------------------------------------------------------------- full selection
def select(tree, frame_sims, native_fps, num_frames, budget=32, n_uniform=0,
           subtitle_sims=None, use_subtitles=False):
    """Frames for one question. Returns a dict with chronological `frames`, each
    {key, native_frame, second, source}, plus the tree trace.

    Uniform frames keep lmms-eval's native frame numbers (key n<frame>); tree frames sit on the 1 fps
    grid (key g<second>, native frame round(second * fps))."""
    frame_sims = np.asarray(frame_sims, dtype=float)
    n_uniform = min(n_uniform, budget)
    lmms = lmms_uniform_indices(num_frames, native_fps)
    uni_native = [int(lmms[i]) for i in uniform_slots(n_uniform, len(lmms))]
    frames = [{"key": f"n{f}", "native_frame": f, "second": f / native_fps, "source": "uniform"}
              for f in uni_native]
    taken = [fr["second"] for fr in frames]
    tree_secs, trace = tree_search(tree, frame_sims, budget - len(frames), taken,
                                   subtitle_sims, use_subtitles)
    for s in tree_secs:
        nf = min(int(round(s * native_fps)), num_frames - 1)
        frames.append({"key": f"g{int(s)}", "native_frame": nf, "second": float(s), "source": "tree"})
    frames.sort(key=lambda fr: (fr["native_frame"], fr["source"]))
    covered = sum(e - s for s, e in trace["section_spans"])
    return {"frames": frames, "covered_seconds": float(covered), **trace}


def frame_relevance(clip_frames, clip_question):
    """Cosine between one CLIP question vector and every 1 fps CLIP frame vector."""
    f = clip_frames.astype(np.float32)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-8
    q = clip_question.astype(np.float32)
    q /= np.linalg.norm(q) + 1e-8
    return f @ q
