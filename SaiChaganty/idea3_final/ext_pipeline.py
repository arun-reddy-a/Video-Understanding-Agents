"""Idea 3 on CG-Bench test and LVBench test: CLIP features, frame selection, evidence hits, and summaries.

Uses Karan's frozen splits (cg_lvbench_extension/splits) and Sanay's trees and videos
(cg_lvbench_extension/trees, cg_lvbench_extension/assets). Frames-only, budget 32, same search as Video-MME.

Baselines are re-run on our own video copies so every comparison is paired on identical inputs:
  uniform      lmms-eval's 32 uniform frames
  logdet       CLIP log-det (greedy DPP MAP), relevance exp(0.25 * z(question-frame cosine)),
               re-implemented from the team protocol (features centred and L2-normalised per video)
Karan's published numbers on the same questions are a sanity check, not the paired baseline.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess

import numpy as np

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
LOGDET_BETA = 0.25
MOMENT_TOL_S = 5.0

DATASETS = {
    # split file, asset folder name, tree folder name
    "lvbench_test": {"split": "lvbench_test.jsonl", "assets": "lvbench", "trees": "lvbench_test"},
    "cgbench_test": {"split": "cgbench_test.jsonl", "assets": "cgbench", "trees": "cgbench_test"},
}

TREE_CONDITIONS = {"old": "adjacent_h0_video_only_r0", "new": "windowed_h0_video_only_r2"}

# name: (tree, n_uniform); None tree = a baseline
CONDITIONS = {
    "uniform": (None, 32),
    "logdet": (None, None),
    "tree_old_vo": ("old", 0),
    "tree_new_vo": ("new", 0),
    "mix8_new_vo": ("new", 8),
    "mix16_new_vo": ("new", 16),
    "mix24_new_vo": ("new", 24),
}


# ------------------------------------------------------------------ inputs
def load_split(ext_root, dataset):
    rows = [json.loads(l) for l in open(os.path.join(ext_root, "splits", DATASETS[dataset]["split"]))]
    for r in rows:
        r["qid"] = f"{r['video']}:{r['question_id']}"
    return rows


def find_videos(ext_root, dataset):
    """{video id: path} for the dataset's downloaded videos (any container)."""
    folder = os.path.join(ext_root, "assets", DATASETS[dataset]["assets"], "videos")
    out = {}
    for p in glob.glob(os.path.join(folder, "*")):
        name, ext = os.path.splitext(os.path.basename(p))
        if ext.lower() in (".mp4", ".mkv", ".webm", ".mov", ".avi"):
            out[name] = p
    return out


def find_trees(ext_root, dataset, condition):
    """{video id: tree json path} for one tree condition."""
    pattern = os.path.join(ext_root, "trees", DATASETS[dataset]["trees"], "conditions", condition,
                           "trees", "*", "*", "*.json")
    return {os.path.basename(p)[:-5]: p for p in glob.glob(pattern)}


def video_meta(path):
    """Native frame count and fps exactly as decord (and so qwen-vl-utils / lmms-eval) sees them."""
    from decord import VideoReader, cpu
    vr = VideoReader(path, ctx=cpu(0), num_threads=1)
    return len(vr), float(vr.get_avg_fps())


# ------------------------------------------------------------------ CLIP features
def decode_1fps_224(path, threads=2):
    """(T, 224, 224, 3) uint8: one frame per second (ffmpeg fps=1, nearest), shortest side resized to
    224 (bicubic) and centre-cropped, i.e. CLIP's own preprocessing before normalisation."""
    cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), "-i", path, "-an", "-sn",
           "-vf", "fps=1,scale=224:224:force_original_aspect_ratio=increase:flags=bicubic,crop=224:224",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, 224, 224, 3)


def clip_image_features(frames, model, device, batch=256):
    import torch
    out = []
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    with torch.no_grad():
        for i in range(0, len(frames), batch):
            x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            x = ((x - mean) / std).half()
            out.append(model.get_image_features(pixel_values=x).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def clip_text_features(texts, model, tokenizer, device, batch=128):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            tok = tokenizer(texts[i:i + batch], padding=True, truncation=True, max_length=77,
                            return_tensors="pt").to(device)
            out.append(model.get_text_features(**tok).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


# ------------------------------------------------------------------ CLIP log-det baseline
def logdet_select(clip_frames, clip_question, k=32, beta=LOGDET_BETA):
    """Greedy MAP of det(L_S), L = X X^T, x_i = exp(beta * z_i) * phi_i.
    phi_i: frame feature centred over the video then L2-normalised; z_i: z-scored cosine between the
    question and the (uncentred, normalised) frame. Returns chosen seconds in pick order."""
    f = clip_frames.astype(np.float64)
    fn = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)
    q = clip_question.astype(np.float64)
    q = q / (np.linalg.norm(q) + 1e-8)
    cos = fn @ q
    z = (cos - cos.mean()) / (cos.std() + 1e-8)
    phi = fn - fn.mean(axis=0, keepdims=True)
    phi /= np.linalg.norm(phi, axis=1, keepdims=True) + 1e-8
    x = np.exp(beta * z)[:, None] * phi
    n = len(x)
    k = min(k, n)
    d2 = (x * x).sum(axis=1)          # residual squared norms = marginal gains
    c = np.zeros((k, n))
    chosen = []
    for step in range(k):
        j = int(np.argmax(np.where(np.isin(np.arange(n), chosen), -np.inf, d2)))
        if d2[j] <= 1e-12:
            break
        chosen.append(j)
        e = (x @ x[j] - c[:step].T @ c[:step, j]) / np.sqrt(d2[j])
        c[step] = e
        d2 = d2 - e ** 2
    # pad (rare: fewer than k independent frames) with the most relevant unused frames
    if len(chosen) < k:
        for j in np.argsort(-cos, kind="stable"):
            if int(j) not in chosen:
                chosen.append(int(j))
            if len(chosen) == k:
                break
    return chosen


# ------------------------------------------------------------------ selection
def select_all(questions, features, metas, trees, conditions=CONDITIONS, budget=32):
    """features: {video: {"clip": (T,768), "q": {qid: (768,)}}}; metas: {video: (num_frames, fps)};
    trees: {"old"/"new": {video: tree dict}}. Returns {condition: [rows]}."""
    import search
    out = {c: [] for c in conditions}
    for qrow in questions:
        v, qid = qrow["video"], qrow["qid"]
        clip = features[v]["clip"]
        qvec = features[v]["q"][qid]
        sims = search.frame_relevance(clip, qvec)
        num_frames, fps = metas[v]
        for cname, (tree_key, n_uniform) in conditions.items():
            if cname == "logdet":
                secs = logdet_select(clip, qvec, k=budget)
                frames = [{"key": f"g{s}", "native_frame": min(int(round(s * fps)), num_frames - 1),
                           "second": float(s), "source": "logdet"} for s in secs]
                frames.sort(key=lambda fr: fr["native_frame"])
                res = {"frames": frames, "chapters": [], "sections": [], "section_spans": [],
                       "covered_seconds": 0.0, "top_chapter_score_gap": 0.0}
            else:
                tree = trees[tree_key][v] if tree_key else {"nodes": [
                    {"id": "n0", "level": 0, "start": 0.0, "end": len(clip), "children": []}]}
                res = search.select(tree, sims, fps, num_frames, budget=budget, n_uniform=n_uniform)
            out[cname].append({"qid": qid, "video": v, "video_id": v, "task": qrow["task_type"],
                               "condition": cname, **res})
    return out


def moment_hits(seconds, moments, tol=MOMENT_TOL_S):
    """(any moment hit, every moment hit) by at least one frame within tol seconds of the moment."""
    hit = [any(s - tol <= t <= e + tol for t in seconds) for s, e in moments]
    return (any(hit), all(hit)) if hit else (False, False)


# ------------------------------------------------------------------ statistics
def video_bootstrap(values_by_video, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    sums = np.array([v.sum() for v in values_by_video])
    counts = np.array([len(v) for v in values_by_video])
    picks = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    res = sums[picks].sum(1) / counts[picks].sum(1)
    return float(sums.sum() / counts.sum()), float(np.percentile(res, 2.5)), float(np.percentile(res, 97.5))


def summarize(results_rows, baseline="logdet", second="uniform", n_boot=1000, seed=0):
    """results_rows: reader rows (qid, video, condition, correct). Accuracy and paired differences,
    resampling whole videos. Only questions answered in every condition are used."""
    by = {}
    for r in results_rows:
        by.setdefault(r["condition"], {})[r["qid"]] = r
    shared = sorted(set.intersection(*(set(v) for v in by.values())))
    video_of = {q: next(iter(by.values()))[q]["video"] for q in shared}
    videos = sorted(set(video_of.values()))
    groups = {v: [q for q in shared if video_of[q] == v] for v in videos}

    def boot(f):
        return video_bootstrap([np.array([f(q) for q in groups[v]], dtype=float) for v in videos], n_boot, seed)

    table = []
    for c in sorted(by):
        acc = boot(lambda q: by[c][q]["correct"])
        row = {"condition": c, "n": len(shared), "acc": 100 * acc[0], "lo": 100 * acc[1], "hi": 100 * acc[2]}
        for base in (baseline, second):
            if base in by and c != base:
                d = boot(lambda q: by[c][q]["correct"] - by[base][q]["correct"])
                row[f"vs_{base}"] = 100 * d[0]
                row[f"vs_{base}_lo"] = 100 * d[1]
                row[f"vs_{base}_hi"] = 100 * d[2]
        table.append(row)
    return table
