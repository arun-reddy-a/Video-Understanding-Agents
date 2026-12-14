"""Turn Idea 3 frame selections into the bundle Karan's reader expects, and check the result.

Bundle layout (reader_karan/README.md):
  <bundle>/manifest.jsonl                  one line per question: qid, video, task, question, options,
                                           answer, conditions {name: [frame keys in time order]}
  <bundle>/frames/<youtube_id>/<key>.jpg   frames resized the way qwen-vl-utils does, JPEG quality 95
Our `uniform` selection is renamed `uniform_check` in the manifest so it does not collide with Karan's
saved `uniform` rows, which it must reproduce.
"""
import io, json, os, tarfile
import numpy as np

RENAME = {"uniform": "uniform_check"}


def load_selections(selection_dir, conditions):
    """{qid: {"video", "video_id", "task", "conditions": {name: [frame dicts]}}}"""
    by_q = {}
    for cond in conditions:
        for line in open(os.path.join(selection_dir, f"{cond}.jsonl")):
            row = json.loads(line)
            q = by_q.setdefault(row["qid"], {"video": row["video"], "video_id": row["video_id"],
                                             "task": row["task"], "conditions": {}})
            q["conditions"][RENAME.get(cond, cond)] = row["frames"]
    return by_q


def build_manifest(selections, questions):
    """questions: {qid: {"question", "options", "answer"}} from Video-MME's parquet."""
    rows = []
    def order(q):
        parts = q.replace(":", "-").rsplit("-", 1)
        return (parts[0], int(parts[1]) if parts[-1].isdigit() else parts[-1])
    for qid in sorted(selections, key=order):
        s, q = selections[qid], questions[qid]
        rows.append({"qid": qid, "video": s["video"], "video_id": s["video_id"], "task": s["task"],
                     "question": q["question"], "options": list(q["options"]), "answer": q["answer"],
                     "conditions": {c: [f["key"] for f in fr] for c, fr in s["conditions"].items()}})
    return rows


def frames_per_video(selections):
    """{youtube_id: {key: native_frame}} - every frame any condition needs, decoded once."""
    out = {}
    for s in selections.values():
        d = out.setdefault(s["video"], {})
        for frames in s["conditions"].values():
            for f in frames:
                assert d.setdefault(f["key"], f["native_frame"]) == f["native_frame"], f
    return out


def check_uniform_against_lmms(selections, index, lmms_uniform_indices):
    """Our uniform keys must equal Karan's torch lmms_uniform_indices for every video."""
    bad = []
    for s in selections.values():
        if "uniform_check" not in s["conditions"]:
            continue
        v = index[s["video_id"]]
        ours = [f["native_frame"] for f in s["conditions"]["uniform_check"]]
        theirs = [int(x) for x in lmms_uniform_indices(v["num_frames"], v["native_fps"])]
        if ours != theirs:
            bad.append(s["video_id"])
    return sorted(set(bad))


def export_video(mp4_path, keys, num_frames, native_fps, qwen_max_pixels, resize_like_qwen, chunk=16):
    """Decode the needed native frames of one video, resize like qwen-vl-utils, return {key: jpeg bytes}."""
    from decord import VideoReader, cpu
    from PIL import Image
    vr = VideoReader(mp4_path, ctx=cpu(0), num_threads=2)
    if len(vr) != num_frames:
        print(f"warning: decord sees {len(vr)} frames, ffprobe {num_frames}: {mp4_path}")
    max_pixels = qwen_max_pixels(len(vr), native_fps)
    items = sorted(keys.items(), key=lambda kv: kv[1])
    out = {}
    for i in range(0, len(items), chunk):
        part = items[i:i + chunk]
        idx = [min(n, len(vr) - 1) for _, n in part]
        frames = vr.get_batch(idx).asnumpy()
        resized = resize_like_qwen(frames, max_pixels)
        for (key, _), img in zip(part, resized):
            buf = io.BytesIO()
            Image.fromarray(img).save(buf, format="JPEG", quality=95)
            out[key] = buf.getvalue()
    return out


def write_shard(jpegs, youtube_id, shard_path):
    """One tar per video on Drive, so an export can resume after a disconnect."""
    tmp = shard_path + ".part"
    with tarfile.open(tmp, "w") as tar:
        for key, data in jpegs.items():
            info = tarfile.TarInfo(f"{youtube_id}/{key}.jpg")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    os.replace(tmp, shard_path)


def missing_frames(need, frames_dir):
    """{youtube_id: {key: native_frame}} for every needed frame that is not on local disk yet."""
    out = {}
    for yt, keys in need.items():
        have = set(os.listdir(os.path.join(frames_dir, yt))) if os.path.isdir(os.path.join(frames_dir, yt)) else set()
        miss = {k: n for k, n in keys.items() if f"{k}.jpg" not in have}
        if miss:
            out[yt] = miss
    return out


def next_shard_path(shard_dir, youtube_id):
    """<id>.tar for the first export of a video, then <id>.2.tar, <id>.3.tar for frames added later."""
    first = os.path.join(shard_dir, f"{youtube_id}.tar")
    if not os.path.exists(first):
        return first
    k = 2
    while os.path.exists(os.path.join(shard_dir, f"{youtube_id}.{k}.tar")):
        k += 1
    return os.path.join(shard_dir, f"{youtube_id}.{k}.tar")


def unpack_shards(shard_dir, frames_dir):
    os.makedirs(frames_dir, exist_ok=True)
    n = 0
    for name in sorted(os.listdir(shard_dir)):
        if name.endswith(".tar"):
            with tarfile.open(os.path.join(shard_dir, name)) as tar:
                tar.extractall(frames_dir)
            n += 1
    return n


def compare_reproduction(results_path, saved_path, ours="uniform_check", theirs="uniform"):
    """Per-question agreement between our uniform run and Karan's saved uniform rows."""
    mine = {r["qid"]: r for r in map(json.loads, open(results_path)) if r["condition"] == ours}
    saved = {r["qid"]: r for r in map(json.loads, open(saved_path)) if r["condition"] == theirs}
    shared = sorted(set(mine) & set(saved))
    same = sum(mine[q]["pred"] == saved[q]["pred"] for q in shared)
    dp = np.array([abs(mine[q]["p_correct"] - saved[q]["p_correct"]) for q in shared])
    return {"questions": len(shared), "same_answer": same,
            "accuracy_ours": 100 * np.mean([mine[q]["correct"] for q in shared]) if shared else None,
            "accuracy_saved": 100 * np.mean([saved[q]["correct"] for q in shared]) if shared else None,
            "median_abs_diff_p_correct": float(np.median(dp)) if shared else None}
