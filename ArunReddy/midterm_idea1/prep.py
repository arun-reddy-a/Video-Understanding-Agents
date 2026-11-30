"""Select the midterm video subsets, download them, and cache 1 fps frames.

Test: 60 long-split test videos (180 questions), round-robin over domains.
Dev: the 20 long-split dev videos from Assignment 2 (60 questions), used only to tune alpha.

Each video is pulled out of the remote HF zip chunks, decoded at 1 fps, resized so the
long side is FRAME_W, written as JPEGs to data/frames/<videoID>/<t>.jpg, then deleted.
A `done` marker makes every step resumable. Several videos are processed in parallel.
"""
import argparse
import json
import os
import shutil
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_assignment_2"))
from data import META_DIR as A2_META, REPO, load_annotations  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
FRAMES = os.path.join(DATA, "frames")
TMP = os.path.join(DATA, "tmp")
META = os.path.join(HERE, "meta")
FPS = 1.0
FRAME_W = 448
SEED = 777


def select_test(df, n=60, max_mb=1500):
    index = json.load(open(os.path.join(A2_META, "zip_index.json")))
    sizes = {k.split("/")[-1].rsplit(".", 1)[0]: v[1] for k, v in index.items()}
    g = df[(df.duration == "long") & (df.split == "test")].drop_duplicates("videoID").copy()
    g["mb"] = g.videoID.map(sizes) / 1e6
    g = g[g.mb < max_mb]
    rng = np.random.default_rng(SEED)
    pools = {d: list(rng.permutation(sorted(x.videoID))) for d, x in g.groupby("domain")}
    chosen = []
    while len(chosen) < n and any(pools.values()):
        for d in sorted(pools):
            if pools[d] and len(chosen) < n:
                chosen.append(pools[d].pop(0))
    return chosen


def frame_dir(vid):
    return os.path.join(FRAMES, vid)


def is_done(vid):
    return os.path.exists(os.path.join(frame_dir(vid), "done"))


def process(vid, name, chunk):
    """Download one video, write 1 fps JPEG frames, delete the mp4."""
    if is_done(vid):
        return vid, "cached"
    from decord import VideoReader, cpu
    from huggingface_hub import HfFileSystem
    from PIL import Image

    os.makedirs(TMP, exist_ok=True)
    mp4 = os.path.join(TMP, f"{vid}.mp4")
    if not os.path.exists(mp4):
        fs = HfFileSystem()
        with fs.open(f"datasets/{REPO}/videos_chunked_{chunk:02d}.zip", "rb", block_size=8 << 20) as f:
            with zipfile.ZipFile(f).open(name) as src, open(mp4 + ".part", "wb") as out:
                shutil.copyfileobj(src, out, length=8 << 20)
        os.rename(mp4 + ".part", mp4)

    vr = VideoReader(mp4, ctx=cpu(0), num_threads=2)
    native = vr.get_avg_fps()
    idx = np.arange(0, len(vr), native / FPS).astype(int)
    out_dir = frame_dir(vid)
    os.makedirs(out_dir, exist_ok=True)
    ts = []
    for s in range(0, len(idx), 32):
        sel = idx[s:s + 32]
        for i, fr in zip(sel, vr.get_batch(sel).asnumpy()):
            im = Image.fromarray(fr)
            w, h = im.size
            scale = FRAME_W / max(w, h)
            im = im.resize((round(w * scale), round(h * scale)), Image.BILINEAR)
            t = float(i / native)
            im.save(os.path.join(out_dir, f"{len(ts):05d}.jpg"), quality=90)
            ts.append(t)
    json.dump({"t": ts, "native_fps": native, "n_native": len(vr)}, open(os.path.join(out_dir, "meta.json"), "w"))
    del vr
    os.remove(mp4)
    open(os.path.join(out_dir, "done"), "w").close()
    return vid, f"{len(ts)} frames"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_test", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(META, exist_ok=True)
    df = load_annotations()
    test = select_test(df, args.n_test)
    dev = json.load(open(os.path.join(A2_META, "subset_videos.json")))
    json.dump({"test": test, "dev": dev}, open(os.path.join(META, "videos.json"), "w"), indent=1)
    keep = df[df.videoID.isin(test + dev)]
    keep.drop(columns=["options"]).assign(options=keep.options.apply(json.dumps)).to_csv(
        os.path.join(META, "questions.csv"), index=False)
    print(f"test videos {len(test)}, dev videos {len(dev)}, questions {len(keep)}", flush=True)

    index = json.load(open(os.path.join(A2_META, "zip_index.json")))
    by_id = {k.split("/")[-1].rsplit(".", 1)[0]: (k, v[0]) for k, v in index.items()}
    # Dev first (alpha tuning needs it early), then test.
    order = dev + test
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(process, v, *by_id[v]) for v in order]
        for i, f in enumerate(as_completed(futs)):
            try:
                vid, msg = f.result()
                print(f"[{i + 1}/{len(order)}] {vid}: {msg}", flush=True)
            except Exception as e:  # keep going; failures are listed at the end
                print(f"[{i + 1}/{len(order)}] FAILED: {e!r}", flush=True)
    missing = [v for v in order if not is_done(v)]
    print("missing:", missing, flush=True)


if __name__ == "__main__":
    main()
