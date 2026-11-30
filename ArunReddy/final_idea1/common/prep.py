"""Download one Video-MME zip chunk, decode its long/medium videos, and pack their frames.

Per video we keep (a) one frame per second (keys g<s>), the candidate pool every selector picks from,
and (b) lmms-eval's native uniform frames for 32/64/128 frames (keys n<idx>). All frames are resized
exactly as qwen-vl-utils would (team protocol) and stored as JPEG q95.
"""
import io
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from .framestore import is_packed, write_pack
from .paths import VIDEOMME
from .team_protocol import lmms_uniform_indices, qwen_max_pixels, resize_like_qwen


def process_video(vid, mp4):
    import torch
    from decord import VideoReader, cpu
    from PIL import Image

    torch.set_num_threads(2)
    t0 = time.time()
    vr = VideoReader(mp4, ctx=cpu(0), num_threads=2)
    n, fps = len(vr), float(vr.get_avg_fps())
    max_px = qwen_max_pixels(n, fps)
    n_sec = int((n - 1) / fps) + 1
    sec = [min(int(round(s * fps)), n - 1) for s in range(n_sec)]
    uniform = {str(k): [int(i) for i in lmms_uniform_indices(n, fps, k)] for k in (32, 64, 128)}
    wanted = sorted(set(sec) | {i for v in uniform.values() for i in v})

    jpegs, hw = {}, None
    for s in range(0, len(wanted), 16):
        idx = wanted[s:s + 16]
        frames = resize_like_qwen(vr.get_batch(idx).asnumpy(), max_px)
        hw = frames.shape[1:3]
        for i, fr in zip(idx, frames):
            buf = io.BytesIO()
            Image.fromarray(fr).save(buf, format="JPEG", quality=95)
            jpegs[i] = buf.getvalue()
    del vr
    write_pack(vid, jpegs, {"video": vid, "native_fps": fps, "n_native": n, "n_sec": n_sec, "max_pixels": max_px,
                            "height": int(hw[0]), "width": int(hw[1]), "sec": sec, "uniform": uniform})
    os.remove(mp4)
    return vid, f"{n_sec} s, {len(wanted)} frames {hw[1]}x{hw[0]}, {time.time() - t0:.0f}s"


def prep_chunk(chunk, videos, workers=8, commit=None, tmp="/tmp/vm"):
    """videos: the videoIDs of this chunk to process. commit(): called after each finished video."""
    from huggingface_hub import hf_hub_download

    from .data import zip_index

    idx = zip_index()
    todo = [v for v in videos if not is_packed(v)]
    if not todo:
        return []
    os.makedirs(tmp, exist_ok=True)
    t0 = time.time()
    zpath = hf_hub_download(VIDEOMME, f"videos_chunked_{chunk:02d}.zip", repo_type="dataset",
                            cache_dir=os.path.join(tmp, "hf"))
    print(f"chunk {chunk}: downloaded in {time.time() - t0:.0f}s; {len(todo)} videos to decode", flush=True)
    done = []
    with zipfile.ZipFile(zpath) as z, ProcessPoolExecutor(workers) as ex:
        futs = {}
        for v in todo:
            mp4 = os.path.join(tmp, f"{v}.mp4")
            with z.open(idx[v][0]) as src, open(mp4, "wb") as out:
                while True:
                    b = src.read(16 << 20)
                    if not b:
                        break
                    out.write(b)
            futs[ex.submit(process_video, v, mp4)] = v
        for i, f in enumerate(as_completed(futs)):
            v = futs[f]
            try:
                _, msg = f.result()
                done.append(v)
                print(f"chunk {chunk} [{i + 1}/{len(todo)}] {v}: {msg}", flush=True)
            except Exception as e:  # keep going; missing videos are reported by the caller
                print(f"chunk {chunk} [{i + 1}/{len(todo)}] {v}: FAILED {e!r}", flush=True)
            if commit:
                commit()
    os.remove(zpath)
    return done
