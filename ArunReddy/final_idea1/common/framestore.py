"""Packed per-video frame store: <vid>.pack holds JPEG bytes back to back, <vid>.json the index.

Index layout:
  native_fps, n_native, n_sec, max_pixels, height, width
  entries: {native_idx: [offset, length]}
  sec:     native index of the frame for each second s (keys g<s>)
  uniform: {"32": [...], "64": [...], "128": [...]} lmms-eval native indices (keys n<idx>)
One file pair per video keeps the Volume at ~1,200 files instead of ~1M.
"""
import io
import json
import os
import threading

import numpy as np
from PIL import Image

from .paths import FRAMES


def pack_paths(vid):
    return os.path.join(FRAMES, f"{vid}.pack"), os.path.join(FRAMES, f"{vid}.json")


def is_packed(vid):
    return os.path.exists(pack_paths(vid)[1])


def write_pack(vid, jpegs, index):
    """jpegs: {native_idx: bytes}. Writes the pack first and the index last (the index marks done)."""
    os.makedirs(FRAMES, exist_ok=True)
    pack, idx_path = pack_paths(vid)
    entries, off = {}, 0
    with open(pack + ".part", "wb") as f:
        for i in sorted(jpegs):
            b = jpegs[i]
            f.write(b)
            entries[str(int(i))] = [off, len(b)]
            off += len(b)
    os.replace(pack + ".part", pack)
    index = dict(index, entries=entries)
    with open(idx_path + ".part", "w") as f:
        json.dump(index, f)
    os.replace(idx_path + ".part", idx_path)


class Video:
    """Read access to one packed video. Keys: g<s> (1 fps grid) or n<native idx>."""

    def __init__(self, vid):
        self.vid = vid
        pack, idx_path = pack_paths(vid)
        self.index = json.load(open(idx_path))
        self.entries = self.index["entries"]
        self.sec = self.index["sec"]
        self.n_sec = len(self.sec)
        self._fd = os.open(pack, os.O_RDONLY)   # os.pread is thread-safe (prefetch threads share it)
        self._cache = {}

    def native(self, key):
        return int(key[1:]) if key[0] == "n" else int(self.sec[int(key[1:])])

    def uniform_keys(self, n=32):
        return [f"n{i}" for i in self.index["uniform"][str(n)]]

    def jpeg(self, key):
        off, ln = self.entries[str(self.native(key))]
        return os.pread(self._fd, ln, off)

    def array(self, key):
        """uint8 HWC. Small LRU so the frames shared across probes are decoded once."""
        if key not in self._cache:
            if len(self._cache) > 512:
                self._cache.pop(next(iter(self._cache)))
            self._cache[key] = np.asarray(Image.open(io.BytesIO(self.jpeg(key))).convert("RGB"))
        return self._cache[key]

    def stack(self, keys):
        """uint8 (n, 3, H, W) torch tensor in the given order, as qwen-vl-utils hands the processor."""
        import torch
        return torch.from_numpy(np.stack([self.array(k) for k in keys])).permute(0, 3, 1, 2)

    def time_of(self, key):
        return self.native(key) / self.index["native_fps"]


_OPEN = {}
_LOCK = threading.Lock()


def open_video(vid, keep=12):
    """Shared Video handles (thread-safe); the oldest are closed so file descriptors don't leak."""
    with _LOCK:
        if vid not in _OPEN:
            while len(_OPEN) >= keep:
                old = _OPEN.pop(next(iter(_OPEN)))
                os.close(old._fd)
            _OPEN[vid] = Video(vid)
        return _OPEN[vid]


def close_all():
    """Close every shared handle (Modal's Volume.reload refuses while files are open)."""
    with _LOCK:
        while _OPEN:
            os.close(_OPEN.pop(next(iter(_OPEN)))._fd)


def key_time(key, native_fps):
    """Seconds for a key without opening the video (g<s> -> s; n<idx> -> idx / fps)."""
    return float(key[1:]) if key[0] == "g" else int(key[1:]) / native_fps
