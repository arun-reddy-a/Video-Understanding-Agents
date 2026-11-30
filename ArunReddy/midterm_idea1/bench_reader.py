"""Check the patched vision attention: same output as the stock path, and its speed."""
import glob
import time

import torch

import reader as R

paths = sorted(glob.glob("data/frames/D0ZMmQjKn2Q/*.jpg"))[::150][:16]
ims = R.load_images(paths)
item = [("What happens in the video?", ["a", "b", "c", "d"], ims, list(range(0, 1600, 100)))]
r = R.Reader()
for _ in range(2):
    torch.cuda.synchronize(); t = time.time()
    p_new, _ = r.score(item)
    torch.cuda.synchronize(); print(f"patched: {time.time() - t:.2f}s", p_new.round(4), flush=True)
# Stock attention for comparison (one call).
from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as M  # noqa: E402
import importlib  # noqa: E402
stock = importlib.reload(M).Qwen2_5_VLVisionSdpaAttention.forward
for blk in r.model.visual.v.blocks:
    blk.attn.forward = stock.__get__(blk.attn)
torch.cuda.synchronize(); t = time.time()
p_old, _ = r.score(item)
torch.cuda.synchronize(); print(f"stock:   {time.time() - t:.2f}s", p_old.round(4), flush=True)
print("max |diff|", abs(p_new - p_old).max())
