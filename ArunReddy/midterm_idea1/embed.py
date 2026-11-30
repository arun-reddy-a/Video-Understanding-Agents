"""Cache frame and text embeddings for the midterm subsets (jina-clip-v2 and SigLIP).

Frames: data/emb/<videoID>.npz with `siglip` (T, 1152),
float16 unit norm, plus `t` (seconds). JPEG decoding and resizing run on the GPU (nvJPEG), since
the 8 CPU cores are busy decoding videos. Preprocessing follows each model's processor config:
jina-clip-v2 resizes the shortest side to 512 (bicubic) and centre-crops; SigLIP resizes to 384x384.
Text: meta/text_emb.npz keyed "<enc>/<qid>/<field>" with fields q, opt_first (4, d; primary),
opt_tmpl (4, d; question first, may lose the option to truncation) and opt_only (4, d).
jina-clip-v2 (used in Assignment 2) is not used: at 512 px it embeds ~19 frames/s on the V100.
"""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as Fn
from torchvision.io import decode_jpeg, read_file

from prep import DATA, META, frame_dir, is_done

EMB = os.path.join(DATA, "emb")
TEMPLATE = "Question: {q} Answer: {o}"
# SigLIP reads only 64 text tokens, so the option goes first to survive truncation.
TEMPLATE_FIRST = "Answer: {o}. Question: {q}"
JINA = "jinaai/jina-clip-v2"
SIGLIP = "google/siglip-so400m-patch14-384"
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def gpu_frames(paths, bs=64):
    """Yield batches of uint8 CHW frames decoded on the GPU."""
    for s in range(0, len(paths), bs):
        data = [read_file(p) for p in paths[s:s + bs]]
        yield torch.stack(decode_jpeg(data, device="cuda"))


def prep(x, size, crop, mean, std):
    x = x.float() / 255.0
    if crop:  # shortest side -> size, then centre crop
        h, w = x.shape[-2:]
        sc = size / min(h, w)
        x = Fn.interpolate(x, size=(round(h * sc), round(w * sc)), mode="bicubic", align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        x = x[..., top:top + size, left:left + size]
    else:
        x = Fn.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return ((x.clamp(0, 1) - m) / s).half()


class Jina:
    def __init__(self):
        from transformers import AutoModel
        self.m = AutoModel.from_pretrained(JINA, trust_remote_code=True, torch_dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def images(self, frames):
        out = []
        for s in range(0, len(frames), 16):
            out.append(self.m.get_image_features(prep(frames[s:s + 16], 512, True, CLIP_MEAN, CLIP_STD)).float().cpu())
        return norm(torch.cat(out).numpy())

    @torch.no_grad()
    def text(self, texts):
        return norm(self.m.encode_text(list(texts), batch_size=64))


class Siglip:
    def __init__(self):
        from transformers import AutoProcessor, SiglipModel
        self.m = SiglipModel.from_pretrained(SIGLIP, torch_dtype=torch.float16,
                                             attn_implementation="sdpa").cuda().eval()
        self.p = AutoProcessor.from_pretrained(SIGLIP)

    @torch.no_grad()
    def images(self, frames):
        out = []
        for s in range(0, len(frames), 32):
            px = prep(frames[s:s + 32], 384, False, (0.5,) * 3, (0.5,) * 3)
            out.append(self.m.get_image_features(pixel_values=px).float().cpu())
        return norm(torch.cat(out).numpy())

    @torch.no_grad()
    def text(self, texts):
        # SigLIP was trained with 64-token max_length padding; longer text is truncated.
        out = []
        texts = list(texts)
        for s in range(0, len(texts), 64):
            tok = self.p(text=texts[s:s + 64], padding="max_length", truncation=True, max_length=64,
                         return_tensors="pt")
            out.append(self.m.get_text_features(input_ids=tok["input_ids"].cuda()).float().cpu().numpy())
        return norm(np.concatenate(out))


def embed_text(encs):
    out_path = os.path.join(META, "text_emb.npz")
    if os.path.exists(out_path):
        return
    qs = pd.read_csv(os.path.join(META, "questions.csv"))
    store = {}
    for name, enc in encs.items():
        opts = [json.loads(o) for o in qs.options]
        q_emb = enc.text(qs.question)
        tmpl = enc.text([TEMPLATE.format(q=q, o=o) for q, os_ in zip(qs.question, opts) for o in os_])
        first = enc.text([TEMPLATE_FIRST.format(q=q, o=o) for q, os_ in zip(qs.question, opts) for o in os_])
        only = enc.text([o for os_ in opts for o in os_])
        for i, qid in enumerate(qs.question_id):
            store[f"{name}/{qid}/q"] = q_emb[i]
            store[f"{name}/{qid}/opt_tmpl"] = tmpl[4 * i:4 * i + 4]
            store[f"{name}/{qid}/opt_first"] = first[4 * i:4 * i + 4]
            store[f"{name}/{qid}/opt_only"] = only[4 * i:4 * i + 4]
    np.savez(out_path, **store)
    print("text embeddings written", flush=True)


def main():
    os.makedirs(EMB, exist_ok=True)
    vids = json.load(open(os.path.join(META, "videos.json")))
    order = vids["dev"] + vids["test"]
    encs = {"siglip": Siglip()}
    embed_text(encs)
    remaining = list(order)
    while remaining:
        progressed = False
        for vid in list(remaining):
            out = os.path.join(EMB, f"{vid}.npz")
            if os.path.exists(out):
                remaining.remove(vid)
                continue
            if not is_done(vid):
                continue
            t0 = time.time()
            paths = sorted(glob.glob(os.path.join(frame_dir(vid), "*.jpg")))
            ts = json.load(open(os.path.join(frame_dir(vid), "meta.json")))["t"]
            use = list(encs)
            parts = {k: [] for k in use}
            for batch in gpu_frames(paths):
                for k in use:
                    parts[k].append(encs[k].images(batch))
            res = {k: np.concatenate(v).astype(np.float16) for k, v in parts.items()}
            np.savez(out + ".tmp.npz", t=np.array(ts), **res)
            os.rename(out + ".tmp.npz", out)
            remaining.remove(vid)
            progressed = True
            print(f"{vid}: {len(paths)} frames in {time.time() - t0:.0f}s ({len(remaining)} left)", flush=True)
        if not progressed:
            time.sleep(10)


if __name__ == "__main__":
    main()
