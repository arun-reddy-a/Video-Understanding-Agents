"""Frozen CLIP-L/14 and SigLIP so400m features for every 1 fps frame and for the question texts.

/vol/features/<vid>.npz : clip (T, 768), siglip (T, 1152), float16, unit norm, row s = second s
/vol/features/text.npz  : "<enc>/<qid>/q" (d,), "<enc>/<qid>/opt_first" (4, d), "<enc>/<qid>/opt_only" (4, d)
JPEGs are decoded on the GPU. Preprocessing follows each model's processor config (CLIP: shortest
side 224 bicubic + centre crop; SigLIP: 384x384 bicubic).
"""
import os

import numpy as np
import torch
import torch.nn.functional as Fn

from .data import strip_option
from .paths import CLIP, FEATURES, SIGLIP

TEMPLATE_FIRST = "Answer: {o}. Question: {q}"   # SigLIP reads 64 tokens, so the option goes first
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def _prep(x, size, crop, mean, std):
    x = x.float() / 255.0
    if crop:
        h, w = x.shape[-2:]
        sc = size / min(h, w)
        x = Fn.interpolate(x, size=(max(size, round(h * sc)), max(size, round(w * sc))), mode="bicubic",
                           align_corners=False)
        h, w = x.shape[-2:]
        top, left = (h - size) // 2, (w - size) // 2
        x = x[..., top:top + size, left:left + size]
    else:
        x = Fn.interpolate(x, size=(size, size), mode="bicubic", align_corners=False)
    m = torch.tensor(mean, device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device).view(1, 3, 1, 1)
    return ((x.clamp(0, 1) - m) / s).half()


class Encoders:
    def __init__(self, device="cuda"):
        from transformers import AutoProcessor, CLIPModel, SiglipModel
        self.dev = device
        self.clip = CLIPModel.from_pretrained(CLIP, dtype=torch.float16).to(device).eval()
        self.clip_proc = AutoProcessor.from_pretrained(CLIP)
        self.sig = SiglipModel.from_pretrained(SIGLIP, dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
        self.sig_proc = AutoProcessor.from_pretrained(SIGLIP)

    @torch.no_grad()
    def images(self, frames_uint8):
        """frames: uint8 (n, 3, H, W) on GPU -> {'clip': (n,768), 'siglip': (n,1152)}"""
        c, s = [], []
        for i in range(0, len(frames_uint8), 64):
            b = frames_uint8[i:i + 64]
            c.append(self.clip.get_image_features(pixel_values=_prep(b, 224, True, CLIP_MEAN, CLIP_STD)).float().cpu())
            s.append(self.sig.get_image_features(pixel_values=_prep(b, 384, False, (0.5,) * 3, (0.5,) * 3)).float().cpu())
        return {"clip": norm(torch.cat(c).numpy()), "siglip": norm(torch.cat(s).numpy())}

    @torch.no_grad()
    def text(self, enc, texts):
        texts, out = list(texts), []
        for i in range(0, len(texts), 128):
            chunk = texts[i:i + 128]
            if enc == "clip":
                tok = self.clip_proc.tokenizer(chunk, padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
                out.append(self.clip.get_text_features(**tok).float().cpu().numpy())
            else:
                tok = self.sig_proc.tokenizer(chunk, padding="max_length", truncation=True, max_length=64, return_tensors="pt")
                out.append(self.sig.get_text_features(input_ids=tok["input_ids"].to(self.dev)).float().cpu().numpy())
        return norm(np.concatenate(out)) if out else np.zeros((0, 768 if enc == "clip" else 1152), np.float32)


def video_feature_path(vid):
    return os.path.join(FEATURES, f"{vid}.npz")


def embed_video(enc, vid):
    """Decode every 1 fps frame on the GPU and embed it."""
    from torchvision.io import decode_jpeg

    from .framestore import Video
    v = Video(vid)
    keys = [f"g{s}" for s in range(v.n_sec)]
    feats = {"clip": [], "siglip": []}
    for i in range(0, len(keys), 256):
        data = [torch.frombuffer(bytearray(v.jpeg(k)), dtype=torch.uint8) for k in keys[i:i + 256]]
        frames = torch.stack(decode_jpeg(data, device=enc.dev))
        f = enc.images(frames)
        feats["clip"].append(f["clip"])
        feats["siglip"].append(f["siglip"])
    os.close(v._fd)
    out = {k: np.concatenate(x).astype(np.float16) for k, x in feats.items()}
    os.makedirs(FEATURES, exist_ok=True)
    tmp = video_feature_path(vid) + ".part.npz"
    np.savez(tmp, **out)
    os.replace(tmp, video_feature_path(vid))
    return len(keys)


def embed_questions(enc, df):
    """Text features for every question in df (all splits at once)."""
    store = {}
    qs = list(df.question)
    opts = [[strip_option(o) for o in os_] for os_ in df.options]
    for name in ("clip", "siglip"):
        q_emb = enc.text(name, qs)
        first = enc.text(name, [TEMPLATE_FIRST.format(q=q, o=o) for q, os_ in zip(qs, opts) for o in os_])
        only = enc.text(name, [o for os_ in opts for o in os_])
        for i, qid in enumerate(df.qid):
            store[f"{name}/{qid}/q"] = q_emb[i]
            store[f"{name}/{qid}/opt_first"] = first[4 * i:4 * i + 4]
            store[f"{name}/{qid}/opt_only"] = only[4 * i:4 * i + 4]
    os.makedirs(FEATURES, exist_ok=True)
    np.savez(os.path.join(FEATURES, "text.npz"), **store)


class Features:
    """Read side: per-video frame features and per-question text features (float32)."""

    def __init__(self):
        self.text = dict(np.load(os.path.join(FEATURES, "text.npz")))
        self._v = {}

    def video(self, vid):
        if vid not in self._v:
            if len(self._v) > 8:
                self._v.pop(next(iter(self._v)))
            z = np.load(video_feature_path(vid))
            self._v[vid] = {k: z[k].astype(np.float32) for k in z.files}
        return self._v[vid]

    def q(self, enc, qid, field="q"):
        return self.text[f"{enc}/{qid}/{field}"].astype(np.float32)
