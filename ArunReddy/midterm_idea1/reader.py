"""Frozen Qwen2.5-VL reader scored by its next-token logits over the option letters.

One forward pass per (frames, question) gives p(o | S, q) over A-D. Frames are passed as
images in chronological order, each preceded by its timestamp, under one fixed prompt.
"""
import os

import numpy as np
import torch
from PIL import Image

MODEL = os.environ.get("READER", "Qwen/Qwen2.5-VL-3B-Instruct")
LETTERS = "ABCD"
MAX_PIXELS = 448 * 252
MIN_PIXELS = 28 * 28 * 4


class _LastToken(torch.nn.Module):
    """lm_head on the final position only, so full-sequence vocab logits are never built."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, h):
        return self.head(h[:, -1:, :])


def _patch_vision_attention():
    """Qwen2.5-VL's vision SDPA builds a dense boolean block mask over all patches; on a V100 a masked
    SDPA call falls back to the slow math kernel. Attend within each cu_seqlens segment instead,
    batching equal-length segments, with no mask. Same result, much faster."""
    import torch.nn.functional as F
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as M

    def forward(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
        n = hidden_states.shape[0]
        q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        if position_embeddings is None:
            emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
            cos, sin = emb.cos(), emb.sin()
        else:
            cos, sin = position_embeddings
        q, k = M.apply_rotary_pos_emb_vision(q, k, cos, sin)
        bounds = cu_seqlens.tolist()
        out = torch.empty_like(q)
        groups = {}
        for s, e in zip(bounds[:-1], bounds[1:]):
            if e > s:
                groups.setdefault(e - s, []).append(s)
        for length, starts in groups.items():
            idx = torch.tensor(starts, device=q.device)[:, None] + torch.arange(length, device=q.device)
            qq, kk, vv = (x[idx].transpose(1, 2) for x in (q, k, v))  # (G, H, L, D)
            out[idx] = F.scaled_dot_product_attention(qq, kk, vv).transpose(1, 2)
        return self.proj(out.reshape(n, -1))

    M.Qwen2_5_VLVisionSdpaAttention.forward = forward


class _PerImageVisual(torch.nn.Module):
    """Run the vision tower one image at a time. The SDPA path otherwise builds a dense
    block mask over every patch in the batch (e.g. 9k x 9k per head for 16 frames).
    Attention never crosses images, so the output is unchanged."""

    def __init__(self, visual, cache_size=2500):
        super().__init__()
        self.v = visual
        # Each image is encoded on its own, so its features depend only on its pixels:
        # cache them (keyed by a pixel checksum), since frames recur across methods and probe reads.
        self.cache, self.cache_size, self.hits, self.misses = {}, cache_size, 0, 0

    def _encode(self, px, g):
        key = (tuple(g.tolist()), round(float(px[::7].float().sum()), 2), round(float(px[1::13].float().sum()), 2))
        out = self.cache.get(key)
        if out is None:
            self.misses += 1
            out = self.v(px, grid_thw=g[None])
            if len(self.cache) >= self.cache_size:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = out
        else:
            self.hits += 1
        return out

    @property
    def dtype(self):
        return self.v.dtype

    def get_dtype(self):
        return self.v.dtype

    def forward(self, pixel_values, grid_thw):
        sizes = grid_thw.prod(-1).tolist()
        return torch.cat([self._encode(px, g) for px, g in zip(pixel_values.split(sizes), grid_thw)])


def fmt_time(t):
    t = int(round(t))
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"


def build_messages(question, options, frames, times):
    content = []
    if frames:
        content.append({"type": "text", "text": "Frames sampled from a video, in chronological order, with timestamps."})
        for im, t in zip(frames, times):
            content.append({"type": "text", "text": f"\n[{fmt_time(t)}]"})
            content.append({"type": "image", "image": im})
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    content.append({"type": "text", "text": f"\nQuestion: {question}\nOptions:\n{opts}\n"
                                            "Answer with the option's letter from the given choices directly."})
    return [{"role": "user", "content": content}]


class Reader:
    def __init__(self, model=MODEL, vision_fp32=False):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        _patch_vision_attention()
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model, torch_dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        if vision_fp32:
            self.model.visual.float()
        self.model.lm_head = _LastToken(self.model.lm_head)
        self.model.visual = _PerImageVisual(self.model.visual)
        self.proc = AutoProcessor.from_pretrained(model, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
        self.proc.tokenizer.padding_side = "left"
        tok = self.proc.tokenizer
        self.letter_ids = [tok.convert_tokens_to_ids(c) for c in LETTERS]
        self.vision_fp32 = vision_fp32

    @torch.no_grad()
    def score(self, items):
        """items: list of (question, options, frames[PIL], times). Returns (probs (B,4), n_tokens (B,))."""
        texts, images = [], []
        for q, opts, frames, times in items:
            msgs = build_messages(q, opts, frames, times)
            texts.append(self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            images += list(frames)
        inputs = self.proc(text=texts, images=images or None, padding=True, return_tensors="pt").to("cuda")
        if "pixel_values" in inputs:
            inputs["pixel_values"] = inputs["pixel_values"].to(torch.float32 if self.vision_fp32 else torch.float16)
        logits = self.model(**inputs).logits[:, -1, :].float()
        lp = torch.log_softmax(logits[:, self.letter_ids], dim=-1)
        n_tok = inputs["attention_mask"].sum(1).cpu().numpy()
        return lp.exp().cpu().numpy(), n_tok


def load_images(paths):
    return [Image.open(p).convert("RGB") for p in paths]


def margin(probs, ans):
    """log p(o*) - max_{o != o*} log p(o), per row."""
    lp = np.log(np.clip(probs, 1e-12, 1))
    other = np.delete(lp, ans, axis=-1) if lp.ndim == 1 else np.stack(
        [np.delete(row, a) for row, a in zip(lp, np.atleast_1d(ans))])
    return (lp[ans] if lp.ndim == 1 else lp[np.arange(len(lp)), ans]) - other.max(-1)
