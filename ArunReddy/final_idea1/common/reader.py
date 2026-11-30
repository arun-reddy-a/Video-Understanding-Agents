"""Frozen Qwen2.5-VL-7B reader under the team protocol (ArunReddy/eval_protocol.md).

Same model, processor limits, system prompt, prompt text, video input (one chronological video, 2 fps
temporal positions, no timestamps) as the team reader. The answer is the argmax over the letters'
first-token probabilities, which the protocol defines as the answer and which equals the first step
of the team reader's greedy decoding. Reads use batch size 1. Probes batch inputs of identical length
(same question, same frame count and size), so no padding is involved.
"""
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from .paths import QWEN
from .team_protocol import FPS, LETTERS, LMMS_MAX_PIXELS, LMMS_MIN_PIXELS, SYSTEM_PROMPT, build_prompt


def entropy(p):
    p = np.clip(np.asarray(p, float), 1e-12, 1)
    return float(-(p * np.log(p)).sum())


def margin(p, ans_idx):
    lp = np.log(np.clip(np.asarray(p, float), 1e-12, 1))
    return float(lp[ans_idx] - np.delete(lp, ans_idx).max())


class Reader:
    def __init__(self, model_id=QWEN, device="cuda"):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        self.device = device
        self.proc = AutoProcessor.from_pretrained(model_id, min_pixels=LMMS_MIN_PIXELS, max_pixels=LMMS_MAX_PIXELS)
        self.model = (Qwen2_5_VLForConditionalGeneration
                      .from_pretrained(model_id, dtype=torch.bfloat16, attn_implementation="sdpa")
                      .to(device).eval())
        tok = self.proc.tokenizer
        self.letter_ids = [tok.encode(c, add_special_tokens=False)[0] for c in LETTERS]
        self.lock = threading.Lock()
        self.n_calls = 0
        self.gpu_seconds = 0.0

    # ---------------------------------------------------------------- inputs (CPU; safe in threads)
    def chat(self, question, options, with_video):
        content = ([{"type": "video"}] if with_video else []) + [{"type": "text", "text": build_prompt(question, options)}]
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def inputs(self, item, videos):
        """videos: None (no frames) or a list of uint8 (n, 3, H, W) tensors that share shape."""
        if not videos:
            return self.proc(text=[self.chat(item["question"], item["options"], False)], return_tensors="pt")
        # The video processor runs on the GPU: bit-identical outputs to the CPU path (checked), and it avoids
        # copying ~1 GB of float32 pixels per probe batch from host memory.
        text = self.chat(item["question"], item["options"], True)
        return self.proc(text=[text] * len(videos), videos=list(videos), fps=FPS, do_sample_frames=False,
                         return_tensors="pt", device=self.device)

    # ---------------------------------------------------------------- forward (GPU)
    @torch.no_grad()
    def forward(self, inputs):
        """(B, 4) letter probabilities and the prompt length."""
        t = time.time()
        inputs = inputs.to(self.device)
        try:
            out = self.model(**inputs, use_cache=False, logits_to_keep=1)
        except TypeError:
            out = self.model(**inputs, use_cache=False)
        logits = out.logits[:, -1, self.letter_ids].float()
        p = torch.softmax(logits, dim=-1).cpu().numpy()
        torch.cuda.synchronize()
        self.n_calls += p.shape[0]
        self.gpu_seconds += time.time() - t
        return p, int(inputs["input_ids"].shape[1])

    # ---------------------------------------------------------------- text-only generation (Method A)
    @torch.no_grad()
    def generate(self, prompts, max_new_tokens=48, batch=32):
        tok = self.proc.tokenizer
        tok.padding_side = "left"
        outs = []
        for s in range(0, len(prompts), batch):
            texts = [self.proc.apply_chat_template(
                [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": [{"type": "text", "text": p}]}],
                tokenize=False, add_generation_prompt=True) for p in prompts[s:s + batch]]
            enc = tok(texts, return_tensors="pt", padding=True).to(self.device)
            gen = self.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
            outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        tok.padding_side = "right"
        return [o.strip().split("\n")[0].strip() for o in outs]


class Prefetch:
    """Builds reader inputs on CPU threads while the GPU runs. jobs: iterable of (key, fn);
    yields (key, fn()) in order, with up to `ahead` jobs in flight."""

    def __init__(self, jobs, workers=6, ahead=12):
        self.jobs, self.workers, self.ahead = iter(jobs), workers, ahead

    def __iter__(self):
        from collections import deque
        with ThreadPoolExecutor(self.workers) as ex:
            q = deque()
            for key, fn in self.jobs:
                q.append((key, ex.submit(fn)))
                if len(q) >= self.ahead:
                    k, f = q.popleft()
                    yield k, f.result()
            while q:
                k, f = q.popleft()
                yield k, f.result()
