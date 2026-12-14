"""Frozen Qwen2.5-VL-7B reader for multiple-choice questions with any number of options (CG-Bench has 5-8).

Same protocol as Karan's read_videomme.py (system prompt, video before text, lmms-eval instruction, frames at
qwen-vl-utils size, processor's default 2 fps temporal positions), with the team protocol's answer rule:
the prediction is the argmax over the question's own option letters of the first next-token logits, so there
is no generation and no parsing. With four options the prompt is word-for-word Karan's.

Usage: python read_mc.py --bundle-dir DIR [--conditions a b ...]   (run from Karan's reader folder or with it
on PYTHONPATH; resumes from DIR/reader_results.jsonl)
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import tyro
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from jsonl import read_resumable
from lmms_protocol.qwen_video_frames import FPS, LMMS_MAX_PIXELS, LMMS_MIN_PIXELS

SYSTEM_PROMPT = 'You are a helpful assistant.'
POST_PROMPT = "\nAnswer with the option's letter from the given choices directly."


def option_letters(options):
    return [o.split('.', 1)[0].strip() for o in options]


def build_prompt(item):
    letters = option_letters(item['options'])
    letter_list = ', '.join(letters[:-1]) + ', or ' + letters[-1]
    head = ('Select the best answer to the following multiple-choice question based on the video and the subtitles. '
            f'Respond with only the letter ({letter_list}) of the correct option.')
    return head + '\n' + item['question'] + '\n' + '\n'.join(item['options']) + '\n' + POST_PROMPT


@dataclass
class Config:
    bundle_dir: Path
    conditions: list[str] = field(default_factory=list)
    model_id: str = 'Qwen/Qwen2.5-VL-7B-Instruct'
    device: str = 'cuda'


def load_video(bundle_dir, item, keys):
    frames = [np.asarray(Image.open(bundle_dir / 'frames' / item['video'] / f'{k}.jpg').convert('RGB')) for k in keys]
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)


@torch.no_grad()
def score(model, processor, letter_ids, item, video, device):
    content = ([{'type': 'video'}] if video is not None else []) + [{'type': 'text', 'text': build_prompt(item)}]
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}, {'role': 'user', 'content': content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    kwargs = {} if video is None else {'videos': [video], 'fps': FPS, 'do_sample_frames': False}
    inputs = processor(text=[text], return_tensors='pt', **kwargs).to(device)
    start = time.time()
    logits = model(**inputs).logits[0, -1]
    letters = option_letters(item['options'])
    p = torch.softmax(logits[[letter_ids[l] for l in letters]].float(), dim=-1).tolist()
    return letters, p, inputs['input_ids'].shape[1], round(time.time() - start, 2)


def main(cfg: Config):
    items = [json.loads(l) for l in (cfg.bundle_dir / 'manifest.jsonl').read_text().splitlines()]
    out_path = cfg.bundle_dir / 'reader_results.jsonl'
    done = {(r['qid'], r['condition']) for r in read_resumable(out_path)}
    processor = AutoProcessor.from_pretrained(cfg.model_id, min_pixels=LMMS_MIN_PIXELS, max_pixels=LMMS_MAX_PIXELS)
    model = (Qwen2_5_VLForConditionalGeneration
             .from_pretrained(cfg.model_id, dtype=torch.bfloat16, attn_implementation='sdpa')
             .to(cfg.device).eval())
    letter_ids = {l: processor.tokenizer.encode(l, add_special_tokens=False)[0] for l in 'ABCDEFGHIJ'}
    with out_path.open('a') as f:
        for item in items:
            for cond, keys in item['conditions'].items():
                if (cfg.conditions and cond not in cfg.conditions) or (item['qid'], cond) in done:
                    continue
                video = load_video(cfg.bundle_dir, item, keys) if keys else None
                letters, p, n_tok, secs = score(model, processor, letter_ids, item, video, cfg.device)
                pred = letters[int(np.argmax(p))]
                row = {'qid': item['qid'], 'video': item['video'], 'task': item['task'], 'condition': cond,
                       'n_frames': len(keys), 'n_options': len(letters), 'n_tokens': n_tok, 'pred': pred,
                       'answer': item['answer'], 'correct': pred == item['answer'],
                       'p_correct': p[letters.index(item['answer'])], 'p': p, 'seconds': secs}
                f.write(json.dumps(row) + '\n')
                f.flush()
                print(f"{item['qid']:20} {cond:14} {n_tok:6d} tok pred={pred} ans={item['answer']} "
                      f"p_correct={row['p_correct']:.2f} {secs}s")


if __name__ == '__main__':
    main(tyro.cli(Config))
