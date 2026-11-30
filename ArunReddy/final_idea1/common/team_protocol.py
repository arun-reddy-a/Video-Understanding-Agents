"""The team reader's protocol constants and frame functions, copied from Karan's reader
(origin/VL-temporal-boundries: SaiChaganty/idea3_search_reader/reader_karan/lmms_protocol/qwen_video_frames.py
and read_videomme.py). Only change: lmms_uniform_indices takes the number of frames to keep, so the
64- and 128-frame cost-reference rows use the same sampler as the 32-frame protocol row.
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

# qwen-vl-utils vision_process.py
IMAGE_FACTOR = 28
FPS = 2.0
FPS_MAX_FRAMES = 768
VIDEO_MAX_PIXELS = 768 * 28 * 28
VIDEO_TOTAL_PIXELS = int(128000 * 28 * 28 * 0.9)
FRAME_FACTOR = 2

# lmms-eval qwen2_5_vl defaults
LMMS_MIN_PIXELS = 256 * 28 * 28
LMMS_MAX_PIXELS = 1605632
LMMS_MAX_NUM_FRAMES = 32

LETTERS = "ABCD"
SYSTEM_PROMPT = "You are a helpful assistant."
OPTION_PROMPT = (
    "Select the best answer to the following multiple-choice question based on the video and the subtitles. "
    "Respond with only the letter (A, B, C, or D) of the correct option."
)
POST_PROMPT = "\nAnswer with the option's letter from the given choices directly."


def build_prompt(question, options):
    """options are Video-MME's raw strings, which already start with 'A. ', 'B. ', ..."""
    return OPTION_PROMPT + "\n" + question + "\n" + "\n".join(options) + "\n" + POST_PROMPT


def qwen_decode_count(total_frames, native_fps):
    num_frames = total_frames / native_fps * FPS
    num_frames = min(max(num_frames, 4), FPS_MAX_FRAMES, total_frames)
    return int(num_frames // FRAME_FACTOR * FRAME_FACTOR)


def lmms_uniform_indices(total_frames, native_fps, n_keep=LMMS_MAX_NUM_FRAMES):
    """Native frame numbers lmms-eval feeds the reader: qwen-vl-utils decodes its 2 fps frames, then
    lmms-eval keeps n_keep of them (32 in the protocol)."""
    num_decoded = qwen_decode_count(total_frames, native_fps)
    decoded = torch.linspace(0, total_frames - 1, num_decoded).round().long().numpy()
    kept = np.unique(np.linspace(0, num_decoded - 1, n_keep, dtype=int))
    if num_decoded - 1 not in kept:
        kept = np.unique(np.append(kept, num_decoded - 1))
    return decoded[kept]


def qwen_max_pixels(total_frames, native_fps):
    num_decoded = qwen_decode_count(total_frames, native_fps)
    max_pixels = max(min(VIDEO_MAX_PIXELS, VIDEO_TOTAL_PIXELS / num_decoded * FRAME_FACTOR), int(LMMS_MIN_PIXELS * 1.05))
    return min(LMMS_MAX_PIXELS, max_pixels)


def smart_resize(height, width, min_pixels, max_pixels, factor=IMAGE_FACTOR):
    resized_height = max(factor, round(height / factor) * factor)
    resized_width = max(factor, round(width / factor) * factor)
    if resized_height * resized_width > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        resized_height = math.floor(height / beta / factor) * factor
        resized_width = math.floor(width / beta / factor) * factor
    elif resized_height * resized_width < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        resized_height = math.ceil(height * beta / factor) * factor
        resized_width = math.ceil(width * beta / factor) * factor
    return resized_height, resized_width


def resize_like_qwen(frames, max_pixels):
    """uint8 (n, h, w, 3) -> uint8 frames at qwen-vl-utils' size (torch bicubic, antialias)."""
    _, height, width, _ = frames.shape
    rh, rw = smart_resize(height, width, LMMS_MIN_PIXELS, max_pixels)
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2).float()
    resized = F.interpolate(pixels, size=(rh, rw), mode="bicubic", antialias=True, align_corners=False)
    return resized.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()


def read_resumable(path):
    """Rows of an append-only JSONL file; a truncated last line from a killed run is dropped."""
    import json
    import os
    if not os.path.exists(path):
        return []
    lines = open(path).read().splitlines()
    rows = []
    for i, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if i != len(lines) - 1:
                raise
            open(path, "w").write("".join(x + "\n" for x in lines[:-1]))
    return rows
