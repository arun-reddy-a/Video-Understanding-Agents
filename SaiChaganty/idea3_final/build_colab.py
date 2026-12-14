"""Builds idea3_reader_colab.ipynb (run locally; the notebook is what Sai opens in Colab)."""
import json

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})

md("""
# Idea 3 final: reader runs on Video-MME long (frames only)

Takes the frame selections made on the laptop (`idea3_final/data/selections/`), pulls those frames from Sanay's
videos on Drive, and answers all 900 questions with Karan's frozen Qwen2.5-VL-7B reader.

**Order:** reproduce `uniform` first and check it against Karan's saved rows. Only then run the other conditions.

**Before you start (once):**
1. Runtime → Change runtime type → **A100** (L4 also works; T4 does not fit the model).
2. In Google Drive, upload the whole `idea3_final` folder from your laptop (`Downloads/final_mmml/idea3_final`) to **My Drive**.
3. In Google Drive, open Sanay's shared `idea3_final_tree_results` folder → right-click → **Organize → Add shortcut** → My Drive.
   (If it is already in your My Drive, nothing to do.)

Everything slow saves to `My Drive/idea3_final/results/`, so after a disconnect just run all cells again: finished
work is skipped.
""")

md("## 1. Install and check the GPU")
code("""
!pip -q install transformers==4.57.1 qwen-vl-utils==0.0.14 accelerate decord pyarrow tyro
!nvidia-smi --query-gpu=name,memory.total --format=csv
""")

md("## 2. Paths, Karan's reader, and the selections")
code("""
from google.colab import drive
drive.mount('/content/drive')

import os, sys, json, glob, shutil, time, subprocess
IDEA3 = '/content/drive/MyDrive/idea3_final'               # uploaded from the laptop
RESULTS = f'{IDEA3}/results'                                # everything that must survive a disconnect
SHARDS = f'{RESULTS}/frame_shards'
BUNDLE = '/content/bundle'                                  # local disk: faster for the reader
REPO = '/content/vua'
READER = f'{REPO}/SaiChaganty/idea3_search_reader/reader_karan'
assert os.path.exists(f'{IDEA3}/reader_bundle.py') and os.path.exists(f'{IDEA3}/data/selections'), \
    'Upload the CONTENTS of the laptop folder final_mmml/idea3_final into My Drive/idea3_final first'
for d in [RESULTS, SHARDS, f'{BUNDLE}/frames']:
    os.makedirs(d, exist_ok=True)

# Sanay's videos: set VIDEO_DIR by hand if this does not find them
VIDEO_DIR = None
patterns = ['/content/drive/MyDrive/idea3_final_tree_results/primary_videomme/videos',
            '/content/drive/MyDrive/*/idea3_final_tree_results/primary_videomme/videos',
            '/content/drive/MyDrive/*/*/idea3_final_tree_results/primary_videomme/videos',
            '/content/drive/MyDrive/*/*/*/idea3_final_tree_results/primary_videomme/videos']
for p in patterns:
    hits = [h for h in glob.glob(p) if os.path.exists(f'{h}/717.mp4')]
    if hits:
        VIDEO_DIR = hits[0]; break
assert VIDEO_DIR, 'Videos not found: add a shortcut to Sanay\\'s idea3_final_tree_results in My Drive, or set VIDEO_DIR'
print('videos:', VIDEO_DIR, len(glob.glob(f'{VIDEO_DIR}/*.mp4')), 'mp4 files')

if not os.path.exists(REPO):
    !git clone -q -b VL-temporal-boundries https://github.com/arun-reddy-a/Video-Understanding-Agents.git {REPO}
sys.path[:0] = [IDEA3, READER]
import reader_bundle as rb
from lmms_protocol.qwen_video_frames import lmms_uniform_indices, qwen_max_pixels, resize_like_qwen

index = json.load(open(f'{IDEA3}/data/index.json'))
conditions = list(json.load(open(f'{IDEA3}/conditions.json'))['conditions'])
conditions = [c for c in conditions if os.path.exists(f'{IDEA3}/data/selections/{c}.jsonl')]
selections = rb.load_selections(f'{IDEA3}/data/selections', conditions)
print(len(selections), 'questions; conditions:', conditions)

bad = rb.check_uniform_against_lmms(selections, index, lmms_uniform_indices)
assert not bad, f'uniform frames differ from lmms-eval on videos {bad}'
print('uniform frames match lmms-eval (Karan\\'s torch code) on all 300 videos')
""")

md("## 3. Questions and options (Video-MME), and the reader manifest")
code("""
import pandas as pd
from huggingface_hub import hf_hub_download
try:
    meta_path = hf_hub_download('lmms-lab/Video-MME', 'videomme/test-00000-of-00001.parquet', repo_type='dataset')
except Exception:
    meta_path = hf_hub_download('lmms-eval/Video-MME', 'videomme/test-00000-of-00001.parquet', repo_type='dataset', revision='ead1408')
meta = pd.read_parquet(meta_path)
meta = meta[meta.question_id.isin(selections)]
questions = {r.question_id: {'question': r.question, 'options': list(r.options), 'answer': r.answer} for r in meta.itertuples()}
assert set(questions) == set(selections), 'question ids differ from the selections'

manifest = rb.build_manifest(selections, questions)
with open(f'{BUNDLE}/manifest.jsonl', 'w') as f:
    for row in manifest:
        f.write(json.dumps(row) + '\\n')
shutil.copy(f'{BUNDLE}/manifest.jsonl', f'{RESULTS}/manifest.jsonl')
print(len(manifest), 'questions in the manifest; example conditions:', {c: len(k) for c, k in manifest[0]['conditions'].items()})
""")

md("""
## 4. Export the frames (about 20 s per video; resumes)

Each video's frames are saved as one tar on Drive (`results/frame_shards/`), so a disconnect only loses the
video in progress. Videos are copied to local disk first because random reads over Drive are slow.
""")
code("""
need = rb.frames_per_video(selections)
by_youtube = {v['youtube_id']: vid for vid, v in index.items()}
todo = [yt for yt in sorted(need) if not os.path.exists(f'{SHARDS}/{yt}.tar')]
print(len(need) - len(todo), 'videos already exported,', len(todo), 'to go;', sum(map(len, need.values())), 'frames in total')
t0 = time.time()
for i, yt in enumerate(todo):
    vid = by_youtube[yt]; v = index[vid]
    local = '/content/tmp_video.mp4'
    shutil.copy(f'{VIDEO_DIR}/{vid}.mp4', local)
    jpegs = rb.export_video(local, need[yt], v['num_frames'], v['native_fps'], qwen_max_pixels, resize_like_qwen)
    rb.write_shard(jpegs, yt, f'{SHARDS}/{yt}.tar')
    if i % 10 == 0:
        print(f'{i + 1}/{len(todo)} videos, {(time.time() - t0) / 60:.1f} min', flush=True)
print('unpacked', rb.unpack_shards(SHARDS, f'{BUNDLE}/frames'), 'videos into', f'{BUNDLE}/frames')
""")

md("""
## 5. Reader, step 1: reproduce `uniform` (900 reads, about 15–25 min on an A100)

Results go straight to Drive (`results/reader_results.jsonl`), and the reader skips questions it already answered.
""")
code("""
RESULTS_FILE = f'{RESULTS}/reader_results.jsonl'
open(RESULTS_FILE, 'a').close()
link = f'{BUNDLE}/reader_results.jsonl'
if not os.path.islink(link):
    if os.path.exists(link): os.remove(link)
    os.symlink(RESULTS_FILE, link)
%cd {READER}
!python read_videomme.py --bundle-dir {BUNDLE} --conditions uniform_check
""")
code("""
check = rb.compare_reproduction(RESULTS_FILE, f'{READER}/example/qwen25_long_results.jsonl')
print(check)
print('Go on to step 2 if accuracy is about 51.2 and almost every answer matches Karan\\'s (a few flips from GPU numerics are fine).')
""")

md("## 6. Reader, step 2: every other condition (about 15–25 min per condition)")
code("""
others = [c for c in manifest[0]['conditions'] if c != 'uniform_check']
print(others)
%cd {READER}
!python read_videomme.py --bundle-dir {BUNDLE} --conditions {' '.join(others)}
""")

md("""
## 7. Results: accuracy with video-bootstrap intervals, and paired differences

Our rows are combined with Karan's saved rows (same reader, same 900 questions), so the comparisons include his
`uniform` and `clip_logdet_b0.25` (CLIP log-det) without re-running them.
""")
code("""
combined = f'{RESULTS}/combined_results.jsonl'
with open(combined, 'w') as out:
    for path in [f'{READER}/example/qwen25_long_results.jsonl', RESULTS_FILE]:
        out.write(open(path).read())
%cd {READER}
print('=== against CLIP log-det ===')
!python summarize_videomme.py --results-path {combined} --baseline clip_logdet_b0.25
print('\\n=== against uniform ===')
!python summarize_videomme.py --results-path {combined} --baseline uniform
""")
code("""
rows = pd.read_json(combined, lines=True)
keep = ['uniform', 'clip_logdet_b0.25'] + list(manifest[0]['conditions'])
table = (rows[rows.condition.isin(keep)].pivot_table(index='task', columns='condition', values='correct', aggfunc='mean') * 100).round(1)
table.loc['ALL'] = (rows[rows.condition.isin(keep)].groupby('condition').correct.mean() * 100).round(1)
table.to_csv(f'{RESULTS}/accuracy_by_task.csv')
table
""")

md("""
## 8. (Optional, later) Subtitle scores for the multimodal-tree conditions

Computes the MiniLM similarity between each question (+ options) and every chapter/section summary of the two
multimodal trees. Download `results/subtitle_sims.json` to `final_mmml/idea3_final/data/` on the laptop, and the
`tree_old_mm`, `tree_new_mm` and `mix16_new_mm` selections can be made there.
""")
code("""
!pip -q install sentence-transformers
from sentence_transformers import SentenceTransformer
import numpy as np
texts = json.load(open(f'{IDEA3}/data/_work/node_texts.json'))
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda')
qtext = {qid: q['question'] + '\\n' + '\\n'.join(q['options']) for qid, q in questions.items()}
qids = sorted(qtext)
qemb = dict(zip(qids, model.encode([qtext[q] for q in qids], normalize_embeddings=True, batch_size=128)))
sims = {}
for cond, videos in texts.items():
    sims[cond] = {}
    for vid, nodes in videos.items():
        ids = [n for n, t in nodes.items() if t.strip()]
        if not ids:
            continue
        nemb = model.encode([nodes[n] for n in ids], normalize_embeddings=True, batch_size=128)
        for qid in [q for q in qids if q.split('-')[0] == vid]:
            sims[cond][qid] = {n: float(s) for n, s in zip(ids, nemb @ qemb[qid])}
json.dump(sims, open(f'{RESULTS}/subtitle_sims.json', 'w'))
print({c: len(v) for c, v in sims.items()}, 'questions with subtitle scores per tree')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    src = c["source"]; c["source"] = [l + "\n" for l in src.split("\n")]; c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open("idea3_reader_colab.ipynb", "w"), indent=1)
print("wrote", len(cells), "cells")
