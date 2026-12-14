"""Builds idea3_extension_colab.ipynb: Idea 3 on LVBench test and CG-Bench test (frames only, 32 frames)."""
import json

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")})

md("""
# Idea 3 extension: LVBench test and CG-Bench test (frames only, 32 frames)

Same search as the Video-MME run, on Karan's frozen test splits, using Sanay's trees and videos
(`idea3_final_tree_results/cg_lvbench_extension`). Conditions: `uniform`, `logdet` (CLIP log-det, re-run on our
video copies so comparisons are paired), `tree_old_vo`, `tree_new_vo`, `mix8/16/24_new_vo`.

**Order:** LVBench first (24 videos, 360 questions, about 1.5 h), then CG-Bench (171 videos, 1,738 questions,
about 6–8 h). Every stage saves to `My Drive/idea3_final/extension_results/` and skips finished work, so after a
disconnect just **Runtime → Run all** again.

**Before you start:** Runtime → Change runtime type → **A100**. The code is already in
`My Drive/idea3_final/extension_code/`, and the shortcut to Sanay's `idea3_final_tree_results` must still be in My Drive.
""")

md("## 1. Install")
code("""
!pip -q install transformers==4.57.1 qwen-vl-utils==0.0.14 accelerate decord pyarrow tyro
!nvidia-smi --query-gpu=name,memory.total --format=csv
!ffmpeg -version | head -1
""")

md("## 2. Paths, code and inputs")
code("""
from google.colab import drive
drive.mount('/content/drive')
import os, sys, json, glob, shutil, tarfile, time, subprocess, importlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

CODE = '/content/drive/MyDrive/idea3_final/extension_code'
OUT = '/content/drive/MyDrive/idea3_final/extension_results'
REPO = '/content/vua'
READER = f'{REPO}/SaiChaganty/idea3_search_reader/reader_karan'
DATASETS_TO_RUN = ['lvbench_test', 'cgbench_test']        # LVBench first: small and quick

assert os.path.exists(f'{CODE}/ext_pipeline.py'), 'extension_code folder not found in My Drive/idea3_final'
hits = [p for pat in ['/content/drive/MyDrive/idea3_final_tree_results/cg_lvbench_extension',
                      '/content/drive/MyDrive/*/idea3_final_tree_results/cg_lvbench_extension',
                      '/content/drive/MyDrive/*/*/idea3_final_tree_results/cg_lvbench_extension']
        for p in glob.glob(pat) if os.path.exists(f'{p}/splits')]
assert hits, 'Sanay\\'s cg_lvbench_extension folder not found: check the idea3_final_tree_results shortcut in My Drive'
EXT = hits[0]
print('extension inputs:', EXT)
os.makedirs(OUT, exist_ok=True)

if not os.path.exists(REPO):
    !git clone -q -b VL-temporal-boundries https://github.com/arun-reddy-a/Video-Understanding-Agents.git {REPO}
sys.path[:0] = [CODE, READER]
import ext_pipeline as ep, reader_bundle as rb, search
from lmms_protocol.qwen_video_frames import qwen_max_pixels, resize_like_qwen
rb.RENAME = {}                                           # no Karan rows in these files, keep our names

data = {}
for ds in DATASETS_TO_RUN:
    qs = ep.load_split(EXT, ds)
    vids = ep.find_videos(EXT, ds)
    trees = {k: ep.find_trees(EXT, ds, c) for k, c in ep.TREE_CONDITIONS.items()}
    need = sorted({q['video'] for q in qs})
    missing = {'videos': [v for v in need if v not in vids],
               **{f'tree_{k}': [v for v in need if v not in t] for k, t in trees.items()}}
    print(f"{ds}: {len(qs)} questions, {len(need)} videos; missing:", {k: len(v) for k, v in missing.items()})
    assert not any(missing.values()), missing
    data[ds] = {'questions': qs, 'videos': vids, 'trees': trees, 'need': need}
""")

md("""
## 3. CLIP ViT-L/14 features, one frame per second (resumes; LVBench ~30 min, CG-Bench ~2–3 h)

Videos are copied to local disk and decoded by several ffmpeg processes in parallel while the GPU encodes.
""")
code("""
import torch
from transformers import CLIPModel, CLIPTokenizer
clip_model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14', torch_dtype=torch.float16).cuda().eval()
clip_tok = CLIPTokenizer.from_pretrained('openai/clip-vit-large-patch14')

def prepare(ds, v):
    src = data[ds]['videos'][v]
    local = f'/content/tmp_clip/{os.path.basename(src)}'
    os.makedirs('/content/tmp_clip', exist_ok=True)
    shutil.copy(src, local)
    try:
        frames = ep.decode_1fps_224(local)
        num_frames, fps = ep.video_meta(local)
    finally:
        os.remove(local)
    return frames, num_frames, fps

for ds in DATASETS_TO_RUN:
    fdir = f'{OUT}/clip/{ds}'
    os.makedirs(fdir, exist_ok=True)
    todo = [v for v in data[ds]['need'] if not os.path.exists(f'{fdir}/{v}.npz')]
    print(ds, len(data[ds]['need']) - len(todo), 'done,', len(todo), 'to go')
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures, nxt = {}, 0
        for i, v in enumerate(todo):
            while nxt < len(todo) and len(futures) < 8:          # at most 8 decoded videos in memory
                futures[todo[nxt]] = pool.submit(prepare, ds, todo[nxt]); nxt += 1
            frames, num_frames, fps = futures.pop(v).result()
            feats = ep.clip_image_features(frames, clip_model, 'cuda')
            np.savez(f'{fdir}/{v}.npz', clip=feats, num_frames=num_frames, fps=fps)
            del frames
            if i % 5 == 0:
                print(f'  {i + 1}/{len(todo)} {v}: {len(feats)} s of video, {(time.time() - t0) / 60:.1f} min', flush=True)
    qpath = f'{OUT}/clip/{ds}__questions.npz'
    if not os.path.exists(qpath):
        qs = data[ds]['questions']
        q = ep.clip_text_features([x['question'] for x in qs], clip_model, clip_tok, 'cuda')
        np.savez(qpath, qid=np.array([x['qid'] for x in qs]), q=q)
    print(ds, 'features complete')
del clip_model; torch.cuda.empty_cache()
""")

md("## 4. Frame selection and evidence hits (CPU, a few minutes)")
code("""
import pandas as pd
hit_tables = {}
for ds in DATASETS_TO_RUN:
    qs = data[ds]['questions']
    qf = np.load(f'{OUT}/clip/{ds}__questions.npz')
    qvec = dict(zip(qf['qid'], qf['q']))
    feats, metas = {}, {}
    for v in data[ds]['need']:
        z = np.load(f'{OUT}/clip/{ds}/{v}.npz')
        feats[v] = {'clip': z['clip'], 'q': {}}
        metas[v] = (int(z['num_frames']), float(z['fps']))
    for x in qs:
        feats[x['video']]['q'][x['qid']] = qvec[x['qid']]
    trees = {k: {v: json.load(open(p)) for v, p in t.items() if v in feats} for k, t in data[ds]['trees'].items()}
    sel = ep.select_all(qs, feats, metas, trees, budget=32)
    sdir = f'{OUT}/selections/{ds}'
    os.makedirs(sdir, exist_ok=True)
    moments = {x['qid']: x['moments'] for x in qs}
    rows = []
    for cond, srows in sel.items():
        with open(f'{sdir}/{cond}.jsonl', 'w') as f:
            for r in srows:
                any_hit, all_hit = ep.moment_hits([fr['second'] for fr in r['frames']], moments[r['qid']])
                r['moment_any'], r['moment_all'] = any_hit, all_hit
                f.write(json.dumps(r) + '\\n')
                rows.append({'condition': cond, 'any': any_hit, 'all': all_hit})
    hit_tables[ds] = (pd.DataFrame(rows).groupby('condition')[['any', 'all']].mean() * 100).round(1)
    hit_tables[ds].to_csv(f'{OUT}/{ds}_moment_hits.csv')
    print(f'\\n{ds}: % of questions where a selected frame lands within 5 s of the evidence (any / every moment)')
    print(hit_tables[ds])
""")

md("""
## 5. Reader bundles: manifest and frames (resumes; LVBench ~15 min, CG-Bench ~1–1.5 h)
""")
code("""
bundles = {}
for ds in DATASETS_TO_RUN:
    BUNDLE = f'/content/bundle_{ds}'
    SH = f'{OUT}/frame_shards/{ds}'
    os.makedirs(f'{BUNDLE}/frames', exist_ok=True); os.makedirs(SH, exist_ok=True)
    selections = rb.load_selections(f'{OUT}/selections/{ds}', list(ep.CONDITIONS))
    questions = {x['qid']: {'question': x['question'], 'options': x['options'], 'answer': x['answer']}
                 for x in data[ds]['questions']}
    manifest = rb.build_manifest(selections, questions)
    with open(f'{BUNDLE}/manifest.jsonl', 'w') as f:
        for row in manifest:
            f.write(json.dumps(row) + '\\n')
    need = rb.frames_per_video(selections)
    print(ds, 'unpacked', rb.unpack_shards(SH, f'{BUNDLE}/frames'), 'saved shards')
    todo = rb.missing_frames(need, f'{BUNDLE}/frames')
    print(ds, len(need) - len(todo), 'videos complete,', len(todo), 'need frames')
    t0 = time.time()
    for i, v in enumerate(sorted(todo)):
        src = data[ds]['videos'][v]
        local = f'/content/tmp_export{os.path.splitext(src)[1]}'
        shutil.copy(src, local)
        z = np.load(f'{OUT}/clip/{ds}/{v}.npz')
        jpegs = rb.export_video(local, todo[v], int(z['num_frames']), float(z['fps']), qwen_max_pixels, resize_like_qwen)
        shard = rb.next_shard_path(SH, v)
        rb.write_shard(jpegs, v, shard)
        with tarfile.open(shard) as tar:
            tar.extractall(f'{BUNDLE}/frames')
        if i % 10 == 0:
            print(f'  {i + 1}/{len(todo)} videos, {(time.time() - t0) / 60:.1f} min', flush=True)
    assert not rb.missing_frames(need, f'{BUNDLE}/frames')
    bundles[ds] = BUNDLE
    print(ds, 'bundle ready:', len(manifest), 'questions')
""")

md("""
## 6. Reader (resumes). LVBench: 7 conditions × 360; CG-Bench: 7 × 1,738

Baselines first, then the main conditions, then the rest, so a disconnect still leaves the most important results.
""")
code("""
GROUPS = [['uniform', 'logdet'], ['tree_new_vo', 'mix16_new_vo'], ['tree_old_vo', 'mix8_new_vo', 'mix24_new_vo']]
os.makedirs(f'{OUT}/reader', exist_ok=True)
for ds in DATASETS_TO_RUN:
    results = f'{OUT}/reader/{ds}_reader_results.jsonl'
    open(results, 'a').close()
    link = f'{bundles[ds]}/reader_results.jsonl'
    if not os.path.islink(link):
        if os.path.exists(link): os.remove(link)
        os.symlink(results, link)
    for group in GROUPS:
        print(f'=== {ds}: {group}', flush=True)
        !cd {READER} && PYTHONPATH={READER} python {CODE}/read_mc.py --bundle-dir {bundles[ds]} --conditions {' '.join(group)} 2>&1 | awk 'NR % 200 == 1'
""")

md("""
## 7. Results: accuracy, paired differences, evidence hits, and Karan's numbers as a sanity check
""")
code("""
KARAN_32 = {'lvbench_test': {'uniform': 38.3, 'logdet': 45.8}, 'cgbench_test': {'uniform': 35.3, 'logdet': 38.7}}
report = []
for ds in DATASETS_TO_RUN:
    rows = [json.loads(l) for l in open(f'{OUT}/reader/{ds}_reader_results.jsonl')]
    table = pd.DataFrame(ep.summarize(rows, baseline='logdet', second='uniform')).set_index('condition').round(1)
    table['moment_any'] = hit_tables[ds]['any'] if ds in hit_tables else None
    table.to_csv(f'{OUT}/{ds}_summary.csv')
    print(f'\\n===== {ds} (Karan at 32 frames: uniform {KARAN_32[ds]["uniform"]}, log-det {KARAN_32[ds]["logdet"]})')
    print(table.to_string())
    by_task = (pd.DataFrame(rows).pivot_table(index='task', columns='condition', values='correct', aggfunc='mean') * 100).round(1)
    by_task.to_csv(f'{OUT}/{ds}_accuracy_by_task.csv')
    try:
        report.append(f'## {ds}\\n\\n' + table.to_markdown() + '\\n')
    except ImportError:
        report.append(f'## {ds}\\n\\n```\\n' + table.to_string() + '\\n```\\n')
open(f'{OUT}/extension_summary.md', 'w').write('# Idea 3 extension results (32 frames, frames only)\\n\\n' + '\\n'.join(report))
print('\\nsaved', f'{OUT}/extension_summary.md')
""")

md("## 8. Free the GPU (run last)")
code("""
from google.colab import runtime
runtime.unassign()   # disconnects on purpose; everything is saved on Drive
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "machine_shape": "hm"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    src = c["source"]; c["source"] = [l + "\n" for l in src.split("\n")]; c["source"][-1] = c["source"][-1].rstrip("\n")
json.dump(nb, open("idea3_extension_colab.ipynb", "w"), indent=1)
print("wrote", len(cells), "cells")
