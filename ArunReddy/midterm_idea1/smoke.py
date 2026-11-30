"""Reader sanity check on extracted dev videos: fp16 vs fp32 vision tower, speed, memory."""
import glob
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from prep import META, frame_dir, is_done
from reader import Reader, load_images
from select_frames import uniform

qs = pd.read_csv(os.path.join(META, "questions.csv"))
qs["options"] = qs.options.apply(json.loads)
dev = [v for v in json.load(open(os.path.join(META, "videos.json")))["dev"] if is_done(v)][:4]
qs = qs[qs.videoID.isin(dev)]
for fp32 in (False, True):
    r = Reader(vision_fp32=fp32)
    torch.cuda.reset_peak_memory_stats()
    correct, t0 = [], time.time()
    for q in qs.itertuples():
        paths = sorted(glob.glob(os.path.join(frame_dir(q.videoID), "*.jpg")))
        ts = json.load(open(os.path.join(frame_dir(q.videoID), "meta.json")))["t"]
        idx = uniform(len(paths), 16)
        items = [(q.question, q.options, [], []),
                 (q.question, q.options, load_images([paths[i] for i in idx]), [ts[i] for i in idx])]
        p, n = r.score(items[:1])
        p2, n2 = r.score(items[1:] * 4)  # batch of 4 to time batched reads
        correct.append((p.argmax() == q.answer_idx, p2[0].argmax() == q.answer_idx))
        print(f"fp32vis={fp32} {q.question_id} ans={'ABCD'[q.answer_idx]} blind={np.round(p[0], 3)} "
              f"u16={np.round(p2[0], 3)} tok={n2[0]} nan={np.isnan(p2).any()}", flush=True)
    dt = time.time() - t0
    print(f"fp32vis={fp32}: {len(qs)} q, blind acc {np.mean([c[0] for c in correct]):.2f}, "
          f"u16 acc {np.mean([c[1] for c in correct]):.2f}, {dt / (len(qs) * 5):.2f} s/item, "
          f"peak mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    del r
    torch.cuda.empty_cache()
