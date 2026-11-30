"""Video-MME annotations and the fixed splits used by all three experiments.

  long_test : all 300 long videos (900 q)          Video-MME long = test (team protocol)
  medium_A  : 150 medium videos (450 q)            Exp 2 (failure anatomy)
  medium_B  : 150 medium videos (450 q)            Exp 3 dev sweep
Medium videos are split by video, stratified by domain, with a fixed seed. Long questions on the 80
videos the midterm used (tuning or test) are flagged so results can also be reported without them.
"""
import json
import os
import re

import numpy as np
import pandas as pd

from .paths import CODE_META, META, VIDEOMME

SEED = 20261130
CATEGORY = {
    "Temporal Perception": "Perception", "Spatial Perception": "Perception",
    "Attribute Perception": "Perception", "Action Recognition": "Perception",
    "Object Recognition": "Perception", "OCR Problems": "Perception",
    "Counting Problem": "Reasoning", "Temporal Reasoning": "Reasoning", "Spatial Reasoning": "Reasoning",
    "Action Reasoning": "Reasoning", "Object Reasoning": "Reasoning",
    "Information Synopsis": "Synopsis",
}
_PREFIX = re.compile(r"^\s*[A-D][\.\)]\s*")


def strip_option(o):
    return _PREFIX.sub("", o).strip()


def zip_index():
    """{videoID: (member name, chunk, bytes)} for all 900 Video-MME videos."""
    idx = json.load(open(os.path.join(CODE_META, "zip_index.json")))
    return {k.split("/")[-1].rsplit(".", 1)[0]: (k, v[0], v[1]) for k, v in idx.items()}


def build_questions():
    """Writes /vol/meta/questions.parquet (called once in the container)."""
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download(VIDEOMME, "videomme/test-00000-of-00001.parquet", repo_type="dataset"))
    df = df[df.duration.isin(["long", "medium"])].copy()
    df["options"] = df["options"].apply(list)
    df = df.rename(columns={"question_id": "qid", "videoID": "video", "task_type": "task"})
    df["category"] = df.task.map(CATEGORY)

    rng = np.random.default_rng(SEED)
    split = {}
    for v in df[df.duration == "long"].video.unique():
        split[v] = "long_test"
    med = df[df.duration == "medium"].drop_duplicates("video")
    flip = 0
    for dom, g in med.groupby("domain"):
        vids = sorted(g.video)
        rng.shuffle(vids)
        for v in vids:
            split[v] = "medium_A" if flip % 2 == 0 else "medium_B"
            flip += 1
    df["split"] = df.video.map(split)

    touched = set(json.load(open(os.path.join(CODE_META, "midterm_touched.json")))["videos"])
    df["midterm_touched"] = df.video.isin(touched)
    # A fixed, task-balanced processing order: round-robin over tasks within each split, so a run
    # stopped early still covers every task evenly.
    df["order"] = -1
    for s, g in df.groupby("split"):
        vid_order = {v: i for i, v in enumerate(rng.permutation(sorted(g.video.unique())))}
        g = g.assign(_v=g.video.map(vid_order)).sort_values(["_v", "qid"])
        df.loc[g.index, "order"] = np.arange(len(g))
    os.makedirs(META, exist_ok=True)
    df = df[["qid", "video", "duration", "domain", "sub_category", "task", "category", "question", "options",
             "answer", "split", "midterm_touched", "order"]].reset_index(drop=True)
    df.to_parquet(os.path.join(META, "questions.parquet"))
    return df


def questions(split=None):
    df = pd.read_parquet(os.path.join(META, "questions.parquet"))
    df["options"] = df["options"].apply(list)
    if split is not None:
        df = df[df.split == split]
    return df.sort_values("order").reset_index(drop=True)


def item(row):
    """Question dict as the reader wants it."""
    return {"qid": row["qid"], "video": row["video"], "task": row["task"], "question": row["question"],
            "options": list(row["options"]), "answer": row["answer"]}
