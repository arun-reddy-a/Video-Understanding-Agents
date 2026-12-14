"""Checks on the real inputs (skipped when the data folders are not present)."""
import json, os, sys
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # final_mmml
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.join(HERE, "reference"))
import search  # noqa: E402
import midterm_tree_search  # noqa: E402

INDEX = os.path.join(ROOT, "idea3_final", "data", "index.json")
pytestmark = pytest.mark.skipif(not os.path.exists(INDEX), reason="data not present")


def load(vid, condition):
    idx = json.load(open(INDEX))[vid]
    feats = np.load(os.path.join(ROOT, idx["clip_features"]), allow_pickle=True)
    tree = json.load(open(os.path.join(ROOT, idx["trees"][condition])))
    return idx, feats, tree


@pytest.mark.parametrize("condition", ["adjacent_h0_video_only_r0", "windowed_h0_video_only_r2"])
@pytest.mark.parametrize("vid", ["601", "616", "717", "780", "899"])
def test_tree_only_endpoint_reproduces_midterm_search(vid, condition):
    idx, feats, tree = load(vid, condition)
    for q in feats["q"]:
        sims = search.frame_relevance(feats["clip"], q)
        new = search.select(tree, sims, idx["native_fps"], idx["num_frames"], budget=32, n_uniform=0)
        old = midterm_tree_search.search(tree, sims)
        assert sorted(f["second"] for f in new["frames"]) == [float(s) for s in old["seconds"]]
        assert new["sections"] == old["sections"]
