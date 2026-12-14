"""Unit tests for search.py on synthetic trees (no data, no models)."""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import search  # noqa: E402

FPS, NFRAMES = 30.0, 3000 * 30  # a 50-minute video


def make_tree(duration=3000, n_chapters=6, sections_per_chapter=4, extra=None):
    nodes = [{"id": "n0", "level": 0, "start": 0.0, "end": float(duration), "parent": None, "children": []}]
    ch_len = duration / n_chapters
    k = 1
    for c in range(n_chapters):
        cid = f"n{k}"; k += 1
        ch = {"id": cid, "level": 1, "start": c * ch_len, "end": (c + 1) * ch_len, "parent": "n0",
              "children": [], "subtitle_text": f"chapter {c}"}
        nodes[0]["children"].append(cid); nodes.append(ch)
        sec_len = ch_len / sections_per_chapter
        for s in range(sections_per_chapter):
            sid = f"n{k}"; k += 1
            nodes.append({"id": sid, "level": 2, "start": ch["start"] + s * sec_len,
                          "end": ch["start"] + (s + 1) * sec_len, "parent": cid, "children": [],
                          "subtitle_text": f"section {c}.{s}"})
            ch["children"].append(sid)
    tree = {"video_id": "999", "nodes": nodes}
    if extra:
        tree.update(extra)
    return tree


def sims(seed=0, duration=3000):
    return np.random.default_rng(seed).random(duration)


@pytest.mark.parametrize("budget,n_uniform", [(32, 0), (32, 8), (32, 16), (32, 24), (32, 32),
                                              (16, 0), (16, 4), (16, 8), (16, 12), (16, 16)])
def test_exact_budget_unique_chronological(budget, n_uniform):
    out = search.select(make_tree(), sims(), FPS, NFRAMES, budget=budget, n_uniform=n_uniform)
    frames = out["frames"]
    assert len(frames) == budget
    assert len({f["native_frame"] for f in frames}) == budget
    nf = [f["native_frame"] for f in frames]
    assert nf == sorted(nf)
    assert sum(f["source"] == "uniform" for f in frames) == n_uniform
    seconds = sorted(f["second"] for f in frames)
    assert min(np.diff(seconds)) >= search.MIN_GAP_S - 1e-6


def test_all_uniform_endpoint_is_lmms_uniform():
    out = search.select(make_tree(), sims(), FPS, NFRAMES, budget=32, n_uniform=32)
    assert [f["native_frame"] for f in out["frames"]] == list(search.lmms_uniform_indices(NFRAMES, FPS))
    assert out["sections"] == [] and out["chapters"] == []


def test_lmms_uniform_matches_karan_manifest_video_717():
    expected = [0, 3000, 6124, 9249, 12248, 15373, 18497, 21622, 24622, 27746, 30871, 33995, 36995,
                40120, 43244, 46369, 49368, 52493, 55617, 58742, 61742, 64866, 67991, 71115, 74115,
                77240, 80364, 83489, 86488, 89613, 92737, 95862]
    assert list(search.lmms_uniform_indices(95863, 29.97002997002997)) == expected


def test_tree_only_endpoint_matches_midterm_search():
    """u = 0 at budget 32 is the midterm search: 3 chapters, 4 sections, 8 frames each."""
    tree, s = make_tree(), sims(3)
    out = search.select(tree, s, FPS, NFRAMES, budget=32, n_uniform=0)
    assert len(out["chapters"]) == 3 and len(out["sections"]) == 4
    by_section = {}
    for f in out["frames"]:
        sec = next(n["id"] for n in tree["nodes"] if n["level"] == 2 and n["start"] <= f["second"] < n["end"])
        by_section[sec] = by_section.get(sec, 0) + 1
    assert sorted(by_section.values()) == [8, 8, 8, 8]


def test_section_quotas():
    assert search.section_quotas(32) == [8, 8, 8, 8]
    assert search.section_quotas(24) == [6, 6, 6, 6]
    assert search.section_quotas(16) == [4, 4, 4, 4]
    assert search.section_quotas(8) == [2, 2, 2, 2]
    assert search.section_quotas(10) == [3, 3, 2, 2]


def test_tree_frames_follow_relevance():
    s = np.zeros(3000); s[1000:1010] = 1.0  # one clearly relevant moment
    out = search.select(make_tree(), s, FPS, NFRAMES, budget=8, n_uniform=0)
    tree_secs = [f["second"] for f in out["frames"]]
    assert sum(1000 <= t < 1010 for t in tree_secs) >= 2


def test_refill_when_sections_are_tiny():
    tree = make_tree(duration=3000, n_chapters=6, sections_per_chapter=40)  # 12.5 s sections
    out = search.select(tree, sims(), FPS, NFRAMES, budget=32, n_uniform=0)
    assert len(out["frames"]) == 32 and len(out["sections"]) > 4


def test_old_trees_without_provenance_and_new_trees_with_it_load():
    old = make_tree()
    new = make_tree(extra={"boundary_method": "windowed_h0", "context_radius": 2, "tree_mode": "multimodal"})
    a = search.select(old, sims(), FPS, NFRAMES, n_uniform=16)
    b = search.select(new, sims(), FPS, NFRAMES, n_uniform=16)
    assert a["frames"] == b["frames"]


def test_deterministic():
    a = search.select(make_tree(), sims(5), FPS, NFRAMES, n_uniform=8)
    b = search.select(make_tree(), sims(5), FPS, NFRAMES, n_uniform=8)
    assert a == b


def test_subtitle_scores_can_change_section_choice():
    tree = make_tree()
    flat = np.full(3000, 0.5) + np.random.default_rng(1).random(3000) * 1e-3
    target = [n for n in tree["nodes"] if n["level"] == 2][-1]
    parent = target["parent"]
    sub = {n["id"]: (1.0 if n["id"] in (target["id"], parent) else 0.0) for n in tree["nodes"]}
    out = search.select(tree, flat, FPS, NFRAMES, budget=8, n_uniform=0, subtitle_sims=sub, use_subtitles=True)
    assert out["sections"][0] == target["id"]


def test_frame_relevance_is_cosine():
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(10, 768)) * 17
    q = rng.normal(size=768) * 15
    r = search.frame_relevance(frames.astype(np.float16), q.astype(np.float16))
    ref = (frames / np.linalg.norm(frames, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    assert np.allclose(r, ref, atol=1e-2)
