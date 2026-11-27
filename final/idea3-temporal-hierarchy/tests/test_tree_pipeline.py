import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import tree_pipeline as pipeline
from tree_pipeline import TreeRuntime, VideoAsset, process_assets, process_video
from windowed_tree import FinalTreeConfig


def _patch_encoders(monkeypatch):
    visual_times = np.arange(0, 61, 10, dtype=float)
    visual = np.array(
        [[1, 0], [1, 0], [0, 1], [0, 1], [-1, 0], [-1, 0], [0, -1]],
        dtype=np.float32,
    )
    text_times = np.array([7.5, 22.5, 37.5, 52.5])
    text = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=np.float32)
    monkeypatch.setattr(pipeline.midterm, "_video_metadata", lambda *a: (30.0, 60.0, 1800))
    monkeypatch.setattr(
        pipeline.midterm, "encode_video_frames", lambda *a, **k: (visual_times, visual)
    )
    monkeypatch.setattr(
        pipeline.midterm,
        "encode_subtitle_windows",
        lambda *a, **k: (text_times, text, ["a", "b", "c", "d"], []),
    )


def _config(tmp_path, mode="multimodal"):
    return FinalTreeConfig(
        str(tmp_path), str(tmp_path / "out"), mode=mode,
        frame_interval=10, grid_seconds=5,
        section_min_seconds=10, section_max_seconds=30,
        chapter_min_seconds=30, chapter_max_seconds=60,
    )


def test_process_video_writes_multimodal_tree(tmp_path, monkeypatch):
    _patch_encoders(monkeypatch)
    video, subtitle = tmp_path / "video.mp4", tmp_path / "video.srt"
    video.touch(); subtitle.write_text("subtitle", encoding="utf-8")
    runtime = TreeRuntime("cpu", "processor", "visual", "text")
    path = process_video(VideoAsset("007", video, subtitle, "asset"), _config(tmp_path), runtime)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tree_mode"] == "multimodal"
    assert payload["asset_id"] == "asset"
    assert payload["subtitle_fallback"] is False


def test_missing_subtitle_falls_back_without_text_encoder(tmp_path, monkeypatch):
    _patch_encoders(monkeypatch)
    video = tmp_path / "video.mp4"; video.touch()
    runtime = TreeRuntime("cpu", "processor", "visual", None)
    path = process_video(VideoAsset("007", video, None), _config(tmp_path), runtime)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tree_mode"] == "video_only"
    assert payload["subtitle_fallback"] is True
    assert all(node["subtitle_text"] == "" for node in payload["nodes"])


def test_process_assets_records_failure_and_continues(tmp_path, monkeypatch):
    _patch_encoders(monkeypatch)
    good = tmp_path / "good.mp4"; good.touch()
    runtime = TreeRuntime("cpu", "processor", "visual", None)
    written, failures = process_assets(
        [VideoAsset("good", good), VideoAsset("missing", tmp_path / "missing.mp4")],
        _config(tmp_path, mode="video_only"),
        runtime=runtime,
    )
    assert len(written) == 1
    assert failures and failures[0][0] == "missing"

