import csv
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stage_a_matrix as matrix
from windowed_tree import FinalTreeConfig


def _manifest(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "video_path", "subtitle_path", "asset_id"])
        writer.writeheader(); writer.writerows(rows)
    return path


def test_load_manifest_supports_optional_subtitles(tmp_path):
    manifest = _manifest(tmp_path / "assets.csv", [{
        "video_id": "v1", "video_path": str(tmp_path / "v1.mp4"),
        "subtitle_path": "", "asset_id": "source-1",
    }])
    asset = matrix.load_manifest(manifest)[0]
    assert asset.video_id == "v1"
    assert asset.subtitle_path is None
    assert asset.asset_id == "source-1"


def test_stage_a_conditions_match_execution_plan_and_do_not_collide(tmp_path):
    base = FinalTreeConfig(str(tmp_path), str(tmp_path / "out"))
    conditions = matrix.stage_a_conditions(base, tmp_path / "results", radii=(1, 3, 5))
    keys = {(c.boundary_method, c.mode, c.context_radius) for c in conditions}
    assert len(conditions) == 8
    assert len({c.output_dir for c in conditions}) == 8
    assert ("adjacent_h0", "video_only", 0) in keys
    assert ("adjacent_h0", "multimodal", 0) in keys
    for mode in ("video_only", "multimodal"):
        for radius in (1, 3, 5):
            assert ("windowed_h0", mode, radius) in keys


def test_stage_a_conditions_reject_invalid_or_empty_radius_sweep(tmp_path):
    base = FinalTreeConfig(str(tmp_path), str(tmp_path / "out"))
    import pytest
    with pytest.raises(ValueError):
        matrix.stage_a_conditions(base, tmp_path / "results", radii=())
    with pytest.raises(ValueError):
        matrix.stage_a_conditions(base, tmp_path / "results", radii=(0, 2))


def test_run_stage_a_writes_handoff_summary(tmp_path, monkeypatch):
    video = tmp_path / "v1.mp4"; video.touch()
    subtitle = tmp_path / "v1.srt"; subtitle.write_text("subtitle", encoding="utf-8")
    manifest = _manifest(tmp_path / "assets.csv", [{
        "video_id": "v1", "video_path": str(video), "subtitle_path": str(subtitle), "asset_id": "",
    }])
    monkeypatch.setattr(matrix, "load_runtime", lambda config: object())

    def fake_process(assets, config, runtime, continue_on_error, cache_dir):
        tree_dir = Path(config.output_dir) / "trees" / config.boundary_method / config.mode
        tree_dir.mkdir(parents=True, exist_ok=True)
        path = tree_dir / "v1.json"
        path.write_text(json.dumps({
            "video_id": "v1", "boundary_method": config.boundary_method,
            "context_radius": config.context_radius, "tree_mode": config.mode,
            "nodes": [{"id": "n0", "level": 0, "start": 0.0, "end": 10.0,
                       "parent": None, "children": ["n1"]},
                      {"id": "n1", "level": 1, "start": 0.0, "end": 10.0,
                       "parent": "n0", "children": ["n2"]},
                      {"id": "n2", "level": 2, "start": 0.0, "end": 10.0,
                       "parent": "n1", "children": []}]}, indent=2), encoding="utf-8")
        return [path], []

    monkeypatch.setattr(matrix, "process_assets", fake_process)
    output = tmp_path / "results"
    summary = matrix.run_stage_a(manifest, output, tmp_path)
    assert summary["complete"] is True
    assert len(summary["conditions"]) == 8
    assert (output / "stage_a_summary.json").is_file()
    assert (output / "stage_a_config.json").is_file()
    assert (output / "selection_manifest.csv").is_file()


def test_multimodal_conditions_are_not_applicable_without_subtitles(tmp_path, monkeypatch):
    video = tmp_path / "v1.mp4"; video.touch()
    manifest = _manifest(tmp_path / "assets.csv", [{
        "video_id": "v1", "video_path": str(video), "subtitle_path": "", "asset_id": "",
    }])
    monkeypatch.setattr(matrix, "load_runtime", lambda config: object())
    monkeypatch.setattr(matrix, "process_assets", lambda assets, config, **kwargs: ([], []))
    monkeypatch.setattr(matrix, "audit_directory", lambda path: [])
    summary = matrix.run_stage_a(manifest, tmp_path / "results", tmp_path)
    multimodal = [row for row in summary["conditions"] if row["mode"] == "multimodal"]
    assert multimodal and all(not row["applicable"] for row in multimodal)
