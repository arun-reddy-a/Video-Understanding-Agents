import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import videomme_tree_matrix as matrix
import pytest


def test_matrix_configs_are_isolated_and_configurable(tmp_path):
    configs = matrix.matrix_configs(tmp_path / "out", tmp_path / "work", (2, 5))
    assert len(configs) == 6
    assert len({config.output_dir for config in configs}) == 6
    assert {(c.boundary_method, c.mode, c.context_radius) for c in configs} >= {
        ("adjacent_h0", "video_only", 0),
        ("adjacent_h0", "multimodal", 0),
        ("windowed_h0", "video_only", 2),
        ("windowed_h0", "multimodal", 5),
    }


def test_audit_matrix_includes_video_only_fallback(tmp_path, monkeypatch):
    configs = matrix.matrix_configs(tmp_path / "out", tmp_path / "work", (2,))
    target = next(c for c in configs if c.boundary_method == "windowed_h0" and c.mode == "multimodal")

    def fake_audit(path):
        path = Path(path)
        if path.name == "video_only":
            return [{"video_id": "missing-sub", "valid": True}]
        return [{"video_id": "with-sub", "valid": True}]

    monkeypatch.setattr(matrix, "audit_directory", fake_audit)
    summaries = matrix.audit_matrix([target], tmp_path / "out")
    assert summaries[0]["trees"] == 2
    assert summaries[0]["valid"] == 2


def test_full_handoff_requires_primary_radius_two(tmp_path):
    selection = tmp_path / "selection.csv"
    selection.write_text("video_id,videoID\n001,asset-one\n", encoding="utf-8")
    with pytest.raises(ValueError, match="primary radius 2"):
        matrix.stream_tree_matrix(selection, tmp_path / "work", tmp_path / "out", radii=(1, 3))
