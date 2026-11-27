import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_trees import audit_directory, audit_tree, boundary_match_rate, compare_directories


def _tree(method="windowed_h0", cuts=None):
    return {
        "video_id": "007", "tree_mode": "multimodal", "boundary_method": method,
        "context_radius": 2,
        "nodes": [
            {"id": "n0", "level": 0, "start": 0, "end": 60, "parent": None, "children": ["n1"]},
            {"id": "n1", "level": 1, "start": 0, "end": 60, "parent": "n0", "children": ["n2", "n3"]},
            {"id": "n2", "level": 2, "start": 0, "end": 30, "parent": "n1", "children": []},
            {"id": "n3", "level": 2, "start": 30, "end": 60, "parent": "n1", "children": []},
        ],
        "boundary_diagnostics": {"section_cut_seconds": cuts or [30]},
    }


def test_valid_tree_audit_reports_structure():
    row = audit_tree(_tree())
    assert row["valid"] is True
    assert row["chapters"] == 1 and row["sections"] == 2
    assert row["mean_section_seconds"] == 30


def test_invalid_tree_audit_reports_gap():
    tree = _tree(); tree["nodes"][-1]["start"] = 31
    row = audit_tree(tree)
    assert row["valid"] is False
    assert any("gap or overlap" in error for error in row["errors"])


def test_boundary_comparison_uses_tolerance():
    row = boundary_match_rate(_tree("adjacent_h0", [10, 30]), _tree("windowed_h0", [12, 50]), 3)
    assert row["matched_first_cuts"] == 1
    assert row["first_to_second_match_rate"] == 0.5


def test_directory_helpers_pair_by_video_id(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir(); second.mkdir()
    (first / "007.json").write_text(json.dumps(_tree("adjacent_h0")), encoding="utf-8")
    (second / "007.json").write_text(json.dumps(_tree("windowed_h0")), encoding="utf-8")
    assert len(audit_directory(first)) == 1
    assert len(compare_directories(first, second)) == 1

