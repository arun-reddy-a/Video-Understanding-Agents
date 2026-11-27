import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from windowed_tree import (
    FinalTreeConfig,
    build_tree_from_embeddings,
    context_vectors,
    tree_output_path,
    write_tree,
)


def _example(config: FinalTreeConfig) -> dict:
    visual_times = np.arange(0, 121, 10, dtype=float)
    visual = np.array(
        [[1, 0]] * 4 + [[0, 1]] * 4 + [[-1, 0]] * 5,
        dtype=np.float32,
    )
    text_times = np.arange(7.5, 120, 15, dtype=float)
    text = np.eye(len(text_times), dtype=np.float32)
    texts = [f"subtitle {i}" for i in range(len(text_times))]
    return build_tree_from_embeddings(
        "007", 120.0, visual_times, visual, text_times, text, texts, [], config
    )


def test_context_vectors_are_symmetric_and_edge_padded():
    values = np.array([[1.0], [2.0], [3.0]], dtype=np.float32)
    actual = context_vectors(values, radius=1)
    assert actual.tolist() == [[1, 1, 2], [1, 2, 3], [2, 3, 3]]
    assert np.array_equal(context_vectors(values, radius=0), values)


def test_context_vectors_validate_shape_and_settings():
    with pytest.raises(ValueError, match="two-dimensional"):
        context_vectors(np.ones(3), radius=1)
    with pytest.raises(ValueError, match="non-negative"):
        context_vectors(np.ones((3, 1)), radius=-1)
    with pytest.raises(ValueError, match="at least one"):
        context_vectors(np.ones((3, 1)), radius=1, stride=0)


@pytest.mark.parametrize("changes", [
    {"boundary_method": "unknown"},
    {"context_radius": -1},
    {"context_stride": 0},
])
def test_final_config_rejects_invalid_window_settings(changes):
    with pytest.raises(ValueError):
        FinalTreeConfig("data", "output", **changes).validate()


def test_adjacent_mode_adds_provenance_without_changing_schema():
    tree = _example(FinalTreeConfig(
        "data", "output", boundary_method="adjacent_h0",
        frame_interval=10, grid_seconds=5,
        section_min_seconds=10, section_max_seconds=30,
        chapter_min_seconds=30, chapter_max_seconds=60,
    ))
    assert tree["boundary_method"] == "adjacent_h0"
    assert tree["context_radius"] == 0
    assert tree["nodes"][0]["id"] == "n0"
    assert {node["level"] for node in tree["nodes"]} == {0, 1, 2}
    json.dumps(tree)


def test_windowed_mode_is_deterministic_and_preserves_partition():
    config = FinalTreeConfig(
        "data", "output", boundary_method="windowed_h0", context_radius=2,
        frame_interval=10, grid_seconds=5,
        section_min_seconds=10, section_max_seconds=30,
        chapter_min_seconds=30, chapter_max_seconds=60,
    )
    first, second = _example(config), _example(config)
    assert first == second
    assert first["boundary_method"] == "windowed_h0"
    assert first["boundary_diagnostics"]["persistence_method"].startswith("contextual_")
    leaves = [node for node in first["nodes"] if node["level"] == 2]
    assert leaves[0]["start"] == 0
    assert leaves[-1]["end"] == 120
    assert all(left["end"] == right["start"] for left, right in zip(leaves, leaves[1:]))


def test_write_tree_uses_versioned_final_layout(tmp_path):
    config = FinalTreeConfig(
        "data", str(tmp_path), boundary_method="windowed_h0", context_radius=1,
        frame_interval=10, grid_seconds=5,
        section_min_seconds=10, section_max_seconds=30,
        chapter_min_seconds=30, chapter_max_seconds=60,
    )
    tree = _example(config)
    path = write_tree(tree, tmp_path, config)
    assert path == tree_output_path(tmp_path, config, "007")
    assert json.loads(path.read_text(encoding="utf-8"))["config_version"] == "idea3-final-v1"
    assert (tmp_path / "trees" / "config_windowed_h0_multimodal.json").is_file()

