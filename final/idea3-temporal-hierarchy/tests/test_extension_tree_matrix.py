import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from extension_tree_matrix import extension_configs


def test_extension_matrix_has_full_multimodal_radius_sweep(tmp_path):
    configs = extension_configs(tmp_path / "out", tmp_path / "work", (1, 2, 3), multimodal=True)
    names = {Path(config.output_dir).name for config in configs}
    assert len(configs) == 8
    assert names == {
        "adjacent_h0_video_only_r0", "adjacent_h0_multimodal_r0",
        "windowed_h0_video_only_r1", "windowed_h0_video_only_r2", "windowed_h0_video_only_r3",
        "windowed_h0_multimodal_r1", "windowed_h0_multimodal_r2", "windowed_h0_multimodal_r3",
    }


def test_lvbench_matrix_is_video_only(tmp_path):
    configs = extension_configs(tmp_path / "out", tmp_path / "work", (1, 3), multimodal=False)
    assert len(configs) == 3
    assert {config.mode for config in configs} == {"video_only"}
