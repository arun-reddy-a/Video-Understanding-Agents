import csv
import json
import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import stream_videomme as streaming
from windowed_tree import FinalTreeConfig, tree_output_path


def _selection(path: Path):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "videoID"])
        writer.writeheader()
        writer.writerow({"video_id": "007", "videoID": "asset-a"})


def test_read_selection_requires_rows(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("video_id,videoID\n", encoding="utf-8")
    try:
        streaming.read_selection(path)
    except ValueError as exc:
        assert "empty" in str(exc).lower()
    else:
        raise AssertionError("empty selection should fail")


def test_streaming_processes_then_removes_video_and_archive(tmp_path, monkeypatch):
    selection = tmp_path / "selection.csv"; _selection(selection)
    source_video_zip = tmp_path / "source-video.zip"
    with zipfile.ZipFile(source_video_zip, "w") as archive:
        archive.writestr("videos/asset-a.mp4", b"small fake video")
    source_subtitle_zip = tmp_path / "source-subtitle.zip"
    with zipfile.ZipFile(source_subtitle_zip, "w") as archive:
        archive.writestr("subtitles/asset-a.srt", "subtitle")

    def fake_download(url, destination):
        source = source_subtitle_zip if destination.name == "subtitle.zip" else source_video_zip
        destination.write_bytes(source.read_bytes())
        return destination

    config = FinalTreeConfig(str(tmp_path / "work"), str(tmp_path / "out"), max_videos=None)
    monkeypatch.setattr(streaming, "ARCHIVE_COUNT", 1)
    monkeypatch.setattr(streaming, "_download", fake_download)
    monkeypatch.setattr(streaming, "load_runtime", lambda config: "runtime")

    seen = {}
    def fake_process(asset, active_config, runtime):
        seen["video_existed"] = asset.video_path.is_file()
        seen["subtitle_existed"] = asset.subtitle_path.is_file()
        output = tree_output_path(active_config.output_dir, active_config, asset.video_id)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({"video_id": asset.video_id}), encoding="utf-8")
        return output

    monkeypatch.setattr(streaming, "process_video", fake_process)
    result = streaming.stream_selected_videos(selection, tmp_path / "work", config)
    assert result["completed"] == ["007"]
    assert seen == {"video_existed": True, "subtitle_existed": True}
    assert not (tmp_path / "work" / "asset-a.mp4").exists()
    assert not (tmp_path / "work" / "videos_chunked_01.zip").exists()
    assert streaming.progress_path(config.output_dir, config).is_file()


def test_completed_output_is_skipped_on_resume(tmp_path, monkeypatch):
    selection = tmp_path / "selection.csv"; _selection(selection)
    config = FinalTreeConfig(str(tmp_path / "work"), str(tmp_path / "out"), max_videos=None)
    output = tree_output_path(config.output_dir, config, "007")
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(streaming, "prepare_subtitles", lambda *a, **k: set())
    monkeypatch.setattr(streaming, "load_runtime", lambda config: "runtime")
    monkeypatch.setattr(streaming, "_download", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    result = streaming.stream_selected_videos(selection, tmp_path / "work", config)
    assert result["missing_from_archives"] == []

