import sys
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from store_videomme_videos import read_selection, sha256_file, video_entries


def test_read_selection_and_sha256(tmp_path):
    manifest = tmp_path / "selection.csv"
    manifest.write_text("video_id,videoID\n601,asset-a\n", encoding="utf-8")
    assert read_selection(manifest)["asset-a"]["video_id"] == "601"
    payload = tmp_path / "payload"
    payload.write_bytes(b"abc")
    assert sha256_file(payload) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_video_entries_selects_only_requested_mp4(tmp_path):
    archive_path = tmp_path / "videos.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/wanted.mp4", b"video")
        archive.writestr("nested/other.mp4", b"other")
        archive.writestr("nested/wanted.txt", b"text")
    with zipfile.ZipFile(archive_path) as archive:
        found = video_entries(archive, {"wanted"})
    assert set(found) == {"wanted"}
