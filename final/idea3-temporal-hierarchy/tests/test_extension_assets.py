import hashlib
import io
import json
import sys
import tarfile
import zipfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from acquire_extension_assets import safe_extract_splits, validate_splits, write_manifest, _zip_selected


def _split_bundle(path: Path) -> dict[str, bytes]:
    payloads = {}
    manifest = {}
    for name in ("cg_val_dev", "cgbench_test", "lvbench_dev", "lvbench_test"):
        payload = (json.dumps({"video": f"{name}-video"}) + "\n").encode()
        payloads[f"splits/{name}.jsonl"] = payload
        manifest[name] = {"sha256": hashlib.sha256(payload).hexdigest()}
    payloads["splits/manifest.json"] = json.dumps(manifest).encode()
    with tarfile.open(path, "w:gz") as bundle:
        for name, payload in payloads.items():
            info = tarfile.TarInfo(name); info.size = len(payload)
            bundle.addfile(info, io.BytesIO(payload))
    return payloads


def test_extract_and_validate_frozen_splits(tmp_path):
    archive = tmp_path / "splits.tgz"
    _split_bundle(archive)
    split_dir = safe_extract_splits(archive, tmp_path / "out")
    report = validate_splits(split_dir)
    assert set(report) == {"cg_val_dev", "cgbench_test", "lvbench_dev", "lvbench_test"}
    assert all(row["questions"] == 1 and row["videos"] == 1 for row in report.values())


def test_zip_selected_extracts_only_requested_video(tmp_path):
    archive = tmp_path / "videos.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("nested/wanted.mp4", b"video")
        bundle.writestr("nested/other.mp4", b"other")
        bundle.writestr("README.txt", b"text")
    destination = tmp_path / "videos"
    assert _zip_selected(archive, {"wanted", "absent"}, destination) == {"wanted"}
    assert (destination / "wanted.mp4").read_bytes() == b"video"
    assert not (destination / "other.mp4").exists()


def test_manifest_keeps_frozen_order_and_omits_failed_rows(tmp_path):
    target = tmp_path / "manifest.csv"
    records = {
        "b": {"video_id": "b", "video_path": "/b.mp4", "subtitle_path": "", "asset_id": "b"},
        "a": {"video_id": "a", "video_path": "/a.mp4", "subtitle_path": "/a.srt", "asset_id": "a"},
    }
    write_manifest(target, ["a", "missing", "b"], records)
    lines = target.read_text().splitlines()
    assert lines[1].startswith("a,")
    assert lines[2].startswith("b,")
    assert len(lines) == 3
