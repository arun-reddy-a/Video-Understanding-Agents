"""Persist the frozen Video-MME long videos to a shared Drive directory."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
ANALYSIS_DIR = REPO_ROOT / "analysis" / "VL-temporal-boundary"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from download_selected_subset import ARCHIVE_COUNT, _download, _url


def read_selection(path: str | Path) -> dict[str, dict[str, str]]:
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or any(not row.get("video_id") or not row.get("videoID") for row in rows):
        raise ValueError("Manifest requires video_id and videoID columns")
    if len({row["video_id"] for row in rows}) != len(rows):
        raise ValueError("Manifest contains duplicate video_id values")
    return {row["videoID"]: row for row in rows}


def video_entries(archive: zipfile.ZipFile, wanted: set[str]) -> dict[str, zipfile.ZipInfo]:
    found = {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if path.suffix.lower() == ".mp4" and path.stem in wanted:
            found[path.stem] = item
    return found


def sha256_file(path: Path, chunk_size: int = 8 * 1024**2) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_manifest(path: Path, files: dict[str, dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["video_id", "videoID", "filename", "size_bytes", "sha256"]
        )
        writer.writeheader()
        writer.writerows(files[key] for key in sorted(files))
    temporary.replace(path)


def store_videos(selection_csv: str | Path, work_dir: str | Path,
                 destination: str | Path, delete_archives: bool = True) -> dict:
    records = read_selection(selection_csv)
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    output = Path(destination); output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "video_storage_progress.json"
    progress = {"completed": [], "failed": {}, "missing_from_archives": [], "files": {}}
    if checkpoint.is_file():
        progress.update(json.loads(checkpoint.read_text(encoding="utf-8")))

    completed = set(progress["completed"])
    remaining = set(records)
    for asset_id, row in records.items():
        video_id = row["video_id"]
        target = output / f"{video_id}.mp4"
        if video_id in completed and target.is_file() and target.stat().st_size > 0:
            remaining.discard(asset_id)

    for archive_number in range(1, ARCHIVE_COUNT + 1):
        if not remaining:
            break
        name = f"videos_chunked_{archive_number:02d}.zip"
        print(f"[{archive_number}/{ARCHIVE_COUNT}] {name}; {len(remaining)} videos remain", flush=True)
        archive_path = _download(_url(name), work / name)
        try:
            with zipfile.ZipFile(archive_path) as archive:
                entries = video_entries(archive, remaining)
                for asset_id in sorted(entries):
                    row = records[asset_id]; video_id = row["video_id"]
                    local = work / f"{asset_id}.mp4"
                    target = output / f"{video_id}.mp4"
                    try:
                        with archive.open(entries[asset_id]) as source, local.open("wb") as sink:
                            shutil.copyfileobj(source, sink, length=8 * 1024**2)
                        digest = sha256_file(local)
                        shutil.copy2(local, target)
                        if target.stat().st_size != local.stat().st_size:
                            raise IOError(f"Drive copy size mismatch for {video_id}")
                        progress["files"][video_id] = {
                            "video_id": video_id, "videoID": asset_id,
                            "filename": target.name, "size_bytes": target.stat().st_size,
                            "sha256": digest,
                        }
                        completed.add(video_id); progress["failed"].pop(video_id, None)
                        print(f"  [{len(completed)}/{len(records)}] {video_id}: {target.stat().st_size} bytes", flush=True)
                    except Exception as exc:
                        progress["failed"][video_id] = str(exc)
                        print(f"  FAILED {video_id}: {exc}", flush=True)
                    finally:
                        local.unlink(missing_ok=True)
                        remaining.discard(asset_id)
                        progress["completed"] = sorted(completed)
                        write_json(checkpoint, progress)
        finally:
            if delete_archives:
                archive_path.unlink(missing_ok=True)

    progress["missing_from_archives"] = sorted(remaining)
    progress["ready"] = (
        len(completed) == len(records) and not progress["failed"] and not remaining
        and len(progress["files"]) == len(records)
    )
    write_json(checkpoint, progress)
    write_manifest(output / "video_manifest.csv", progress["files"])
    write_json(output / "video_storage_summary.json", progress)
    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-csv", required=True)
    parser.add_argument("--work-dir", default="/content/idea3-video-storage-work")
    parser.add_argument("--destination", required=True)
    parser.add_argument("--keep-archives", action="store_true")
    args = parser.parse_args()
    result = store_videos(
        args.selection_csv, args.work_dir, args.destination,
        delete_archives=not args.keep_archives,
    )
    print(json.dumps({
        "ready": result["ready"], "completed": len(result["completed"]),
        "failed": result["failed"], "missing": result["missing_from_archives"],
    }, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
