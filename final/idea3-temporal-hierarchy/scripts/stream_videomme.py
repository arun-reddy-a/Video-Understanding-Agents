"""Stream selected Video-MME archives through final Idea 3 tree generation.

Only one official video ZIP is retained at a time. Selected MP4s are extracted
and processed one-by-one, then removed after their tree and embedding cache have
been persisted. A progress JSON makes interrupted Colab runs resumable.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import zipfile
from dataclasses import asdict
from pathlib import Path, PurePosixPath

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
ANALYSIS_DIR = REPO_ROOT / "analysis" / "VL-temporal-boundary"
for directory in (SCRIPT_DIR, ANALYSIS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from download_selected_subset import ARCHIVE_COUNT, _download, _extract_selected, _url
from tree_pipeline import VideoAsset, load_runtime, process_video
from windowed_tree import FinalTreeConfig, tree_output_path


def read_selection(path: str | Path) -> dict[str, dict[str, str]]:
    """Return official asset IDs mapped to their selection metadata."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        records = {row["videoID"]: row for row in csv.DictReader(handle)}
    if not records:
        raise ValueError("Selection manifest is empty")
    if any(not row.get("video_id") for row in records.values()):
        raise ValueError("Selection manifest requires video_id and videoID columns")
    return records


def _write_progress(path: Path, progress: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    temporary.replace(path)


def progress_path(output_dir: str | Path, config: FinalTreeConfig) -> Path:
    """Return a condition-specific checkpoint so sweeps cannot skip each other."""
    radius = config.context_radius if config.boundary_method == "windowed_h0" else 0
    name = f"stream_progress_{config.boundary_method}_{config.mode}_r{radius}.json"
    return Path(output_dir) / name


def _is_complete(config: FinalTreeConfig, video_id: str) -> bool:
    expected = tree_output_path(config.output_dir, config, video_id)
    fallback = tree_output_path(
        config.output_dir,
        FinalTreeConfig(**{**asdict(config), "mode": "video_only"}),
        video_id,
    )
    return expected.is_file() or fallback.is_file()


def prepare_subtitles(
    records: dict[str, dict[str, str]],
    work_dir: str | Path,
    delete_archive: bool = True,
) -> set[str]:
    """Extract available official subtitles; missing tracks remain valid fallbacks."""
    root = Path(work_dir); root.mkdir(parents=True, exist_ok=True)
    wanted = {asset_id for asset_id in records if not (root / f"{asset_id}.srt").is_file()}
    if wanted:
        archive = _download(_url("subtitle.zip"), root / "subtitle.zip")
        _extract_selected(archive, wanted, root, ".srt")
        if delete_archive:
            archive.unlink(missing_ok=True)
    return {asset_id for asset_id in records if (root / f"{asset_id}.srt").is_file()}


def _video_entries(archive: zipfile.ZipFile, wanted: set[str]) -> dict[str, zipfile.ZipInfo]:
    entries: dict[str, zipfile.ZipInfo] = {}
    for item in archive.infolist():
        path = PurePosixPath(item.filename)
        if path.suffix.lower() == ".mp4" and path.stem in wanted:
            entries[path.stem] = item
    return entries


def stream_selected_videos(
    selection_csv: str | Path,
    work_dir: str | Path,
    config: FinalTreeConfig,
    *,
    delete_archives: bool = True,
    delete_videos: bool = True,
    continue_on_error: bool = True,
) -> dict:
    """Download, process, and remove selected Video-MME videos sequentially."""
    config.validate()
    records = read_selection(selection_csv)
    root = Path(work_dir); root.mkdir(parents=True, exist_ok=True)
    checkpoint = progress_path(config.output_dir, config)
    progress = {
        "config": asdict(config),
        "selection_csv": str(selection_csv),
        "completed": [],
        "failed": {},
        "missing_from_archives": [],
    }
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        progress["completed"] = list(previous.get("completed", []))
        progress["failed"] = dict(previous.get("failed", {}))

    subtitle_assets = prepare_subtitles(records, root, delete_archive=delete_archives)
    runtime = load_runtime(config)
    completed = set(progress["completed"])
    remaining = {
        asset_id for asset_id, record in records.items()
        if record["video_id"] not in completed and not _is_complete(config, record["video_id"])
    }

    for archive_number in range(1, ARCHIVE_COUNT + 1):
        if not remaining:
            break
        filename = f"videos_chunked_{archive_number:02d}.zip"
        print(f"[{archive_number}/{ARCHIVE_COUNT}] {filename}; {len(remaining)} videos remain")
        archive_path = _download(_url(filename), root / filename)
        try:
            with zipfile.ZipFile(archive_path) as archive:
                entries = _video_entries(archive, remaining)
                for asset_id in sorted(entries):
                    record = records[asset_id]
                    video_path = root / f"{asset_id}.mp4"
                    subtitle_path = root / f"{asset_id}.srt" if asset_id in subtitle_assets else None
                    try:
                        with archive.open(entries[asset_id]) as source, video_path.open("wb") as target:
                            shutil.copyfileobj(source, target, length=8 * 1024**2)
                        output = process_video(
                            VideoAsset(record["video_id"], video_path, subtitle_path, asset_id),
                            config,
                            runtime,
                        )
                        print(f"  completed {record['video_id']} -> {output}")
                        completed.add(record["video_id"])
                        progress["failed"].pop(record["video_id"], None)
                    except Exception as exc:
                        progress["failed"][record["video_id"]] = str(exc)
                        print(f"  FAILED {record['video_id']}: {exc}")
                        if not continue_on_error:
                            raise
                    finally:
                        if delete_videos:
                            video_path.unlink(missing_ok=True)
                        progress["completed"] = sorted(completed)
                        _write_progress(checkpoint, progress)
                    remaining.discard(asset_id)
        finally:
            if delete_archives:
                archive_path.unlink(missing_ok=True)

    progress["completed"] = sorted(completed)
    progress["missing_from_archives"] = sorted(remaining)
    _write_progress(checkpoint, progress)
    if remaining:
        raise RuntimeError(f"Selected assets were not found in official archives: {sorted(remaining)}")
    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-csv", required=True)
    parser.add_argument("--work-dir", default="/content/idea3-video-work")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=("multimodal", "video_only"), default="multimodal")
    parser.add_argument("--boundary-method", choices=("adjacent_h0", "windowed_h0"), default="windowed_h0")
    parser.add_argument("--context-radius", type=int, default=2)
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--keep-videos", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    config = FinalTreeConfig(
        str(args.work_dir),
        str(args.output_dir),
        mode=args.mode,
        boundary_method=args.boundary_method,
        context_radius=args.context_radius,
        max_videos=None,
    )
    result = stream_selected_videos(
        args.selection_csv,
        args.work_dir,
        config,
        delete_archives=not args.keep_archives,
        delete_videos=not args.keep_videos,
        continue_on_error=not args.fail_fast,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

