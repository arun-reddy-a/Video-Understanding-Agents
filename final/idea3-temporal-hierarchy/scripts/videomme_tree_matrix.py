"""One-pass, resumable full Video-MME tree matrix for the tree handoff."""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_trees import audit_directory, write_csv
from stage_a_matrix import condition_name
from stream_videomme import (
    ARCHIVE_COUNT, VideoAsset, _download, _url, _video_entries,
    prepare_subtitles, read_selection,
)
from tree_pipeline import load_runtime
from windowed_tree import FinalTreeConfig, build_tree_from_embeddings, tree_output_path, write_tree, midterm


def matrix_configs(output_root: str | Path, work_dir: str | Path,
                   radii: tuple[int, ...]) -> list[FinalTreeConfig]:
    if not radii or any(radius < 1 for radius in radii):
        raise ValueError("radii must contain positive integers")
    radii = tuple(dict.fromkeys(radii))
    specs = [("adjacent_h0", mode, 0) for mode in ("video_only", "multimodal")]
    specs += [("windowed_h0", mode, radius)
              for mode in ("video_only", "multimodal") for radius in radii]
    return [FinalTreeConfig(
        dataset_dir=str(work_dir),
        output_dir=str(Path(output_root) / "conditions" / condition_name(method, mode, radius)),
        mode=mode, boundary_method=method, context_radius=radius, max_videos=None,
    ) for method, mode, radius in specs]


def _tree_exists(config: FinalTreeConfig, video_id: str, subtitle_available: bool) -> bool:
    effective = config if config.mode == "video_only" or subtitle_available else replace(config, mode="video_only")
    return tree_output_path(config.output_dir, effective, video_id).is_file()


def _encode_once(asset: VideoAsset, config: FinalTreeConfig, runtime, cache_dir: Path):
    _, duration, _ = midterm._video_metadata(asset.video_path)
    visual_times, visual_embeddings = midterm.encode_video_frames(
        asset.video_path, config.frame_interval, config.frame_batch_size,
        runtime.visual_processor, runtime.visual_model, runtime.device,
        cache_dir, config.visual_model,
    )
    if asset.subtitle_path is not None and asset.subtitle_path.is_file():
        text_times, text_embeddings, texts, cues = midterm.encode_subtitle_windows(
            asset.subtitle_path, config.subtitle_window, duration, runtime.text_model,
            config.text_batch_size, cache_dir, config.text_model,
        )
    else:
        text_times = np.empty(0, dtype=float)
        text_embeddings = np.empty((0, 1), dtype=np.float32)
        texts, cues = [], []
    return duration, visual_times, visual_embeddings, text_times, text_embeddings, texts, cues


def build_conditions_from_embeddings(asset: VideoAsset, configs: list[FinalTreeConfig], encoded) -> list[Path]:
    duration, visual_times, visual_embeddings, text_times, text_embeddings, texts, cues = encoded
    outputs = []
    subtitle_available = bool(len(text_times))
    for config in configs:
        effective = config if config.mode == "video_only" or subtitle_available else replace(config, mode="video_only")
        use_text = effective.mode == "multimodal"
        tree = build_tree_from_embeddings(
            asset.video_id, duration, visual_times, visual_embeddings,
            text_times if use_text else np.empty(0, dtype=float),
            text_embeddings if use_text else np.empty((0, 1), dtype=np.float32),
            texts if use_text else [], cues if use_text else [], effective,
        )
        tree["asset_id"] = asset.asset_id
        tree["subtitle_fallback"] = config.mode != effective.mode
        outputs.append(write_tree(tree, config.output_dir, effective))
    return outputs


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def audit_matrix(configs: list[FinalTreeConfig], output_root: str | Path) -> list[dict]:
    root = Path(output_root); summaries = []
    for config in configs:
        name = Path(config.output_dir).name
        tree_dir = Path(config.output_dir) / "trees" / config.boundary_method / config.mode
        rows = audit_directory(tree_dir)
        if config.mode == "multimodal":
            fallback_dir = Path(config.output_dir) / "trees" / config.boundary_method / "video_only"
            fallback_rows = audit_directory(fallback_dir)
            existing = {row["video_id"] for row in rows}
            rows.extend(row for row in fallback_rows if row["video_id"] not in existing)
        audit_csv = write_csv(rows, root / "analysis" / f"{name}_tree_audit.csv")
        summaries.append({
            "condition": name, "trees": len(rows),
            "valid": sum(bool(row["valid"]) for row in rows),
            "audit_csv": str(audit_csv), "tree_dir": str(tree_dir),
        })
    return summaries


def stream_tree_matrix(selection_csv: str | Path, work_dir: str | Path,
                       output_root: str | Path, radii: tuple[int, ...] = (1, 2, 3),
                       delete_archives: bool = True, delete_videos: bool = True,
                       continue_on_error: bool = True) -> dict:
    if 2 not in radii:
        raise ValueError("The full handoff radius sweep must include primary radius 2")
    records = read_selection(selection_csv)
    root = Path(work_dir); root.mkdir(parents=True, exist_ok=True)
    output = Path(output_root); output.mkdir(parents=True, exist_ok=True)
    configs = matrix_configs(output, root, radii)
    cache_dir = output / "cache"; cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "matrix_progress.json"
    progress = {"radii": list(dict.fromkeys(radii)), "completed": [], "failed": {},
                "missing_from_archives": [], "per_video_seconds": {}}
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous.get("radii") != progress["radii"]:
            raise ValueError("Existing checkpoint uses a different radius sweep")
        progress.update(previous)

    subtitle_assets = prepare_subtitles(records, root, delete_archive=delete_archives)
    runtime_config = replace(configs[0], mode="multimodal")
    runtime = load_runtime(runtime_config)
    completed = set(progress["completed"])
    remaining = {asset for asset, row in records.items() if row["video_id"] not in completed}

    for archive_number in range(1, ARCHIVE_COUNT + 1):
        if not remaining:
            break
        filename = f"videos_chunked_{archive_number:02d}.zip"
        archive_path = _download(_url(filename), root / filename)
        try:
            with zipfile.ZipFile(archive_path) as archive:
                entries = _video_entries(archive, remaining)
                for asset_id in sorted(entries):
                    row = records[asset_id]; video_id = row["video_id"]
                    subtitle = root / f"{asset_id}.srt" if asset_id in subtitle_assets else None
                    if all(_tree_exists(config, video_id, subtitle is not None) for config in configs):
                        completed.add(video_id); remaining.discard(asset_id)
                        progress["completed"] = sorted(completed); _write_json(checkpoint, progress)
                        print(f"[{len(completed)}/{len(records)}] {video_id}: already complete", flush=True)
                        continue
                    video = root / f"{asset_id}.mp4"; started = time.perf_counter()
                    try:
                        with archive.open(entries[asset_id]) as source, video.open("wb") as target:
                            shutil.copyfileobj(source, target, length=8 * 1024**2)
                        asset = VideoAsset(video_id, video, subtitle, asset_id)
                        encoded = _encode_once(asset, runtime_config, runtime, cache_dir)
                        build_conditions_from_embeddings(asset, configs, encoded)
                        completed.add(video_id); progress["failed"].pop(video_id, None)
                        progress["per_video_seconds"][video_id] = time.perf_counter() - started
                        print(
                            f"[{len(completed)}/{len(records)}] {video_id}: "
                            f"{progress['per_video_seconds'][video_id]:.1f}s",
                            flush=True,
                        )
                    except Exception as exc:
                        progress["failed"][video_id] = str(exc)
                        print(f"[{len(completed)}/{len(records)}] {video_id}: FAILED: {exc}", flush=True)
                        if not continue_on_error:
                            raise
                    finally:
                        if delete_videos:
                            video.unlink(missing_ok=True)
                        remaining.discard(asset_id)
                        progress["completed"] = sorted(completed); _write_json(checkpoint, progress)
        finally:
            if delete_archives:
                archive_path.unlink(missing_ok=True)

    progress["missing_from_archives"] = sorted(remaining)
    progress["conditions"] = audit_matrix(configs, output)
    expected = len(records)
    progress["ready"] = (
        len(completed) == expected and not progress["failed"] and not remaining
        and all(item["trees"] == expected and item["valid"] == expected for item in progress["conditions"])
    )
    _write_json(checkpoint, progress)
    _write_json(output / "tree_handoff_summary.json", progress)
    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-csv", required=True)
    parser.add_argument("--work-dir", default="/content/idea3-video-work")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--radii", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--keep-archives", action="store_true")
    parser.add_argument("--keep-videos", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    result = stream_tree_matrix(
        args.selection_csv, args.work_dir, args.output_root, tuple(args.radii),
        delete_archives=not args.keep_archives, delete_videos=not args.keep_videos,
        continue_on_error=not args.fail_fast,
    )
    print(json.dumps(result, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
