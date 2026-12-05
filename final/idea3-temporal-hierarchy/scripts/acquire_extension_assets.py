"""Acquire the frozen CG-Bench/LVBench extension assets reproducibly.

The input archive is the team-provided ``splits_cg_lvbench.tgz``.  CG-Bench
videos and subtitles come from the compact academic mirror when available;
missing mirror videos fall back to their public source ID.  LVBench videos are
extracted from the lmms-eval archive release.  Every requested ID is recorded
as present or failed, and completed assets are copied to the durable Drive
handoff folder while remaining staged in ``/content`` for tree construction.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_tree

CG_REPO = "shuzhig/cgbench"
MINERVA_REPO = "haonan3/MINERVA"
LV_REPO = "lmms-eval/LVBench"
LV_CHUNKS = tuple(f"video_chunks/videos_chunk_{number:03d}.zip" for number in range(1, 15))
SPLIT_FILES = ("cg_val_dev", "cgbench_test", "lvbench_dev", "lvbench_test")


def sha256(path: Path, block_size: int = 8 * 1024**2) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()


def safe_extract_splits(archive: Path, destination: Path) -> Path:
    """Extract only regular split files, rejecting traversal paths."""
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        for member in bundle.getmembers():
            if not member.isfile() or Path(member.name).name.startswith("._"):
                continue
            parts = Path(member.name).parts
            if not parts or parts[0] != "splits" or ".." in parts:
                raise ValueError(f"Unsafe archive member: {member.name}")
            source = bundle.extractfile(member)
            if source is None:
                continue
            target = destination.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as output:
                shutil.copyfileobj(source, output)
    return destination / "splits"


def validate_splits(split_dir: Path) -> dict[str, dict]:
    manifest = json.loads((split_dir / "manifest.json").read_text(encoding="utf-8"))
    report: dict[str, dict] = {}
    for name in SPLIT_FILES:
        path = split_dir / f"{name}.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        actual = sha256(path)
        expected = manifest[name]["sha256"]
        if actual != expected:
            raise ValueError(f"Checksum mismatch for {path}: {actual} != {expected}")
        report[name] = {
            "sha256": actual,
            "questions": len(rows),
            "videos": len({str(row["video"]) for row in rows}),
        }
    return report


def split_ids(split_dir: Path, name: str) -> list[str]:
    rows = [json.loads(line) for line in (split_dir / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return sorted({str(row["video"]) for row in rows})


def repo_maps() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    videos: dict[str, str] = {}
    subtitles: dict[str, str] = {}
    for item in list_repo_tree(CG_REPO, repo_type="dataset", recursive=True):
        path = getattr(item, "path", "")
        suffix = Path(path).suffix.lower()
        if path.startswith("videos_3fps_480_noaudio/") and suffix in {".mp4", ".mkv", ".webm"}:
            videos[Path(path).stem] = path
        elif path.startswith("subtitles/") and suffix in {".srt", ".vtt"}:
            subtitles[Path(path).stem] = path
    minerva: dict[str, str] = {}
    for item in list_repo_tree(MINERVA_REPO, repo_type="dataset", path_in_repo="video"):
        path = getattr(item, "path", "")
        if Path(path).suffix.lower() not in {".mp4", ".mkv", ".webm"}:
            continue
        video_id = Path(path).stem
        # Prefer MP4 when MINERVA contains multiple containers for one ID.
        if video_id not in minerva or Path(path).suffix.lower() == ".mp4":
            minerva[video_id] = path
    return videos, subtitles, minerva


def _copy_durable(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == source.stat().st_size:
        return
    temporary = target.with_suffix(target.suffix + ".part")
    try:
        os.link(source, temporary)
    except OSError:  # Drive/FUSE and cross-filesystem destinations cannot hard-link.
        shutil.copy2(source, temporary)
    temporary.replace(target)


def _download_cg_source(video_id: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    template = str(target.with_suffix(".%(ext)s"))
    command = [
        sys.executable, "-m", "yt_dlp", "--no-playlist", "--retries", "10", "--fragment-retries", "10",
        "--concurrent-fragments", "4", "--no-part", "--remux-video", "mp4",
        "-f", "bestvideo[height<=480][ext=mp4]/bestvideo[height<=480]/best[height<=480]/best",
        "-o", template, f"https://www.youtube.com/watch?v={video_id}",
    ]
    subprocess.run(command, check=True)
    candidates = sorted(target.parent.glob(f"{video_id}.*"))
    if target not in candidates:
        candidate = next((path for path in candidates if path.suffix.lower() in {".mp4", ".mkv", ".webm"}), None)
        if candidate is None:
            raise FileNotFoundError(f"yt-dlp produced no video for {video_id}")
        candidate.replace(target)


def acquire_cg(ids: list[str], local_root: Path, drive_root: Path) -> tuple[dict, list[dict]]:
    video_map, subtitle_map, minerva_map = repo_maps()
    failures: list[dict] = []
    records: dict[str, dict] = {}
    for number, video_id in enumerate(ids, 1):
        source_path = video_map.get(video_id) or minerva_map.get(video_id)
        suffix = Path(source_path).suffix.lower() if source_path else ".mp4"
        video = local_root / "videos" / f"{video_id}{suffix}"
        subtitle = local_root / "subtitles" / f"{video_id}.srt"
        durable_video = drive_root / "videos" / video.name
        durable_subtitle = drive_root / "subtitles" / subtitle.name
        try:
            if not video.is_file():
                if durable_video.is_file():
                    video.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(durable_video, video)
                elif source_path:
                    source_repo = CG_REPO if video_id in video_map else MINERVA_REPO
                    downloaded = Path(hf_hub_download(source_repo, source_path, repo_type="dataset"))
                    video.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(downloaded, video)
                else:
                    _download_cg_source(video_id, video)
            if video.stat().st_size <= 0:
                raise ValueError("empty video")
            _copy_durable(video, durable_video)

            subtitle_path = ""
            if video_id in subtitle_map:
                if not subtitle.is_file():
                    if durable_subtitle.is_file():
                        subtitle.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(durable_subtitle, subtitle)
                    else:
                        downloaded = Path(hf_hub_download(CG_REPO, subtitle_map[video_id], repo_type="dataset"))
                        subtitle.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(downloaded, subtitle)
                _copy_durable(subtitle, durable_subtitle)
                subtitle_path = str(subtitle)
            records[video_id] = {
                "video_id": video_id, "video_path": str(video),
                "subtitle_path": subtitle_path, "asset_id": video_id,
                "video_bytes": video.stat().st_size,
                "video_sha256": sha256(video),
                "source": (
                    "cg_mirror" if video_id in video_map else
                    "haonan3/MINERVA" if video_id in minerva_map else
                    "public_source_fallback"
                ),
            }
            print(f"[CG {number}/{len(ids)}] {video_id}: ready", flush=True)
        except Exception as exc:  # preserve a complete failure ledger
            failures.append({"dataset": "cgbench", "video_id": video_id, "error": repr(exc)})
            print(f"[CG {number}/{len(ids)}] {video_id}: FAILED {exc}", flush=True)
    return records, failures


def _zip_selected(archive: Path, wanted: set[str], destination: Path) -> set[str]:
    extracted: set[str] = set()
    with zipfile.ZipFile(archive) as bundle:
        by_id = {
            Path(info.filename).stem: info for info in bundle.infolist()
            if not info.is_dir() and Path(info.filename).suffix.lower() in {".mp4", ".mkv", ".webm"}
        }
        for video_id in sorted(wanted & set(by_id)):
            info = by_id[video_id]
            target = destination / f"{video_id}.mp4"
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(info) as source, target.with_suffix(".mp4.part").open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024**2)
            target.with_suffix(".mp4.part").replace(target)
            extracted.add(video_id)
    return extracted


def acquire_lv(ids: list[str], local_root: Path, drive_root: Path, cache_dir: Path) -> tuple[dict, list[dict]]:
    wanted = set(ids)
    videos = local_root / "videos"; videos.mkdir(parents=True, exist_ok=True)
    durable = drive_root / "videos"; durable.mkdir(parents=True, exist_ok=True)
    for video_id in list(wanted):
        local = videos / f"{video_id}.mp4"
        saved = durable / local.name
        if local.is_file():
            wanted.remove(video_id)
        elif saved.is_file():
            shutil.copy2(saved, local); wanted.remove(video_id)
    for number, filename in enumerate(LV_CHUNKS, 1):
        if not wanted:
            break
        archive = Path(hf_hub_download(LV_REPO, filename, repo_type="dataset", cache_dir=cache_dir))
        found = _zip_selected(archive, wanted, videos)
        for video_id in found:
            _copy_durable(videos / f"{video_id}.mp4", durable / f"{video_id}.mp4")
        wanted -= found
        print(f"[LV chunk {number}/{len(LV_CHUNKS)}] extracted={len(found)} remaining={len(wanted)}", flush=True)

    records: dict[str, dict] = {}
    failures: list[dict] = []
    for number, video_id in enumerate(ids, 1):
        video = videos / f"{video_id}.mp4"
        if not video.is_file() or video.stat().st_size <= 0:
            failures.append({"dataset": "lvbench", "video_id": video_id, "error": "not found in official archive release"})
            continue
        records[video_id] = {
            "video_id": video_id, "video_path": str(video), "subtitle_path": "",
            "asset_id": video_id, "video_bytes": video.stat().st_size,
            "video_sha256": sha256(video), "source": "lmms-eval/LVBench",
        }
        print(f"[LV {number}/{len(ids)}] {video_id}: ready", flush=True)
    return records, failures


def write_manifest(path: Path, ids: list[str], records: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["video_id", "video_path", "subtitle_path", "asset_id"])
        writer.writeheader()
        for video_id in ids:
            if video_id in records:
                writer.writerow({key: records[video_id][key] for key in writer.fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-archive", required=True)
    parser.add_argument("--work-root", default="/content/idea3_extension")
    parser.add_argument("--drive-root", required=True)
    parser.add_argument(
        "--splits", nargs="+", choices=SPLIT_FILES, default=list(SPLIT_FILES),
        help="Acquire only these frozen splits (all splits by default).",
    )
    args = parser.parse_args()

    started = time.time()
    work = Path(args.work_root); drive = Path(args.drive_root)
    split_dir = safe_extract_splits(Path(args.split_archive), work / "split_bundle")
    validation = validate_splits(split_dir)
    selections = {name: split_ids(split_dir, name) for name in args.splits}
    cg_ids = sorted({video_id for name, ids in selections.items() if name.startswith("cg") for video_id in ids})
    lv_ids = sorted({video_id for name, ids in selections.items() if name.startswith("lv") for video_id in ids})

    cg_records, failures = acquire_cg(cg_ids, work / "assets" / "cgbench", drive / "assets" / "cgbench")
    lv_records, lv_failures = acquire_lv(
        lv_ids, work / "assets" / "lvbench", drive / "assets" / "lvbench", work / "hf_cache_lv",
    )
    failures.extend(lv_failures)
    records = {"cgbench": cg_records, "lvbench": lv_records}
    for split, ids in selections.items():
        dataset = "cgbench" if split.startswith("cg") else "lvbench"
        write_manifest(work / "manifests" / f"{split}.csv", ids, records[dataset])
        write_manifest(drive / "manifests" / f"{split}.csv", ids, records[dataset])
    for source in split_dir.glob("*"):
        if source.is_file():
            _copy_durable(source, drive / "splits" / source.name)

    summary = {
        "schema_version": 1, "split_validation": validation,
        "requested": {"cgbench": len(cg_ids), "lvbench": len(lv_ids)},
        "ready": {"cgbench": len(cg_records), "lvbench": len(lv_records)},
        "subtitle_videos": sum(bool(row["subtitle_path"]) for row in cg_records.values()),
        "failures": failures, "complete": not failures and len(cg_records) == len(cg_ids) and len(lv_records) == len(lv_ids),
        "elapsed_seconds": time.time() - started,
        "records": records,
    }
    for target in (work / "acquisition_summary.json", drive / "acquisition_summary.json"):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "records"}, indent=2))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
