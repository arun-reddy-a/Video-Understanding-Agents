"""Run the frozen LVBench test tree matrix from already-stored Drive videos."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


DRIVE_ROOT = Path("/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension")
LOCAL_ROOT = Path("/content/idea3_lvbench_from_drive")


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    repo = Path("/content/Video-Understanding-Agents")
    source_manifest = DRIVE_ROOT / "manifests/lvbench_test.csv"
    source_videos = DRIVE_ROOT / "assets/lvbench/videos"
    destination = DRIVE_ROOT / "trees/lvbench_test"
    local_videos = LOCAL_ROOT / "videos"
    local_manifest = LOCAL_ROOT / "lvbench_test.csv"
    status_paths = (LOCAL_ROOT / "drive_reuse_status.json", DRIVE_ROOT / "lvbench_colab_status.json")
    status = {"schema_version": 1, "started_unix": time.time(), "complete": False, "stage": "validate"}

    def save() -> None:
        for path in status_paths:
            atomic(path, status)

    try:
        if not source_manifest.is_file() or not source_videos.is_dir():
            raise RuntimeError("Mounted Drive LVBench assets are unavailable")
        with source_manifest.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 24:
            raise RuntimeError(f"Expected 24 frozen LVBench rows, found {len(rows)}")
        local_videos.mkdir(parents=True, exist_ok=True)
        status.update({"stage": "copy_from_drive", "expected_videos": len(rows), "copied": 0})
        save()
        rewritten = []
        for row in rows:
            video_id = row["video_id"]
            source = source_videos / f"{video_id}.mp4"
            target = local_videos / source.name
            if not source.is_file():
                raise RuntimeError(f"Missing Drive video: {source}")
            if not target.is_file() or target.stat().st_size != source.stat().st_size:
                shutil.copy2(source, target)
            rewritten.append({
                "video_id": video_id,
                "video_path": str(target),
                "subtitle_path": "",
                "asset_id": row.get("asset_id") or video_id,
            })
            status["copied"] += 1
            save()
        with local_manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=("video_id", "video_path", "subtitle_path", "asset_id"))
            writer.writeheader()
            writer.writerows(rewritten)
        status["stage"] = "generate_trees"
        save()
        subprocess.run(
            [
                sys.executable,
                str(repo / "final/idea3-temporal-hierarchy/scripts/extension_tree_matrix.py"),
                "--manifest",
                str(local_manifest),
                "--work-dir",
                str(LOCAL_ROOT / "tree_work"),
                "--radii",
                "2",
                "--output-root",
                str(destination),
                "--video-only",
            ],
            cwd=repo,
            check=True,
        )
        summary = json.loads((destination / "tree_handoff_summary.json").read_text(encoding="utf-8"))
        if not summary.get("ready"):
            raise RuntimeError("LVBench tree summary is not ready")
        status.update({"stage": "complete", "complete": True, "finished_unix": time.time()})
        save()
    except Exception as exc:
        status.update({"complete": False, "failed_unix": time.time(), "error": repr(exc)})
        save()
        raise


if __name__ == "__main__":
    main()
