"""Resumable, stage-validated overnight CG-Bench/LVBench tree handoff."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def atomic(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def ready_summary(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8"))["ready"])
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/content/Video-Understanding-Agents")
    parser.add_argument("--split-archive", default="/content/splits_cg_lvbench.tgz")
    parser.add_argument("--work-root", default="/content/idea3_extension")
    parser.add_argument("--drive-root", default="/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension")
    args = parser.parse_args()
    repo, work, drive = Path(args.repo), Path(args.work_root), Path(args.drive_root)
    scripts = repo / "final/idea3-temporal-hierarchy/scripts"
    if not drive.is_dir():
        raise RuntimeError(f"Drive handoff root unavailable: {drive}")
    status_path = drive / "overnight_handoff_status.json"
    status = {"schema_version": 1, "started_unix": time.time(), "complete": False, "stages": []}

    def run(name: str, command: list[str], validator=None) -> None:
        if not drive.is_dir():
            raise RuntimeError(f"Drive disconnected before {name}")
        stage = {"name": name, "started_unix": time.time(), "skipped": False}
        status["stage"] = name; status["stages"].append(stage); atomic(status_path, status)
        if validator is not None and validator():
            stage.update({"skipped": True, "complete": True, "finished_unix": time.time()})
        else:
            subprocess.run(command, cwd=repo, check=True)
            if not drive.is_dir() or (validator is not None and not validator()):
                raise RuntimeError(f"Stage validation failed: {name}")
            stage.update({"complete": True, "finished_unix": time.time()})
        atomic(status_path, status)

    py = sys.executable
    run("install_dependencies", [py, "-m", "pip", "install", "-q", "-r", str(repo / "analysis/VL-temporal-boundary/requirements-colab.txt"), "yt-dlp"])
    acquisition = drive / "acquisition_summary.json"
    run("acquire_assets", [py, str(scripts / "acquire_extension_assets.py"), "--split-archive", args.split_archive, "--work-root", str(work), "--drive-root", str(drive)],
        lambda: acquisition.is_file() and json.loads(acquisition.read_text())["complete"] and all((work / "manifests" / f"{s}.csv").is_file() for s in ("cg_val_dev", "lvbench_dev", "cgbench_test", "lvbench_test")))
    for split, video_only in (("cg_val_dev", False), ("lvbench_dev", True)):
        output = drive / "trees" / split
        command = [py, str(scripts / "extension_tree_matrix.py"), "--manifest", str(work / "manifests" / f"{split}.csv"), "--work-dir", str(work / "tree_work" / split), "--radii", "1", "2", "3", "--output-root", str(output)]
        if video_only: command.append("--video-only")
        run(f"{split}_trees", command, lambda output=output: ready_summary(output / "tree_handoff_summary.json"))
    analysis = drive / "analysis" / "development_radius_analysis.json"
    run("development_analysis_and_freeze", [py, str(scripts / "analyze_extension_development.py"), "--cg-root", str(drive / "trees/cg_val_dev"), "--lv-root", str(drive / "trees/lvbench_dev"), "--cg-split", str(drive / "splits/cg_val_dev.jsonl"), "--lv-split", str(drive / "splits/lvbench_dev.jsonl"), "--output", str(analysis), "--frozen-radius", "2"], lambda: analysis.is_file() and json.loads(analysis.read_text())["frozen_radius"] == 2)
    for split, video_only in (("cgbench_test", False), ("lvbench_test", True)):
        output = drive / "trees" / split
        command = [py, str(scripts / "extension_tree_matrix.py"), "--manifest", str(work / "manifests" / f"{split}.csv"), "--work-dir", str(work / "tree_work" / split), "--radii", "2", "--output-root", str(output)]
        if video_only: command.append("--video-only")
        run(f"{split}_trees", command, lambda output=output: ready_summary(output / "tree_handoff_summary.json"))
    status.update({"stage": "complete", "complete": True, "finished_unix": time.time()}); atomic(status_path, status)


if __name__ == "__main__":
    main()
