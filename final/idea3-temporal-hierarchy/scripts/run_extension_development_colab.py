"""Run acquisition and both frozen development tree matrices on Colab."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/content/Video-Understanding-Agents")
    parser.add_argument("--split-archive", default="/content/splits_cg_lvbench.tgz")
    parser.add_argument("--work-root", default="/content/idea3_extension")
    parser.add_argument(
        "--drive-root",
        default="/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/cg_lvbench_extension",
    )
    args = parser.parse_args()
    repo, work, drive = Path(args.repo), Path(args.work_root), Path(args.drive_root)
    scripts = repo / "final" / "idea3-temporal-hierarchy" / "scripts"
    status_path = drive / "development_pipeline_status.json"
    status = {"started_unix": time.time(), "stage": "starting", "complete": False, "stages": []}
    atomic_json(status_path, status)

    commands = [
        ("install_dependencies", [
            sys.executable, "-m", "pip", "install", "-q", "-r",
            str(repo / "analysis" / "VL-temporal-boundary" / "requirements-colab.txt"), "yt-dlp",
        ]),
        ("acquire_assets", [
            sys.executable, str(scripts / "acquire_extension_assets.py"),
            "--split-archive", args.split_archive, "--work-root", str(work), "--drive-root", str(drive),
        ]),
        ("cg_val_dev_trees", [
            sys.executable, str(scripts / "extension_tree_matrix.py"),
            "--manifest", str(work / "manifests" / "cg_val_dev.csv"),
            "--work-dir", str(work / "tree_work" / "cg_val_dev"),
            "--radii", "1", "2", "3",
            "--output-root", str(drive / "trees" / "cg_val_dev"),
        ]),
        ("lvbench_dev_trees", [
            sys.executable, str(scripts / "extension_tree_matrix.py"),
            "--manifest", str(work / "manifests" / "lvbench_dev.csv"),
            "--work-dir", str(work / "tree_work" / "lvbench_dev"),
            "--radii", "1", "2", "3", "--video-only",
            "--output-root", str(drive / "trees" / "lvbench_dev"),
        ]),
    ]
    try:
        for name, command in commands:
            status["stage"] = name
            status["stages"].append({"name": name, "started_unix": time.time(), "command": command})
            atomic_json(status_path, status)
            subprocess.run(command, cwd=repo, check=True)
            status["stages"][-1]["finished_unix"] = time.time()
            status["stages"][-1]["complete"] = True
            atomic_json(status_path, status)
        status.update({"stage": "complete", "complete": True, "finished_unix": time.time()})
    except Exception as exc:
        status.update({
            "stage": "failed", "complete": False, "finished_unix": time.time(),
            "error": repr(exc), "traceback": traceback.format_exc(),
        })
        raise
    finally:
        atomic_json(status_path, status)


if __name__ == "__main__":
    main()
