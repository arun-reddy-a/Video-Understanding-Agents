"""Run one frozen extension split in ephemeral Colab storage.

The result directory is archived at completion so the Colab CLI can download it
and synchronize it to the durable handoff location outside the runtime.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path


def atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def ready(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text(encoding="utf-8"))["ready"])
    except (FileNotFoundError, KeyError, json.JSONDecodeError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="/content/Video-Understanding-Agents")
    parser.add_argument("--split-archive", default="/content/splits_cg_lvbench.tgz")
    parser.add_argument("--split", choices=("cgbench_test", "lvbench_test"), required=True)
    parser.add_argument("--work-root", default="/content/idea3_extension_work")
    parser.add_argument("--output-root", default="/content/idea3_extension_results")
    parser.add_argument("--archive", default="/content/idea3_extension_results.tgz")
    args = parser.parse_args()

    repo = Path(args.repo)
    work = Path(args.work_root)
    output = Path(args.output_root)
    scripts = repo / "final/idea3-temporal-hierarchy/scripts"
    status_path = output / "colab_split_status.json"
    status = {
        "schema_version": 1,
        "split": args.split,
        "started_unix": time.time(),
        "complete": False,
        "stages": [],
    }

    def run(name: str, command: list[str], validator=None) -> None:
        stage = {"name": name, "started_unix": time.time(), "skipped": False}
        status["stage"] = name
        status["stages"].append(stage)
        atomic(status_path, status)
        if validator is not None and validator():
            stage.update({"skipped": True, "complete": True, "finished_unix": time.time()})
        else:
            subprocess.run(command, cwd=repo, check=True)
            if validator is not None and not validator():
                raise RuntimeError(f"Stage validation failed: {name}")
            stage.update({"complete": True, "finished_unix": time.time()})
        atomic(status_path, status)

    py = sys.executable
    try:
        run(
            "install_dependencies",
            [py, "-m", "pip", "install", "-q", "-r", str(repo / "analysis/VL-temporal-boundary/requirements-colab.txt"), "yt-dlp"],
        )
        acquisition = output / "acquisition_summary.json"
        run(
            "acquire_assets",
            [
                py,
                str(scripts / "acquire_extension_assets.py"),
                "--split-archive",
                args.split_archive,
                "--work-root",
                str(work),
                "--drive-root",
                str(output),
                "--splits",
                args.split,
            ],
            lambda: acquisition.is_file()
            and json.loads(acquisition.read_text(encoding="utf-8"))["complete"]
            and (work / "manifests" / f"{args.split}.csv").is_file(),
        )
        destination = output / "trees" / args.split
        command = [
            py,
            str(scripts / "extension_tree_matrix.py"),
            "--manifest",
            str(work / "manifests" / f"{args.split}.csv"),
            "--work-dir",
            str(work / "tree_work" / args.split),
            "--radii",
            "2",
            "--output-root",
            str(destination),
        ]
        if args.split == "lvbench_test":
            command.append("--video-only")
        run("generate_trees", command, lambda: ready(destination / "tree_handoff_summary.json"))
        status.update({"stage": "complete", "complete": True, "finished_unix": time.time()})
        atomic(status_path, status)
    except Exception as exc:
        status.update({"complete": False, "failed_unix": time.time(), "error": repr(exc)})
        atomic(status_path, status)
        raise
    finally:
        archive = Path(args.archive)
        archive.unlink(missing_ok=True)
        with tarfile.open(archive, "w:gz") as bundle:
            bundle.add(output, arcname=output.name)


if __name__ == "__main__":
    main()
