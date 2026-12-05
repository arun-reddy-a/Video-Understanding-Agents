"""Finish the frozen CG-Bench/LVBench test-tree handoff on Compute Engine."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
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
    parser.add_argument("--repo", default="/workspace/Video-Understanding-Agents")
    parser.add_argument("--split-archive", default="/workspace/splits_cg_lvbench.tgz")
    parser.add_argument("--work-root", default="/workspace/idea3_extension_work")
    parser.add_argument("--output-root", default="/workspace/idea3_extension_results")
    parser.add_argument("--gcs-uri", required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("cgbench_test", "lvbench_test"),
        default=("cgbench_test", "lvbench_test"),
        help="Dataset splits to process on this worker.",
    )
    args = parser.parse_args()
    repo, work, output = Path(args.repo), Path(args.work_root), Path(args.output_root)
    scripts = repo / "final/idea3-temporal-hierarchy/scripts"
    status_path = output / "gce_handoff_status.json"
    status = {"schema_version": 1, "started_unix": time.time(), "complete": False, "stages": []}

    def sync() -> None:
        subprocess.run(
            ["gcloud", "storage", "rsync", "--recursive", str(output), args.gcs_uri],
            check=True,
        )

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
        sync()

    py = sys.executable
    try:
        run("install_dependencies", [py, "-m", "pip", "install", "-q", "-r", str(repo / "analysis/VL-temporal-boundary/requirements-colab.txt"), "yt-dlp"])
        # DLVM images can ship a torchaudio wheel that is ABI-incompatible with
        # their newer torch build. The tree pipeline is intentionally non-audio;
        # removing this optional package prevents Transformers from importing it.
        run(
            "remove_incompatible_optional_audio",
            ["sudo", py, "-m", "pip", "uninstall", "-y", "--break-system-packages", "torchaudio"],
        )
        acquisition = output / "acquisition_summary.json"
        run(
            "acquire_test_assets",
            [py, str(scripts / "acquire_extension_assets.py"), "--split-archive", args.split_archive,
             "--work-root", str(work), "--drive-root", str(output),
             "--splits", "cgbench_test", "lvbench_test"],
            lambda: acquisition.is_file() and json.loads(acquisition.read_text())["complete"],
        )
        split_modes = {"cgbench_test": False, "lvbench_test": True}
        for split in args.splits:
            video_only = split_modes[split]
            destination = output / "trees" / split
            command = [py, str(scripts / "extension_tree_matrix.py"),
                       "--manifest", str(work / "manifests" / f"{split}.csv"),
                       "--work-dir", str(work / "tree_work" / split),
                       "--radii", "2", "--output-root", str(destination)]
            if video_only:
                command.append("--video-only")
            run(f"{split}_trees", command, lambda destination=destination: ready(destination / "tree_handoff_summary.json"))
        status.update({"stage": "complete", "complete": True, "finished_unix": time.time()})
        atomic(status_path, status)
        sync()
    except Exception as exc:
        status.update({"complete": False, "failed_unix": time.time(), "error": repr(exc)})
        atomic(status_path, status)
        sync()
        raise


if __name__ == "__main__":
    main()
