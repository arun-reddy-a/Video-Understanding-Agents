"""Non-interactive Colab launcher for the frozen Video-MME video store."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BRANCH = "VL-temporal-boundries"
REPO_URL = "https://github.com/arun-reddy-a/Video-Understanding-Agents.git"
REPO = Path("/content/Video-Understanding-Agents")
DRIVE_ROOT = Path("/content/drive/MyDrive")
DESTINATION = DRIVE_ROOT / "MMML/video understanding/idea3_final_tree_results/primary_videomme/videos"
WORK_DIR = Path("/content/idea3-video-storage-work")


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def main() -> None:
    if not DRIVE_ROOT.is_dir():
        raise RuntimeError("Google Drive is not mounted at /content/drive/MyDrive")
    if not REPO.is_dir():
        run("git", "clone", "--branch", BRANCH, "--single-branch", REPO_URL, str(REPO))
    else:
        run("git", "-C", str(REPO), "fetch", "origin", BRANCH)
        run("git", "-C", str(REPO), "checkout", BRANCH)
        run("git", "-C", str(REPO), "pull", "--ff-only", "origin", BRANCH)

    idea = REPO / "final/idea3-temporal-hierarchy"
    run(
        sys.executable,
        str(idea / "scripts/store_videomme_videos.py"),
        "--selection-csv", str(idea / "manifests/videomme_long_300.csv"),
        "--work-dir", str(WORK_DIR),
        "--destination", str(DESTINATION),
    )


if __name__ == "__main__":
    main()
