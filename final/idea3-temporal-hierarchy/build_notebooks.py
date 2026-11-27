"""Generate the checked-in Colab notebooks from small, reviewable cell lists."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"


def markdown(text: str) -> dict:
    source = text.strip()
    return {"cell_type": "markdown", "id": _cell_id(source), "metadata": {},
            "source": source.splitlines(True)}


def code(text: str) -> dict:
    source = text.strip()
    return {
        "cell_type": "code", "id": _cell_id(source), "execution_count": None,
        "metadata": {}, "outputs": [], "source": source.splitlines(True),
    }


def _cell_id(source: str) -> str:
    return hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "A100"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python", "version": "3.x"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


SETUP = r'''
from pathlib import Path
import os

BRANCH = "VL-temporal-boundries"
REPO_URL = "https://github.com/arun-reddy-a/Video-Understanding-Agents.git"
REPO = Path("/content/Video-Understanding-Agents")

if not REPO.exists():
    !git clone --branch {BRANCH} --single-branch {REPO_URL} {REPO}
else:
    %cd {REPO}
    !git fetch origin {BRANCH}
    !git checkout {BRANCH}
    !git pull --ff-only origin {BRANCH}

%cd {REPO}
!pip install -q -r analysis/VL-temporal-boundary/requirements-colab.txt pytest
'''


def build_smoke() -> dict:
    return notebook([
        markdown(r'''
# Idea 3 final - 01 local logic smoke test

Run this notebook first. It installs the branch and runs only CPU-friendly unit
tests. It does not download videos or model weights beyond Python dependencies.

Expected result: every test passes. Do not start the expensive indexing notebook
until this notebook is green.
'''),
        code(SETUP),
        code(r'''
!python -m pytest -q final/idea3-temporal-hierarchy/tests baseline/VL-temporal-boundary/tests
'''),
        markdown(r'''
## Stop/checkpoint

If the tests pass, continue to notebook `02_stream_tree_indexing.ipynb`. If they
fail, save the full traceback and stop; do not spend GPU time on indexing.
'''),
    ])


def build_indexing() -> dict:
    return notebook([
        markdown(r'''
# Idea 3 final - 02 streaming tree indexing

**Owner: Sanay.** Run this after notebook 01 passes.

This notebook downloads one official Video-MME archive at a time, extracts only
the selected videos, processes one video at a time, saves trees and embedding
caches to Google Drive, deletes the MP4, and deletes the archive. The progress
file allows a later Colab session to resume.

Start with `LIMIT = 1`. Audit that result in notebook 03. Then return here and
raise the limit. A full run can take many GPU hours.
'''),
        code(SETUP),
        code(r'''
from google.colab import drive
drive.mount("/content/drive")
'''),
        markdown(r'''
## Configuration

- Keep `LIMIT = 1` for the first run.
- `windowed_h0` is the new method. Use `adjacent_h0` only for the frozen midterm
  comparison on the same selection.
- Radius 2 is a starting development setting, not a test-set choice.
- Outputs and caches persist in Drive. Large videos remain in `/content` and are
  deleted after each successful or failed attempt.
'''),
        code(r'''
import csv
import sys
from pathlib import Path

REPO = Path("/content/Video-Understanding-Agents")
IDEA_DIR = REPO / "final" / "idea3-temporal-hierarchy"
sys.path.insert(0, str(IDEA_DIR / "scripts"))

SOURCE_SELECTION = REPO / "analysis/VL-temporal-boundary/manifests/long_stratified_24.csv"
ACTIVE_SELECTION = Path("/content/idea3_active_selection.csv")
LIMIT = 1  # Change to 24 only after the one-video run passes notebook 03.

OUTPUT_DIR = Path("/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results")
WORK_DIR = Path("/content/idea3-video-work")
BOUNDARY_METHOD = "windowed_h0"  # or "adjacent_h0" for the midterm comparison
CONTEXT_RADIUS = 2
MODE = "multimodal"

with SOURCE_SELECTION.open(newline="", encoding="utf-8-sig") as source:
    rows = list(csv.DictReader(source))[:LIMIT]
with ACTIVE_SELECTION.open("w", newline="", encoding="utf-8") as target:
    writer = csv.DictWriter(target, fieldnames=rows[0].keys())
    writer.writeheader(); writer.writerows(rows)
print(f"Prepared {len(rows)} videos in {ACTIVE_SELECTION}")
'''),
        code(r'''
from stream_videomme import stream_selected_videos
from windowed_tree import FinalTreeConfig

config = FinalTreeConfig(
    dataset_dir=str(WORK_DIR),
    output_dir=str(OUTPUT_DIR),
    mode=MODE,
    boundary_method=BOUNDARY_METHOD,
    context_radius=CONTEXT_RADIUS,
    max_videos=None,
)
progress = stream_selected_videos(
    ACTIVE_SELECTION,
    WORK_DIR,
    config,
    delete_archives=True,
    delete_videos=True,
    continue_on_error=True,
)
progress
'''),
        code(r'''
import json
from stream_videomme import progress_path
checkpoint = progress_path(OUTPUT_DIR, config)
print(checkpoint.read_text() if checkpoint.exists() else "No progress file")
print("Remaining temporary files:", [p.name for p in WORK_DIR.glob("*")])
'''),
        markdown(r'''
## Stop/checkpoint

Open notebook 03 and audit the generated tree before increasing `LIMIT` or
changing the context radius. Do not tune a setting using final test accuracy.

To resume after a disconnect, rerun this notebook with the same output directory
and configuration. Each method/radius has a separate progress checkpoint;
existing trees are skipped and partial archive downloads are resumed.
'''),
    ])


def build_audit() -> dict:
    return notebook([
        markdown(r'''
# Idea 3 final - 03 audit generated trees

**Owner: Sanay.** Run this after every one-video smoke index and after each
development tree batch. It checks hierarchy invariants and creates CSV summaries
that can be shared with Sai.
'''),
        code(SETUP),
        code(r'''
from google.colab import drive
drive.mount("/content/drive")
'''),
        code(r'''
import sys
from pathlib import Path
import pandas as pd

REPO = Path("/content/Video-Understanding-Agents")
IDEA_DIR = REPO / "final" / "idea3-temporal-hierarchy"
sys.path.insert(0, str(IDEA_DIR / "scripts"))
from audit_trees import audit_directory, compare_directories, write_csv

OUTPUT_DIR = Path("/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results")
MODE = "multimodal"
NEW_DIR = OUTPUT_DIR / "trees/windowed_h0" / MODE
OLD_DIR = OUTPUT_DIR / "trees/adjacent_h0" / MODE
ANALYSIS_DIR = OUTPUT_DIR / "analysis"

rows = audit_directory(NEW_DIR)
audit_csv = write_csv(rows, ANALYSIS_DIR / "windowed_tree_audit.csv")
display(pd.DataFrame(rows))
assert rows, f"No trees found in {NEW_DIR}"
assert all(row["valid"] for row in rows), "At least one tree failed its structural audit"
print(f"All {len(rows)} trees valid; wrote {audit_csv}")
'''),
        code(r'''
if OLD_DIR.exists():
    comparisons = compare_directories(OLD_DIR, NEW_DIR, tolerance=10.0)
    comparison_csv = write_csv(comparisons, ANALYSIS_DIR / "adjacent_vs_windowed.csv")
    display(pd.DataFrame(comparisons))
    print(f"Wrote {comparison_csv}")
else:
    print("No adjacent_h0 directory yet. This is expected for the first windowed smoke run.")
'''),
        markdown(r'''
## Decision/checkpoint

Before scaling up, confirm:

1. Every tree is valid.
2. Section lengths are within the configured safeguards.
3. The progress file records no unexplained failures.
4. The work directory contains no leftover MP4 or video ZIP.

After the development radius is frozen, give Sai the tree directory, config
JSON, audit CSV, and selection manifest. Sai owns search/reader evaluation; this
notebook does not select a method using final test answers.
'''),
    ])


def main() -> None:
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    outputs = {
        "01_smoke_tests.ipynb": build_smoke(),
        "02_stream_tree_indexing.ipynb": build_indexing(),
        "03_audit_trees.ipynb": build_audit(),
    }
    for name, payload in outputs.items():
        path = NOTEBOOKS / name
        path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()

