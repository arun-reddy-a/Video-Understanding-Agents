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
# Idea 3 final - 02 Stage A development tree matrix

**Owner: Sanay.** Run this after notebook 01 passes.

This notebook implements Phase 2 and Stage A of `EXECUTION_PLAN.md`. It reads a
development-only local-path manifest and generates the frozen adjacent-H0
baselines plus a recorded windowed-H0 radius sweep for video-only and multimodal
trees. It does not use the old 24-video EDA sample and does not tune on
Video-MME test questions.
'''),
        code(SETUP),
        code(r'''
from google.colab import drive
drive.mount("/content/drive")
'''),
        markdown(r'''
## Required development manifest

Before running, stage the shared CG-Bench validation and/or LVBench training
development videos in `/content` and create the CSV below. Do not point it at a
test split. LVBench rows may leave `subtitle_path` empty; their primary Stage A
run should use the video-only condition. Multimodal conditions require the
subtitle file named in the manifest.
'''),
        code(r'''
import sys
from pathlib import Path

REPO = Path("/content/Video-Understanding-Agents")
IDEA_DIR = REPO / "final" / "idea3-temporal-hierarchy"
sys.path.insert(0, str(IDEA_DIR / "scripts"))

MANIFEST = Path("/content/development_manifest.csv")
OUTPUT_DIR = Path("/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/development")
DATASET_DIR = Path("/content/development-data")
RADII = (1, 2, 3)  # Diagnostic sweep; recorded in stage_a_summary.json.

print((IDEA_DIR / "manifests/development_manifest_template.csv").read_text())
assert MANIFEST.is_file(), (
    f"Create {MANIFEST} from the printed template using development-only local paths."
)
'''),
        code(r'''
from stage_a_matrix import run_stage_a

summary = run_stage_a(
    MANIFEST, OUTPUT_DIR, DATASET_DIR,
    continue_on_error=True, radii=RADII,
)
summary
'''),
        code(r'''
import json
print((OUTPUT_DIR / "stage_a_summary.json").read_text())
assert summary["complete"], "Stage A is incomplete; inspect failures before handoff."
'''),
        markdown(r'''
## Stop/checkpoint

Open notebook 03 to summarize and verify every configured condition. Tree structure
alone can reject invalid or pathological configurations, but the final radius
must be frozen jointly using development evidence coverage or downstream
development quality. Do not use final-test accuracy to choose it.
'''),
    ])


def build_audit() -> dict:
    return notebook([
        markdown(r'''
# Idea 3 final - 03 audit generated trees

**Owner: Sanay.** Run this after notebook 02. It verifies the complete Stage A
matrix and creates one compact search/reader handoff summary.
'''),
        code(SETUP),
        code(r'''
from google.colab import drive
drive.mount("/content/drive")
'''),
        code(r'''
import sys
import json
from pathlib import Path
import pandas as pd

REPO = Path("/content/Video-Understanding-Agents")
IDEA_DIR = REPO / "final" / "idea3-temporal-hierarchy"
sys.path.insert(0, str(IDEA_DIR / "scripts"))
from audit_trees import audit_directory

OUTPUT_DIR = Path("/content/drive/MyDrive/MMML/video understanding/idea3_final_tree_results/development")
summary = json.loads((OUTPUT_DIR / "stage_a_summary.json").read_text())
frames = []
for condition in summary["conditions"]:
    if not condition["applicable"]:
        print(f"Skipping non-applicable condition {condition['condition']}")
        continue
    rows = audit_directory(condition["tree_dir"])
    frame = pd.DataFrame(rows)
    frame.insert(0, "condition", condition["condition"])
    frames.append(frame)
assert frames, "No applicable Stage A conditions were generated"
combined = pd.concat(frames, ignore_index=True)
display(combined)
display(combined.groupby("condition").agg(
    videos=("video_id", "count"), valid=("valid", "sum"),
    mean_sections=("sections", "mean"),
    mean_section_seconds=("mean_section_seconds", "mean"),
    max_section_seconds=("max_section_seconds", "max"),
))
assert summary["complete"] and combined["valid"].all()
combined.to_csv(OUTPUT_DIR / "analysis/stage_a_all_trees.csv", index=False)
'''),
        markdown(r'''
## Decision/checkpoint

Before scaling up, confirm:

1. All applicable conditions contain the same development video IDs.
2. Every tree is valid and section lengths respect the safeguards.
3. Failures and indexing time are recorded in `stage_a_summary.json`.
4. Radius selection is not made from final-test answers.

After the development radius is frozen, provide the tree directory, config
JSON, audit CSV, and selection manifest. Search/reader evaluation remains separate; this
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

