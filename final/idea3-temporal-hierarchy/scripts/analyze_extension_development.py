"""Summarize development trees and freeze the external test radius."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def _rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def summarize(root: Path, split_path: Path, frozen_radius: int = 2) -> dict:
    questions = [json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_video: dict[str, list[dict]] = {}
    for question in questions:
        by_video.setdefault(str(question["video"]), []).append(question)
    conditions = []
    for audit in sorted((root / "analysis").glob("*_tree_audit.csv")):
        rows = _rows(audit)
        if not rows:
            continue
        spans, contained, total = [], 0, 0
        for row in rows:
            tree = json.loads(Path(row["path"]).read_text(encoding="utf-8"))
            leaves = [node for node in tree["nodes"] if node["level"] == 2]
            for question in by_video.get(str(tree["video_id"]), []):
                for start, end in question.get("moments", []):
                    total += 1
                    leaf = next((n for n in leaves if n["start"] <= start and n["end"] >= end), None)
                    if leaf:
                        contained += 1
                        spans.append(float(leaf["end"]) - float(leaf["start"]))
        conditions.append({
            "condition": audit.name.removesuffix("_tree_audit.csv"),
            "trees": len(rows), "valid": sum(row["valid"].lower() == "true" for row in rows),
            "mean_sections": statistics.fmean(float(row["sections"]) for row in rows),
            "mean_section_seconds": statistics.fmean(float(row["mean_section_seconds"]) for row in rows),
            "evidence_intervals": total, "single_leaf_evidence_rate": contained / total if total else None,
            "median_evidence_leaf_seconds": statistics.median(spans) if spans else None,
        })
    return {
        "schema_version": 1, "development_questions": len(questions),
        "frozen_radius": frozen_radius,
        "freeze_rule": "Radius 2 remains the preregistered setting; development metrics are diagnostic and test answers are unused.",
        "conditions": conditions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cg-root", required=True); parser.add_argument("--lv-root", required=True)
    parser.add_argument("--cg-split", required=True); parser.add_argument("--lv-split", required=True)
    parser.add_argument("--output", required=True); parser.add_argument("--frozen-radius", type=int, default=2)
    args = parser.parse_args()
    payload = {
        "frozen_radius": args.frozen_radius,
        "cg_val_dev": summarize(Path(args.cg_root), Path(args.cg_split), args.frozen_radius),
        "lvbench_dev": summarize(Path(args.lv_root), Path(args.lv_split), args.frozen_radius),
    }
    output = Path(args.output); output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
