"""Audit final Idea 3 trees and compare adjacent versus windowed boundaries."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def audit_tree(tree: dict) -> dict:
    nodes = {node["id"]: node for node in tree["nodes"]}
    root = next((node for node in nodes.values() if node["level"] == 0), None)
    errors: list[str] = []
    if root is None:
        errors.append("missing root")
        return {"valid": False, "errors": errors}
    for node in nodes.values():
        if node["end"] <= node["start"]:
            errors.append(f"{node['id']}: non-positive interval")
        for child_id in node["children"]:
            child = nodes.get(child_id)
            if child is None:
                errors.append(f"{node['id']}: missing child {child_id}")
                continue
            if child["parent"] != node["id"]:
                errors.append(f"{child_id}: parent pointer mismatch")
            if child["level"] != node["level"] + 1:
                errors.append(f"{child_id}: invalid level")
            if child["start"] < node["start"] or child["end"] > node["end"]:
                errors.append(f"{child_id}: outside parent")
    leaves = sorted((node for node in nodes.values() if node["level"] == 2), key=lambda n: n["start"])
    if leaves:
        if leaves[0]["start"] != root["start"] or leaves[-1]["end"] != root["end"]:
            errors.append("leaves do not cover root endpoints")
        for left, right in zip(leaves, leaves[1:]):
            if left["end"] != right["start"]:
                errors.append(f"gap or overlap after {left['id']}")
    lengths = [node["end"] - node["start"] for node in leaves]
    return {
        "video_id": tree.get("video_id"),
        "tree_mode": tree.get("tree_mode"),
        "boundary_method": tree.get("boundary_method", "adjacent_h0"),
        "context_radius": tree.get("context_radius", 0),
        "valid": not errors,
        "errors": errors,
        "chapters": sum(node["level"] == 1 for node in nodes.values()),
        "sections": len(leaves),
        "mean_section_seconds": statistics.fmean(lengths) if lengths else 0.0,
        "min_section_seconds": min(lengths, default=0.0),
        "max_section_seconds": max(lengths, default=0.0),
        "duration_seconds": root["end"] - root["start"],
        "subtitle_fallback": bool(tree.get("subtitle_fallback", False)),
    }


def audit_directory(tree_dir: str | Path) -> list[dict]:
    rows = []
    for path in sorted(Path(tree_dir).glob("*.json")):
        row = audit_tree(json.loads(path.read_text(encoding="utf-8")))
        row["path"] = str(path)
        row["errors"] = " | ".join(row["errors"])
        rows.append(row)
    return rows


def boundary_match_rate(first: dict, second: dict, tolerance: float = 10.0) -> dict:
    first_cuts = first.get("boundary_diagnostics", {}).get("section_cut_seconds", [])
    second_cuts = second.get("boundary_diagnostics", {}).get("section_cut_seconds", [])
    matches = sum(any(abs(float(cut) - float(other)) <= tolerance for other in second_cuts)
                  for cut in first_cuts)
    return {
        "video_id": first.get("video_id"),
        "first_boundary_method": first.get("boundary_method", "adjacent_h0"),
        "second_boundary_method": second.get("boundary_method", "adjacent_h0"),
        "first_cut_count": len(first_cuts),
        "second_cut_count": len(second_cuts),
        "matched_first_cuts": matches,
        "first_to_second_match_rate": matches / len(first_cuts) if first_cuts else 0.0,
        "tolerance_seconds": tolerance,
    }


def compare_directories(first_dir: str | Path, second_dir: str | Path,
                        tolerance: float = 10.0) -> list[dict]:
    first_paths = {path.stem: path for path in Path(first_dir).glob("*.json")}
    second_paths = {path.stem: path for path in Path(second_dir).glob("*.json")}
    rows = []
    for video_id in sorted(first_paths.keys() & second_paths.keys()):
        first = json.loads(first_paths[video_id].read_text(encoding="utf-8"))
        second = json.loads(second_paths[video_id].read_text(encoding="utf-8"))
        rows.append(boundary_match_rate(first, second, tolerance))
    return rows


def write_csv(rows: list[dict], path: str | Path) -> Path:
    output = Path(path); output.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        output.write_text("", encoding="utf-8")
        return output
    fields = list(rows[0])
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-dir", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--compare-dir")
    parser.add_argument("--comparison-csv")
    parser.add_argument("--tolerance", type=float, default=10.0)
    args = parser.parse_args()
    rows = audit_directory(args.tree_dir)
    write_csv(rows, args.output_csv)
    print(f"Audited {len(rows)} trees; valid={sum(row['valid'] for row in rows)}")
    if args.compare_dir:
        if not args.comparison_csv:
            parser.error("--comparison-csv is required with --compare-dir")
        comparisons = compare_directories(args.tree_dir, args.compare_dir, args.tolerance)
        write_csv(comparisons, args.comparison_csv)
        print(f"Compared {len(comparisons)} paired trees")


if __name__ == "__main__":
    main()

