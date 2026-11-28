"""Generate the Execution Plan Stage A tree matrix from local video manifests.

This module is dataset-neutral: acquisition is completed separately and a CSV
points to local videos and optional subtitles. All conditions share embedding
caches, while each condition receives an isolated output directory so context
radii cannot overwrite one another.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_trees import audit_directory, write_csv
from tree_pipeline import VideoAsset, load_runtime, process_assets
from windowed_tree import FinalTreeConfig


def condition_name(method: str, mode: str, radius: int) -> str:
    return f"{method}_{mode}_r{radius if method == 'windowed_h0' else 0}"


def load_manifest(path: str | Path) -> list[VideoAsset]:
    """Read video_id, video_path, subtitle_path, and optional asset_id columns."""
    manifest = Path(path)
    assets: list[VideoAsset] = []
    with manifest.open(newline="", encoding="utf-8-sig") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), 2):
            video_id = (row.get("video_id") or "").strip()
            video_path = (row.get("video_path") or "").strip()
            if not video_id or not video_path:
                raise ValueError(f"{manifest}:{row_number}: video_id and video_path are required")
            subtitle = (row.get("subtitle_path") or "").strip()
            assets.append(VideoAsset(
                video_id=video_id,
                video_path=Path(video_path).expanduser(),
                subtitle_path=Path(subtitle).expanduser() if subtitle else None,
                asset_id=(row.get("asset_id") or "").strip() or None,
            ))
    if not assets:
        raise ValueError(f"No assets found in {manifest}")
    if len({asset.video_id for asset in assets}) != len(assets):
        raise ValueError("video_id values must be unique")
    return assets


def stage_a_conditions(
    base: FinalTreeConfig,
    output_root: str | Path,
    radii: tuple[int, ...] = (1, 2, 3),
) -> list[FinalTreeConfig]:
    """Return adjacent baselines plus a configurable window-radius sweep."""
    if not radii or any(radius < 1 for radius in radii):
        raise ValueError("radii must contain positive integers")
    radii = tuple(dict.fromkeys(radii))
    root = Path(output_root)
    specs = [
        ("adjacent_h0", mode, 0)
        for mode in ("video_only", "multimodal")
    ] + [
        ("windowed_h0", mode, radius)
        for mode in ("video_only", "multimodal")
        for radius in radii
    ]
    return [replace(
        base,
        output_dir=str(root / "conditions" / condition_name(method, mode, radius)),
        boundary_method=method,
        mode=mode,
        context_radius=radius,
    ) for method, mode, radius in specs]


def run_stage_a(
    manifest_path: str | Path,
    output_root: str | Path,
    dataset_dir: str | Path,
    continue_on_error: bool = True,
    radii: tuple[int, ...] = (1, 2, 3),
) -> dict:
    """Run and audit Stage A, saving a resumable, machine-readable handoff."""
    assets = load_manifest(manifest_path)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    shared_cache = root / "cache"
    base = FinalTreeConfig(dataset_dir=str(dataset_dir), output_dir=str(root))
    conditions = stage_a_conditions(base, root, radii=radii)
    results: list[dict] = []

    # A mode-specific runtime is reused across its four boundary conditions.
    for mode in ("video_only", "multimodal"):
        mode_conditions = [config for config in conditions if config.mode == mode]
        mode_assets = assets if mode == "video_only" else [
            asset for asset in assets
            if asset.subtitle_path is not None and asset.subtitle_path.is_file()
        ]
        excluded = [asset.video_id for asset in assets if asset not in mode_assets]
        if not mode_assets:
            for config in mode_conditions:
                name = Path(config.output_dir).name
                results.append({
                    "condition": name,
                    "boundary_method": config.boundary_method,
                    "mode": config.mode,
                    "context_radius": config.context_radius if config.boundary_method == "windowed_h0" else 0,
                    "expected": 0, "written": 0, "failures": [], "valid": 0,
                    "audited": 0, "elapsed_seconds": 0.0,
                    "tree_dir": str(Path(config.output_dir) / "trees" / config.boundary_method / config.mode),
                    "audit_csv": "", "excluded_no_subtitles": excluded,
                    "applicable": False,
                })
            continue
        runtime = load_runtime(mode_conditions[0])
        for config in mode_conditions:
            name = Path(config.output_dir).name
            started = time.perf_counter()
            written, failures = process_assets(
                mode_assets, config, runtime=runtime, continue_on_error=continue_on_error,
                cache_dir=shared_cache,
            )
            tree_dir = Path(config.output_dir) / "trees" / config.boundary_method / config.mode
            audit_rows = audit_directory(tree_dir)
            audit_path = root / "analysis" / f"{name}_tree_audit.csv"
            write_csv(audit_rows, audit_path)
            results.append({
                "condition": name,
                "boundary_method": config.boundary_method,
                "mode": config.mode,
                "context_radius": config.context_radius if config.boundary_method == "windowed_h0" else 0,
                "expected": len(mode_assets),
                "written": len(written),
                "failures": [{"video_id": video_id, "error": error} for video_id, error in failures],
                "valid": sum(bool(row["valid"]) for row in audit_rows),
                "audited": len(audit_rows),
                "elapsed_seconds": time.perf_counter() - started,
                "tree_dir": str(tree_dir),
                "audit_csv": str(audit_path),
                "excluded_no_subtitles": excluded,
                "applicable": True,
            })

    frozen_manifest = root / "selection_manifest.csv"
    frozen_manifest.write_bytes(Path(manifest_path).read_bytes())
    payload = {
        "stage": "A_tree_only_development",
        "context_radii": list(dict.fromkeys(radii)),
        "selection_manifest": str(frozen_manifest),
        "shared_cache": str(shared_cache),
        "conditions": results,
        "complete": all(row["audited"] == row["expected"]
                        and row["valid"] == row["expected"]
                        and not row["failures"] for row in results),
    }
    (root / "stage_a_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (root / "stage_a_config.json").write_text(json.dumps({
        "base": asdict(base),
        "conditions": [asdict(config) for config in conditions],
    }, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--radii", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    summary = run_stage_a(
        args.manifest, args.output_root, args.dataset_dir,
        continue_on_error=not args.fail_fast,
        radii=tuple(args.radii),
    )
    print(json.dumps(summary, indent=2))
    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
