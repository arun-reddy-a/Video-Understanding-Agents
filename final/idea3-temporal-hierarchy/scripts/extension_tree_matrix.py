"""Build a resumable one-encode tree matrix for a frozen extension manifest."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_trees import audit_directory, write_csv
from stage_a_matrix import condition_name, load_manifest
from tree_pipeline import load_runtime
from videomme_tree_matrix import _encode_once, build_conditions_from_embeddings
from windowed_tree import FinalTreeConfig, tree_output_path


def extension_configs(output_root: str | Path, work_dir: str | Path,
                      radii: tuple[int, ...], multimodal: bool = True) -> list[FinalTreeConfig]:
    radii = tuple(dict.fromkeys(radii))
    if not radii or any(radius < 1 for radius in radii):
        raise ValueError("radii must contain positive integers")
    modes = ("video_only", "multimodal") if multimodal else ("video_only",)
    specs = [("adjacent_h0", mode, 0) for mode in modes]
    specs += [("windowed_h0", mode, radius) for mode in modes for radius in radii]
    return [FinalTreeConfig(
        dataset_dir=str(work_dir),
        output_dir=str(Path(output_root) / "conditions" / condition_name(method, mode, radius)),
        mode=mode, boundary_method=method, context_radius=radius, max_videos=None,
    ) for method, mode, radius in specs]


def _applicable(config: FinalTreeConfig, subtitle_available: bool) -> bool:
    return config.mode == "video_only" or subtitle_available


def _exists(config: FinalTreeConfig, video_id: str) -> bool:
    return tree_output_path(config.output_dir, config, video_id).is_file()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def run_matrix(manifest_path: str | Path, output_root: str | Path,
               work_dir: str | Path, radii: tuple[int, ...] = (1, 2, 3),
               multimodal: bool = True, continue_on_error: bool = True) -> dict:
    assets = load_manifest(manifest_path)
    root = Path(output_root); root.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir); work.mkdir(parents=True, exist_ok=True)
    configs = extension_configs(root, work, radii, multimodal=multimodal)
    subtitle_ids = {asset.video_id for asset in assets if asset.subtitle_path and asset.subtitle_path.is_file()}
    if multimodal and not subtitle_ids:
        raise ValueError("Multimodal matrix requested but the manifest has no subtitle files")

    frozen_manifest = root / "selection_manifest.csv"
    shutil.copy2(manifest_path, frozen_manifest)
    _write_json(root / "matrix_config.json", {
        "radii": list(dict.fromkeys(radii)), "multimodal": multimodal,
        "configs": [asdict(config) for config in configs],
    })
    checkpoint = root / "matrix_progress.json"
    progress = {
        "radii": list(dict.fromkeys(radii)), "multimodal": multimodal,
        "expected_assets": len(assets), "subtitle_assets": len(subtitle_ids),
        "completed": [], "failed": {}, "per_video_seconds": {},
    }
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text(encoding="utf-8"))
        if previous.get("radii") != progress["radii"] or previous.get("multimodal") != multimodal:
            raise ValueError("Existing checkpoint has a different condition matrix")
        progress.update(previous)

    runtime_config = replace(configs[0], mode="multimodal" if multimodal else "video_only")
    runtime = load_runtime(runtime_config)
    cache = root / "cache"; cache.mkdir(parents=True, exist_ok=True)
    completed = set(progress["completed"])
    for number, asset in enumerate(assets, 1):
        subtitle_available = asset.video_id in subtitle_ids
        applicable = [config for config in configs if _applicable(config, subtitle_available)]
        if applicable and all(_exists(config, asset.video_id) for config in applicable):
            completed.add(asset.video_id)
            print(f"[{number}/{len(assets)}] {asset.video_id}: already complete", flush=True)
            continue
        started = time.perf_counter()
        try:
            encoded = _encode_once(asset, runtime_config, runtime, cache)
            build_conditions_from_embeddings(asset, applicable, encoded)
            completed.add(asset.video_id); progress["failed"].pop(asset.video_id, None)
            progress["per_video_seconds"][asset.video_id] = time.perf_counter() - started
            print(f"[{number}/{len(assets)}] {asset.video_id}: {progress['per_video_seconds'][asset.video_id]:.1f}s", flush=True)
        except Exception as exc:
            progress["failed"][asset.video_id] = repr(exc)
            print(f"[{number}/{len(assets)}] {asset.video_id}: FAILED {exc}", flush=True)
            if not continue_on_error:
                raise
        finally:
            progress["completed"] = sorted(completed)
            _write_json(checkpoint, progress)

    condition_rows = []
    for config in configs:
        name = Path(config.output_dir).name
        tree_dir = Path(config.output_dir) / "trees" / config.boundary_method / config.mode
        rows = audit_directory(tree_dir)
        audit_path = write_csv(rows, root / "analysis" / f"{name}_tree_audit.csv")
        expected = len(assets) if config.mode == "video_only" else len(subtitle_ids)
        condition_rows.append({
            "condition": name, "mode": config.mode,
            "boundary_method": config.boundary_method,
            "context_radius": config.context_radius if config.boundary_method == "windowed_h0" else 0,
            "expected": expected, "trees": len(rows),
            "valid": sum(bool(row["valid"]) for row in rows),
            "audit_csv": str(audit_path), "tree_dir": str(tree_dir),
        })
    progress["conditions"] = condition_rows
    progress["ready"] = (
        len(completed) == len(assets) and not progress["failed"]
        and all(row["trees"] == row["expected"] and row["valid"] == row["expected"] for row in condition_rows)
    )
    _write_json(checkpoint, progress)
    _write_json(root / "tree_handoff_summary.json", progress)
    return progress


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--work-dir", default="/content/idea3-extension-tree-work")
    parser.add_argument("--radii", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--video-only", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    args = parser.parse_args()
    result = run_matrix(
        args.manifest, args.output_root, args.work_dir, tuple(args.radii),
        multimodal=not args.video_only, continue_on_error=not args.fail_fast,
    )
    print(json.dumps(result, indent=2))
    if not result["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
