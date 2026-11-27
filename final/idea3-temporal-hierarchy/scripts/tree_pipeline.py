"""Modular per-video runtime for final Idea 3 tree generation.

Models are loaded once into :class:`TreeRuntime`. Individual video assets can
then be processed, persisted, and removed by a streaming dataset driver.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from windowed_tree import FinalTreeConfig, build_tree_from_embeddings, midterm, write_tree

LOG = logging.getLogger(__name__)


@dataclass
class TreeRuntime:
    device: str
    visual_processor: object
    visual_model: object
    text_model: object | None


@dataclass(frozen=True)
class VideoAsset:
    video_id: str
    video_path: Path
    subtitle_path: Path | None = None
    asset_id: str | None = None


def load_runtime(config: FinalTreeConfig) -> TreeRuntime:
    """Load frozen encoders once for a sequence of videos."""
    config.validate()
    device = midterm.get_device()
    processor, visual_model = midterm.load_visual_encoder(config.visual_model, device)
    text_model = (
        midterm.load_text_encoder(config.text_model, device)
        if config.mode == "multimodal"
        else None
    )
    return TreeRuntime(device, processor, visual_model, text_model)


def _empty_subtitles() -> tuple[np.ndarray, np.ndarray, list[str], list]:
    return (
        np.empty(0, dtype=float),
        np.empty((0, 1), dtype=np.float32),
        [],
        [],
    )


def process_video(
    asset: VideoAsset,
    config: FinalTreeConfig,
    runtime: TreeRuntime,
    cache_dir: str | Path | None = None,
) -> Path:
    """Encode and persist one video tree, falling back when subtitles are absent."""
    config.validate()
    if not asset.video_path.is_file():
        raise FileNotFoundError(asset.video_path)
    effective = config
    if config.mode == "multimodal" and (
        asset.subtitle_path is None or not asset.subtitle_path.is_file()
    ):
        LOG.warning("%s has no subtitles; using the video-only tree", asset.video_id)
        effective = replace(config, mode="video_only")

    cache = Path(cache_dir) if cache_dir else Path(config.output_dir) / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    _, duration, _ = midterm._video_metadata(asset.video_path)
    visual_times, visual_embeddings = midterm.encode_video_frames(
        asset.video_path,
        effective.frame_interval,
        effective.frame_batch_size,
        runtime.visual_processor,
        runtime.visual_model,
        runtime.device,
        cache,
        effective.visual_model,
    )
    if effective.mode == "multimodal":
        if runtime.text_model is None:
            raise RuntimeError("Multimodal processing requires a loaded text encoder")
        text_times, text_embeddings, texts, cues = midterm.encode_subtitle_windows(
            asset.subtitle_path,
            effective.subtitle_window,
            duration,
            runtime.text_model,
            effective.text_batch_size,
            cache,
            effective.text_model,
        )
    else:
        text_times, text_embeddings, texts, cues = _empty_subtitles()

    tree = build_tree_from_embeddings(
        asset.video_id,
        duration,
        visual_times,
        visual_embeddings,
        text_times,
        text_embeddings,
        texts,
        cues,
        effective,
    )
    tree["asset_id"] = asset.asset_id
    tree["subtitle_fallback"] = effective.mode != config.mode
    return write_tree(tree, config.output_dir, effective)


def process_assets(
    assets: list[VideoAsset],
    config: FinalTreeConfig,
    runtime: TreeRuntime | None = None,
    continue_on_error: bool = True,
    cache_dir: str | Path | None = None,
) -> tuple[list[Path], list[tuple[str, str]]]:
    """Process local assets sequentially with one shared encoder runtime."""
    active_runtime = runtime or load_runtime(config)
    written: list[Path] = []
    failures: list[tuple[str, str]] = []
    for number, asset in enumerate(assets, 1):
        print(f"[{number}/{len(assets)}] {asset.video_id}: {config.boundary_method}/{config.mode}")
        try:
            written.append(process_video(asset, config, active_runtime, cache_dir=cache_dir))
        except Exception as exc:
            failures.append((asset.video_id, str(exc)))
            LOG.exception("Failed to process %s", asset.video_id)
            if not continue_on_error:
                raise
    return written, failures

