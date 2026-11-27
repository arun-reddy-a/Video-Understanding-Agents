"""Context-aware H0 temporal trees for the final Idea 3 experiments.

This module deliberately extends the midterm implementation instead of
changing it.  ``adjacent_h0`` calls the original signal code unchanged;
``windowed_h0`` concatenates a local trajectory around every embedding before
the same change-signal, fusion, persistence, and hierarchy logic is applied.
"""
from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
BASELINE_DIR = REPO_ROOT / "baseline" / "VL-temporal-boundary"
ANALYSIS_DIR = REPO_ROOT / "analysis" / "VL-temporal-boundary"
for directory in (BASELINE_DIR, ANALYSIS_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

import multimodal_tree as midterm
from video_boundary_pipeline import PipelineConfig, _make_signal


@dataclass
class FinalTreeConfig(midterm.TreeConfig):
    """Midterm-compatible configuration with one contextual boundary option."""

    boundary_method: str = "windowed_h0"
    context_radius: int = 2
    context_stride: int = 1
    config_version: str = "idea3-final-v1"

    def validate(self) -> None:
        super().validate()
        if self.boundary_method not in {"adjacent_h0", "windowed_h0"}:
            raise ValueError("boundary_method must be adjacent_h0 or windowed_h0")
        if self.context_radius < 0:
            raise ValueError("context_radius must be non-negative")
        if self.context_stride < 1:
            raise ValueError("context_stride must be at least one")


def context_vectors(embeddings: np.ndarray, radius: int, stride: int = 1) -> np.ndarray:
    """Concatenate symmetric, edge-padded temporal context for every embedding.

    Radius zero returns a copy of the original matrix. Edge padding repeats the
    first or last observation, which keeps one context vector per timestamp and
    makes the operation deterministic for short videos.
    """
    values = np.asarray(embeddings, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional array")
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if stride < 1:
        raise ValueError("stride must be at least one")
    if not len(values) or radius == 0:
        return values.copy()
    offsets = range(-radius * stride, radius * stride + 1, stride)
    indices = np.arange(len(values))
    blocks = [values[np.clip(indices + offset, 0, len(values) - 1)] for offset in offsets]
    return np.concatenate(blocks, axis=1)


def modality_signal(
    embeddings: np.ndarray,
    timestamps: np.ndarray,
    signal_config: PipelineConfig,
    config: FinalTreeConfig,
):
    """Build either the frozen midterm or contextual modality signal."""
    features = np.asarray(embeddings)
    if config.boundary_method == "windowed_h0":
        features = context_vectors(features, config.context_radius, config.context_stride)
    return _make_signal(features, np.asarray(timestamps), signal_config)


def build_tree_from_embeddings(
    video_id: str,
    duration: float,
    visual_times: np.ndarray,
    visual_embeddings: np.ndarray,
    text_times: np.ndarray,
    text_embeddings: np.ndarray,
    texts: list[str],
    cues: list[Any],
    config: FinalTreeConfig,
) -> dict:
    """Build one final-format tree from already-computed modality embeddings."""
    config.validate()
    signal_config = PipelineConfig(
        config.dataset_dir,
        config.output_dir,
        frame_interval=config.frame_interval,
        subtitle_window=config.subtitle_window,
        smoothing="gaussian",
        smoothing_seconds=6.0,
        normalization="zscore",
    )
    visual = modality_signal(visual_embeddings, visual_times, signal_config, config)
    text = modality_signal(text_embeddings, text_times, signal_config, config)
    grid, fused = midterm.fused_change_signal(visual, text, duration, config)
    tree = midterm.build_tree(
        video_id,
        duration,
        grid,
        fused,
        cues,
        text_times,
        texts,
        text_embeddings,
        config,
    )
    tree.update({
        "boundary_method": config.boundary_method,
        "context_radius": config.context_radius if config.boundary_method == "windowed_h0" else 0,
        "context_stride": config.context_stride if config.boundary_method == "windowed_h0" else 1,
        "config_version": config.config_version,
    })
    tree["boundary_diagnostics"]["persistence_method"] = (
        "contextual_superlevel_h0_path_graph"
        if config.boundary_method == "windowed_h0"
        else "superlevel_h0_path_graph"
    )
    return tree


def tree_output_path(output_dir: str | Path, config: FinalTreeConfig, video_id: str) -> Path:
    return Path(output_dir) / "trees" / config.boundary_method / config.mode / f"{video_id}.json"


def write_tree(tree: dict, output_dir: str | Path, config: FinalTreeConfig) -> Path:
    """Write a tree and its reproducible configuration to the final layout."""
    destination = tree_output_path(output_dir, config, str(tree["video_id"]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(tree, ensure_ascii=False, indent=2), encoding="utf-8")
    config_path = destination.parents[2] / f"config_{config.boundary_method}_{config.mode}.json"
    config_path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    return destination

