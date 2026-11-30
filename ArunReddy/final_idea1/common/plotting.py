"""One figure style for all three experiments.

Every figure is drawn by a function fig_fn(mode) and saved twice:
  figures/<name>.pdf + figures/<name>.png   report size (single column 3.4 in / full width 7 in, 8 pt)
  <exp>/poster/<name>.png                   poster size (same layout, ~2.2x larger fonts, 300 dpi)
Method colours are fixed across experiments so a method looks the same on every panel of the poster.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLORS = {
    "blind": "#52514e", "uniform": "#8a8986", "uniform_8": "#b4b3af", "uniform_32": "#8a8986",
    "uniform_64": "#a9a8a4", "uniform_128": "#c9c8c4",
    "clip_logdet_b0.25": "#2a78d6", "clip_logdet_32": "#2a78d6", "team_clip_logdet": "#7fb0ea",
    "siglip_relevance_topk": "#eda100", "siglip_logdet_b0.25": "#4a3aa7", "blend_a0.75+spread": "#e87ba4",
    "seg_varz_optonly": "#008300", "clip_logdet_optaware": "#1baf7a",
    "A": "#eb6834", "B": "#e34948", "AB": "#9b2c2c", "oracle": "#1baf7a",
}
LABELS = {
    "blind": "No frames", "uniform": "Uniform-32", "uniform_32": "Uniform-32", "uniform_8": "Uniform-8",
    "uniform_64": "Uniform-64", "uniform_128": "Uniform-128",
    "clip_logdet_b0.25": "CLIP log-det", "clip_logdet_32": "CLIP log-det", "team_clip_logdet": "CLIP log-det (team run)",
    "siglip_relevance_topk": "SigLIP relevance top-k", "siglip_logdet_b0.25": "SigLIP log-det",
    "blend_a0.75+spread": "Blend + spread (midterm)", "seg_varz_optonly": "Option-only variance, stratified",
    "clip_logdet_optaware": "CLIP log-det, option-aware",
    "A": "A: hypothesis queries", "B": "B: reader-scored second look", "AB": "A+B",
}
CATEGORY_COLORS = {"Perception": "#2a78d6", "Reasoning": "#eb6834", "Synopsis": "#1baf7a"}

RC = {
    "report": {"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
               "ytick.labelsize": 7, "legend.fontsize": 7, "lines.linewidth": 1.2},
    "poster": {"font.size": 17, "axes.titlesize": 19, "axes.labelsize": 17, "xtick.labelsize": 15,
               "ytick.labelsize": 15, "legend.fontsize": 15, "lines.linewidth": 2.4},
}
BASE = {"axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "font.family": "DejaVu Sans", "figure.dpi": 100,
        "savefig.bbox": "tight", "pdf.fonttype": 42}


def color(name):
    return COLORS.get(name, "#6b6a66")


def label(name):
    return LABELS.get(name, name)


def size(mode, w, h):
    """Figure size in inches; poster figures are 2.2x larger so fonts stay proportionate."""
    s = 2.2 if mode == "poster" else 1.0
    return (w * s, h * s)


def save(fig_fn, name, out_dir, registry=None, caption=""):
    """Render fig_fn(mode) for report and poster sizes and save both. Returns the relative paths."""
    paths = {}
    for mode in ("report", "poster"):
        with plt.rc_context({**BASE, **RC[mode]}):
            fig = fig_fn(mode)
            if mode == "report":
                os.makedirs(os.path.join(out_dir, "figures"), exist_ok=True)
                fig.savefig(os.path.join(out_dir, "figures", f"{name}.pdf"))
                fig.savefig(os.path.join(out_dir, "figures", f"{name}.png"), dpi=200)
                paths["pdf"] = f"figures/{name}.pdf"
                paths["png"] = f"figures/{name}.png"
            else:
                os.makedirs(os.path.join(out_dir, "poster"), exist_ok=True)
                fig.savefig(os.path.join(out_dir, "poster", f"{name}.png"), dpi=300)
                paths["poster"] = f"poster/{name}.png"
            plt.close(fig)
    if registry is not None:
        registry[name] = dict(paths, caption=caption)
    return paths


def errbar_h(ax, y, m, lo, hi, c, **kw):
    ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=c, ecolor=c, capsize=2, **kw)


def frame_strip(video, keys, n_show=8):
    """A horizontal strip of n_show evenly chosen frames (uint8 HxWx3) from keys."""
    if not keys:
        return None
    pick = [keys[i] for i in np.linspace(0, len(keys) - 1, min(n_show, len(keys))).astype(int)]
    ims = [video.array(k) for k in pick]
    h = min(im.shape[0] for im in ims)
    ims = [im[:h] for im in ims]
    sep = np.full((h, 6, 3), 255, np.uint8)
    out = []
    for im in ims:
        out += [im, sep]
    return np.concatenate(out[:-1], axis=1)
