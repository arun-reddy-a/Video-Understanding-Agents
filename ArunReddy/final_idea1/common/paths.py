"""Locations on the Modal Volume (mounted at /vol) and in the code directory."""
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # final_idea1/ (or /root in Modal)
CODE_META = os.path.join(HERE, "meta")

VOL = os.environ.get("FI_VOL", "/vol")
HF_HOME = os.path.join(VOL, "hf")
FRAMES = os.path.join(VOL, "frames")
FEATURES = os.path.join(VOL, "features")
META = os.path.join(VOL, "meta")
PROGRESS = os.path.join(VOL, "progress")

QWEN = "Qwen/Qwen2.5-VL-7B-Instruct"
CLIP = "openai/clip-vit-large-patch14"
SIGLIP = "google/siglip-so400m-patch14-384"
VIDEOMME = "lmms-lab/Video-MME"


def runs_root(smoke):
    """Full runs write to /vol/runs, smoke tests to /vol/smoke/runs, so they never mix."""
    return os.path.join(VOL, "smoke", "runs") if smoke else os.path.join(VOL, "runs")


def exp_dir(exp, smoke):
    d = os.path.join(runs_root(smoke), exp)
    for sub in ("results", "figures", "tables", "cases", "logs"):
        os.makedirs(os.path.join(d, sub), exist_ok=True)
    return d
