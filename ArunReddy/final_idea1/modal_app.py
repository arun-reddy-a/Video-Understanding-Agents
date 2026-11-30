"""Modal app for the Idea 1 final experiments. Everything runs on Modal and writes to the Volume
`idea1-final`, so the laptop can be off once the orchestrator is spawned.

  modal deploy modal_app.py                        # deploy (needed before spawning detached work)
  modal run modal_app.py::setup                    # models + metadata into the Volume
  modal run modal_app.py::smoke_prep               # decode the smoke-test videos (chunk 20)
  modal run modal_app.py::smoke --exp 1            # smoke test one experiment (1, 2 or 3)
  modal run modal_app.py::launch                   # spawn the full overnight pipeline (detached)
  modal run modal_app.py::status                   # progress of every stage
"""
import json
import os
import time

import modal

APP = "idea1-final"
HERE = os.path.dirname(os.path.abspath(__file__))
vol = modal.Volume.from_name("idea1-final", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgl1", "libglib2.0-0")
    .pip_install(
        "torch==2.14.1", "torchvision", "transformers==4.57.1", "qwen-vl-utils==0.0.14", "accelerate",
        "decord", "numpy", "pandas", "pyarrow", "pillow", "scipy", "scikit-learn", "statsmodels",
        "matplotlib", "tqdm", "huggingface_hub", "hf_transfer",
    )
    .pip_install("sentencepiece", "protobuf")
    .env({"HF_HOME": "/vol/hf", "HF_HUB_ENABLE_HF_TRANSFER": "1", "TOKENIZERS_PARALLELISM": "false",
          "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg"})
    .add_local_dir(HERE, remote_path="/root", ignore=["**/__pycache__/**", "**/results/**", "**/figures/**",
                                                      "**/tables/**", "**/cases/**", "poster/**", "**/*.pdf",
                                                      "**/*.png"])
)
app = modal.App(APP, image=image)
VOLS = {"/vol": vol}
GPU_KW = dict(gpu="H100", cpu=16.0, memory=65536, volumes=VOLS, max_containers=1)

H = 3600
CHUNKS = list(range(1, 21))
SMOKE_CHUNK = 20


def commit():
    try:
        vol.commit()
    except Exception as e:  # a failed commit must not kill a long run; the next one catches up
        print("commit failed:", repr(e), flush=True)


# ------------------------------------------------------------------ setup and data
@app.function(volumes=VOLS, cpu=8.0, memory=32768, timeout=2 * H)
def setup_remote():
    from huggingface_hub import snapshot_download

    from common.data import build_questions
    from common.paths import CLIP, QWEN, SIGLIP
    for repo in (QWEN, CLIP, SIGLIP):
        t = time.time()
        snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja",
                                                "tokenizer*", "*.py"])
        print(f"{repo}: {time.time() - t:.0f}s", flush=True)
    df = build_questions()
    print(df.groupby("split").agg(videos=("video", "nunique"), questions=("qid", "size")), flush=True)
    vol.commit()


def chunk_videos(chunk, durations=("long", "medium")):
    from common.data import questions, zip_index
    q = questions()
    keep = set(q[q.duration.isin(durations)].video)
    return sorted(v for v, (_, c, _) in zip_index().items() if c == chunk and v in keep)


@app.function(volumes=VOLS, cpu=16.0, memory=32768, ephemeral_disk=512 * 1024, timeout=3 * H,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def prep_chunk_remote(chunk, videos=None):
    from common.prep import prep_chunk
    vol.reload()
    videos = videos or chunk_videos(chunk)
    done = prep_chunk(chunk, videos, workers=10, commit=commit)
    commit()
    return chunk, len(done)


@app.function(volumes=VOLS, cpu=2.0, memory=4096, timeout=6 * H)
def prep_all_remote():
    """All 20 chunks in parallel (one CPU container each); returns the list of missing videos."""
    from common.data import questions
    from common.framestore import is_packed
    for r in prep_chunk_remote.map(CHUNKS, return_exceptions=True):
        print("prep chunk result:", r, flush=True)
    vol.reload()
    missing = [v for v in questions().video.unique() if not is_packed(v)]
    json.dump({"missing": missing, "time": time.time()}, open("/vol/meta/prep_status.json", "w"))
    vol.commit()
    print("missing videos:", missing, flush=True)
    return missing


# ------------------------------------------------------------------ features (shared, 1 H100)
@app.function(gpu="H100", cpu=16.0, memory=65536, volumes=VOLS, timeout=3 * H, max_containers=1,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def features_remote(videos=None):
    from common.data import questions
    from common.features import Encoders, embed_questions, embed_video, video_feature_path
    from common.framestore import is_packed
    from common.paths import FEATURES
    from common.progress import Progress
    vol.reload()
    enc = Encoders()
    df = questions()
    if not os.path.exists(os.path.join(FEATURES, "text.npz")):
        embed_questions(enc, df)
        vol.commit()
    vids = videos or sorted(df.video.unique())
    todo = [v for v in vids if is_packed(v) and not os.path.exists(video_feature_path(v))]
    prog = Progress("features", "image_features", len(todo), commit=commit)
    for v in todo:
        embed_video(enc, v)
        prog.update()
    prog.close()
    vol.commit()
    return len(todo)


# ------------------------------------------------------------------ experiments (exactly 1 H100 each)
def _deadline(name, hours=3.75):
    """Soft deadline measured from the first attempt, so a retried run still stops in time."""
    from common.paths import PROGRESS
    p = os.path.join(PROGRESS, f"{name}.json")
    try:
        start = json.load(open(p))["start_epoch"]
    except Exception:
        start = time.time()
        from common.progress import note
        note(name, start_epoch=start)
        vol.commit()
    return start + hours * H


def _run_exp(module, smoke, kwargs):
    import importlib
    import traceback

    from common.progress import note
    vol.reload()
    name = ("smoke_" if smoke else "") + module
    mod = importlib.import_module(f"{module}.run")
    try:
        out = mod.run(smoke=smoke, commit=commit, deadline=_deadline(name), **kwargs)
        return out
    except Exception:
        note(name, error=traceback.format_exc()[-3000:])
        commit()
        raise


@app.function(**GPU_KW, timeout=4 * H, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def exp1_remote(smoke=False, kwargs=None):
    return _run_exp("exp1_selectors_at_scale", smoke, kwargs or {})


@app.function(**GPU_KW, timeout=4 * H, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def exp2_remote(smoke=False, kwargs=None):
    return _run_exp("exp2_failure_anatomy", smoke, kwargs or {})


@app.function(**GPU_KW, timeout=4 * H, retries=modal.Retries(max_retries=2, initial_delay=30.0))
def exp3_remote(smoke=False, kwargs=None):
    return _run_exp("exp3_new_methods", smoke, kwargs or {})


EXPS = {1: ("exp1_selectors_at_scale", exp1_remote), 2: ("exp2_failure_anatomy", exp2_remote),
        3: ("exp3_new_methods", exp3_remote)}


# ------------------------------------------------------------------ analysis (CPU only)
@app.function(volumes=VOLS, cpu=8.0, memory=32768, timeout=2 * H)
def analyze_remote(exp, smoke=False):
    import importlib
    import traceback

    from common.framestore import close_all
    from common.paths import exp_dir
    from common.progress import note
    close_all()   # a reused container may still hold frame files from the previous call; reload needs none open
    vol.reload()
    module = EXPS[exp][0]
    name = ("smoke_" if smoke else "") + module
    try:
        importlib.import_module(f"{module}.analyze").main(exp_dir(module, smoke), smoke=smoke)
        note(name, analysis_finished=True)
    except Exception:
        note(name, analysis_error=traceback.format_exc()[-3000:])
        vol.commit()
        raise
    finally:
        close_all()
    vol.commit()
    from common.checks import check
    return check(exp, smoke)


# ------------------------------------------------------------------ overnight orchestrator (CPU)
@app.function(volumes=VOLS, cpu=2.0, memory=4096, timeout=20 * H)
def orchestrate(params):
    from common.progress import note
    note("orchestrator", started=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()), params=params)
    vol.commit()
    missing = prep_all_remote.remote()
    note("orchestrator", prep_missing=missing)
    vol.commit()
    features_remote.remote()
    note("orchestrator", features_done=True)
    vol.commit()
    calls = {n: EXPS[n][1].spawn(False, params.get(str(n), {})) for n in (1, 2, 3)}
    results = {}
    for n in (1, 2, 3):
        try:
            results[n] = calls[n].get()
        except Exception as e:
            results[n] = f"FAILED: {e!r}"
        note("orchestrator", **{f"exp{n}_result": str(results[n])[:2000]})
        vol.commit()
        try:
            checks = analyze_remote.remote(n, False)
            note("orchestrator", **{f"exp{n}_analysis": checks})
        except Exception as e:
            note("orchestrator", **{f"exp{n}_analysis": f"FAILED: {e!r}"})
        vol.commit()
    note("orchestrator", finished=time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()))
    vol.commit()


# ------------------------------------------------------------------ local entrypoints
@app.local_entrypoint()
def setup():
    setup_remote.remote()


@app.local_entrypoint()
def smoke_prep():
    print(prep_chunk_remote.remote(SMOKE_CHUNK))


def smoke_videos():
    """The chunk-20 videos, by split."""
    from common.data import questions
    q = questions()
    vids = set(chunk_videos(SMOKE_CHUNK))
    by = {s: sorted(set(q[(q.split == s) & q.video.isin(vids)].video)) for s in ("long_test", "medium_A", "medium_B")}
    return by


@app.function(volumes=VOLS, cpu=2.0, memory=4096, timeout=600)
def smoke_videos_remote():
    return smoke_videos()


@app.local_entrypoint()
def smoke(exp: int = 1):
    by = smoke_videos_remote.remote()
    print("smoke videos:", {k: len(v) for k, v in by.items()})
    features_remote.remote(by["long_test"] + by["medium_A"] + by["medium_B"])
    kw = {1: {"videos": by["long_test"]},
          2: {"videos": by["medium_A"][:2], "stride": 30},
          3: {"dev_videos": by["medium_B"][:2], "test_videos": by["long_test"][:2], "C": 24, "n_dev_B": 6}}[exp]
    t = time.time()
    out = EXPS[exp][1].remote(True, kw)
    print(f"exp{exp} smoke run: {out}  ({(time.time() - t) / 60:.1f} min)")
    print(json.dumps(analyze_remote.remote(exp, True), indent=1))


@app.local_entrypoint()
def launch(params: str = "{}"):
    f = modal.Function.from_name(APP, "orchestrate")
    call = f.spawn(json.loads(params))
    print("orchestrator spawned:", call.object_id)


@app.function(volumes=VOLS, cpu=1.0, memory=2048, timeout=300)
def status_remote():
    import glob
    vol.reload()
    out = {}
    for p in sorted(glob.glob("/vol/progress/*.json")):
        out[os.path.basename(p)[:-5]] = json.load(open(p))
    return out


@app.local_entrypoint()
def status():
    print(json.dumps(status_remote.remote(), indent=1, default=str))


@app.local_entrypoint()
def analyze(exp: int = 1, smoke: bool = True):
    """Re-run only the CPU analysis (and checks) for an experiment."""
    print(json.dumps(analyze_remote.remote(exp, smoke), indent=1, default=str))


@app.function(**GPU_KW, timeout=1800)
def bench_probe_remote():
    """Timing: building probe inputs on CPU vs on the GPU, and the forward pass itself."""
    import numpy as np
    import torch

    from common.data import item, questions
    from common.framestore import open_video
    from common.probe import as_keys, with_pairs
    from common.reader import Reader
    from common.selectors import uniform_grid
    from common.team_protocol import FPS
    vol.reload()
    by = smoke_videos()
    q = questions("long_test")
    r = q[q.video == by["long_test"][0]].iloc[0]
    it, v = item(r), open_video(r["video"])
    reader = Reader()
    S0 = [int(s) for s in uniform_grid(v.n_sec, 8)]
    cands = list(range(5, v.n_sec, max(1, v.n_sec // 16)))[:16]
    vids = [v.stack(as_keys(with_pairs(S0, [f]))) for f in cands]
    text = reader.chat(it["question"], it["options"], True)
    out = {}
    for dev in ("cpu", "cuda"):
        kw = {} if dev == "cpu" else {"device": "cuda"}
        t = time.time()
        for _ in range(3):
            inp = reader.proc(text=[text] * len(vids), videos=vids, fps=FPS, do_sample_frames=False, return_tensors="pt", **kw)
        out[f"build_{dev}_s"] = (time.time() - t) / 3
        out[f"pix_{dev}"] = inp["pixel_values_videos"].float().cpu()
        t = time.time()
        for _ in range(3):
            p, _ = reader.forward(inp)
        out[f"forward_{dev}_s"] = (time.time() - t) / 3
        out[f"p_{dev}"] = p
    res = {k: v for k, v in out.items() if k.endswith("_s")}
    res["pix_max_abs_diff"] = float((out["pix_cpu"] - out["pix_cuda"]).abs().max())
    res["p_max_abs_diff"] = float(np.abs(out["p_cpu"] - out["p_cuda"]).max())
    res["batch"] = len(vids)
    return res


@app.local_entrypoint()
def bench():
    print(json.dumps(bench_probe_remote.remote(), indent=1))


@app.function(volumes=VOLS, cpu=8.0, memory=32768, timeout=3600)
def verify_exp3_remote():
    """Integrity check after restarts: recompute every test selection of A and B from the final frozen
    config (and the stored probes) and compare with the frames that were actually read."""
    import numpy as np

    from common.data import questions
    from common.features import Features
    from common.paths import exp_dir
    from common.probe import as_keys, probe_signals
    from common.selectors import uniform_grid
    from common.team_protocol import read_resumable
    from exp3_new_methods.run import select_A, select_B
    vol.reload()
    d = exp_dir("exp3_new_methods", False)
    fz = json.load(open(f"{d}/frozen_config.json"))
    test = read_resumable(f"{d}/results/test_reads.jsonl")
    side = read_resumable(f"{d}/results/side.jsonl")
    probes = {s["qid"]: s for s in side if s["kind"] == "test_probe_logdet"}
    emb = np.load(f"{d}/results/hyp_emb.npz")
    hemb = {}
    for k in emb.files:
        e, q = k.split("/", 1)
        hemb.setdefault(q, {})[e] = emb[k]
    q = questions("long_test").set_index("qid")
    feats = Features()
    base = {r["qid"]: np.array(r["p"]) for r in test if r["condition"] == "uniform_8"}
    out = {"A_match": 0, "A_total": 0, "B_match": 0, "B_total": 0, "A_mismatch": [], "B_mismatch": [],
           "dup_rows": len(test) - len({(r["qid"], r["condition"]) for r in test})}
    for r in test:
        row = q.loc[r["qid"]].to_dict()
        row["qid"] = r["qid"]
        if r["condition"] == "A":
            exp = as_keys(select_A(row, feats, hemb, fz["A"]["encoder"], fz["A"]["quota"]))
            out["A_total"] += 1
            ok = exp == r["frames"]
            out["A_match"] += ok
            if not ok:
                a, b = set(exp), set(r["frames"])
                other = {}
                for e2 in ("clip", "siglip"):
                    for q2 in (False, True):
                        other[f"{e2}_{q2}"] = len(set(as_keys(select_A(row, feats, hemb, e2, q2))) & b)
                out["A_mismatch"].append({"qid": r["qid"], "shared_frames_with_frozen": len(a & b), "of": len(b),
                                          "shared_with_each_config": other})
        if r["condition"] == "B":
            T = feats.video(row["video"])["clip"].shape[0]
            S0 = [int(s) for s in uniform_grid(T, 8)]
            pr = probes[r["qid"]]
            sig = probe_signals(base[r["qid"]], np.array(pr["P"]))
            exp = as_keys(select_B(row, feats, S0, pr["pool"], sig[fz["B"]["score"]], fz["B"]["beta"]))
            out["B_total"] += 1
            ok = exp == r["frames"]
            out["B_match"] += ok
            if not ok:
                out["B_mismatch"].append(r["qid"])
    out["A_mismatch"] = out["A_mismatch"][:20]
    out["B_mismatch"] = out["B_mismatch"][:20]
    return out


@app.local_entrypoint()
def verify_exp3():
    print(json.dumps(verify_exp3_remote.remote(), indent=1))
