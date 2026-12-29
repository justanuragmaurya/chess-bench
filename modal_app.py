"""Chess training on Modal. Every GPU job has a hard time limit, so a stuck run cannot spend the budget.

    export ASHLM_REPO=<ashLM repo>
    uv run --with modal modal run modal_app.py::upload --fmt squares
    uv run --with modal modal run modal_app.py::speed
    uv run --with modal modal run modal_app.py::train --fmt squares --positions 100000 --epochs 3 --label sq-100k

The base model is read from the existing "ashlm" volume, mounted read-only. Ours go to "chess-ashlm".
"""
import json, os, time
from pathlib import Path
import modal

HERE = Path(__file__).parent
ASHLM = os.environ.get("ASHLM_REPO", "/root/ashlm_repo")
PRICE = {"H100": 4.61, "A100": 2.51, "L40S": 2.31}   # $/hour with 4 cores and 16 GiB, from PLAN.md

app = modal.App("chess-ashlm")
volume = modal.Volume.from_name("chess-ashlm", create_if_missing=True)
base = modal.Volume.from_name("ashlm").read_only()
image = (
    modal.Image.debian_slim(python_version="3.12").apt_install("build-essential")
    .uv_sync(uv_project_dir=ASHLM)
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": "/root/chess:/root/ashlm_repo", "PYTORCH_ALLOC_CONF": "expandable_segments:True",
          "TORCHINDUCTOR_CACHE_DIR": "/vol/torch_cache"})
    .add_local_dir(f"{ASHLM}/ashlm", "/root/ashlm_repo/ashlm", ignore=["**/__pycache__"])
    .add_local_dir(str(HERE / "training"), "/root/chess/training", ignore=["**/__pycache__"])
)
common = dict(image=image, volumes={"/vol": volume, "/base": base}, cpu=4, memory=16384)


def load(fmt, start=None):
    """ashLM-base and our data. start: one of our own saved models instead of the base weights."""
    import numpy as np, torch
    from ashlm import checkpoint
    from ashlm.tokenizer import Tokenizer
    from training.encode import Encoder
    torch.set_float32_matmul_precision("high")
    d = "/base/ashlm/checkpoints/base/d26"
    model, _ = checkpoint.load_model(d, checkpoint.latest_step(d), device="cuda")
    if start:
        model.load_state_dict(torch.load(f"/vol/{start}.pt", map_location="cpu", mmap=True))
    with np.load(f"/vol/{fmt}.npz") as z:
        data = {k: z[k] for k in z.files}
    return model, data, Encoder(Tokenizer.load("/base/ashlm/tokenizer"), "squares" if fmt == "squares" else "fen")


def _speed(gpu, batches, micro):
    import torch
    from training.train import train
    t0 = time.time()
    model, data, _ = load("squares")
    out = dict(gpu=gpu, name=torch.cuda.get_device_name(), load_s=round(time.time() - t0), runs=[])
    for b in batches:
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        _, sec = train(model, data, "cuda", 1_000_000, batch_size=b, micro=micro, max_steps=30, val_n=micro, max_minutes=3)
        out["runs"].append(dict(batch=b, positions_per_s=round(b / sec), ms=round(1000 * sec), wall_s=round(time.time() - t),
                                usd_per_1M=round(PRICE[gpu] / 3600 * 1e6 * sec / b, 2),
                                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1)))
    volume.commit()
    out["job_usd"] = round(PRICE[gpu] / 3600 * (time.time() - t0), 3)
    return out


@app.function(gpu="H100", timeout=8 * 60, **common)
def speed_h100(batches, micro):
    return _speed("H100", batches, micro)


@app.function(gpu="A100", timeout=8 * 60, **common)
def speed_a100(batches, micro):
    return _speed("A100", batches, micro)


@app.function(gpu="L40S", timeout=8 * 60, **common)
def speed_l40s(batches, micro):
    return _speed("L40S", batches, micro)


def _owner(label):
    """Which call wrote the checkpoint. If Modal moves a job to another machine, the same call starts again and
    may simply continue; a different call must ask for it."""
    p = Path(f"/vol/{label}.owner")
    return p.read_text() if p.exists() else None


def _train(gpu, fmt, label, save, resume=False, start=None, **kw):
    import torch
    from training.train import AnswerModel, answer, train
    t0 = time.time()
    model, data, enc = load(fmt, start)
    ckpt = f"/vol/{label}.ckpt"
    if os.path.exists(ckpt) and not resume and modal.current_function_call_id() != _owner(label):
        raise RuntimeError(f"{ckpt} exists: pass --resume to continue it, or use another label")
    Path(f"/vol/{label}.owner").write_text(modal.current_function_call_id())
    volume.commit()
    history, sec = train(model, data, "cuda", ckpt=ckpt, on_save=volume.commit, **kw)
    net = AnswerModel(model)
    result = dict(label=label, fmt="fen" if fmt != "squares" else fmt, data=fmt, start=start, gpu=gpu, args=kw, history=history, seconds_per_step=sec,
                  val=[enc.decode(r) for r in answer(net, data["val_x"][:2000], "cuda")],
                  bench=[enc.decode(r) for r in answer(net, data["bench_x"], "cuda")])
    if save:
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, f"/vol/{label}.pt")
    for end in ("ckpt", "owner"):      # finished: the progress file (about 12 GB) is no longer needed
        Path(f"/vol/{label}.{end}").unlink(missing_ok=True)
    result["job_usd"] = round(PRICE[gpu] / 3600 * (time.time() - t0), 3)
    Path(f"/vol/{label}.json").write_text(json.dumps(result))
    volume.commit()
    return result


@app.function(gpu="H100", timeout=14 * 60, **common)      # raise for longer runs: this is the spending limit
def rl_h100(start, runs, label, save, compare=()):
    """RL from a saved model, one run after another in the same job (each starts from the saved model again)."""
    import numpy as np, torch
    from training.rl import judge, rl
    from training.train import AnswerModel, answer
    t0 = time.time()
    model, data, enc = load("fen")
    weights = torch.load(f"/vol/{start}.pt", map_location="cpu", mmap=True)
    with np.load("/vol/rl.npz") as z:
        moves = {k: z[k] for k in z.files}
    others = {}
    for name in compare:      # older models on the same validation positions
        model.load_state_dict(torch.load(f"/vol/{name}.pt", map_location="cpu", mmap=True))
        others[name] = judge(model, moves, enc.end, "cuda")
        print(name, json.dumps({k: v for k, v in others[name].items() if not k.startswith("each")}))
    net, out = torch.compile(AnswerModel(model), dynamic=False), []
    saved = [time.time()]

    def keep(m, wait=600):      # the best model so far, at most every 10 minutes: a save costs GPU time
        if time.time() - saved[0] > wait:
            torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"/vol/{label}.pt")
            volume.commit()
            saved[0] = time.time()

    for kw in runs:
        model.load_state_dict(weights)
        print("run", json.dumps(kw))
        t = time.time()
        history, best = rl(model, moves, enc.end, "cuda", net=net, on_best=keep if save else lambda m: None, **kw)
        out.append(dict(args=kw, history=history, best_step=best, minutes=round((time.time() - t) / 60, 1),
                        peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1)))
        Path(f"/vol/{label}.json").write_text(json.dumps(dict(label=label, start=start, runs=out)))
        volume.commit()
    result = dict(label=label, start=start, fmt="fen", gpu="H100", runs=out, others=others)
    if save:
        keep(model, wait=-1)      # rl() leaves the best version in the model
    if save:      # only the final run sees the benchmark: settings are chosen on validation
        result.update(history=[dict(val_loss=float("nan"))], **{k: [enc.decode([i for i in r if i >= 0]) for r in answer(AnswerModel(model), x, "cuda")]
                      for k, x in (("val", data["val_x"][:2000]), ("bench", data["bench_x"]))})
    result["job_usd"] = round(PRICE["H100"] / 3600 * (time.time() - t0), 3)
    Path(f"/vol/{label}.json").write_text(json.dumps(result))
    volume.commit()


@app.function(gpu="H100", timeout=95 * 60, **common)
def train_h100(**kw):
    return _train("H100", **kw)


@app.function(gpu="A100", timeout=60 * 60, **common)
def train_a100(**kw):
    return _train("A100", **kw)


@app.function(gpu="L40S", timeout=60 * 60, **common)
def train_l40s(**kw):
    return _train("L40S", **kw)


@app.local_entrypoint()
def upload(fmt: str):
    with volume.batch_upload(force=True) as b:
        b.put_file(str(HERE / f"data/{fmt}.npz"), f"/{fmt}.npz")


@app.local_entrypoint()
def rl(label: str, runs: str, start: str = "ashlm-5m-fen", save: bool = False, compare: str = ""):
    """runs: a JSON list of settings for training.rl.rl, e.g. '[{"steps": 200, "lr_frac": 0.02}]'"""
    print("started", label, rl_h100.spawn(start=start, runs=json.loads(runs), label=label, save=save,
                                              compare=[c for c in compare.split(",") if c]).object_id)


@app.local_entrypoint()
def speed(batches: str = "512,1024", micro: int = 256, gpus: str = "h100,a100,l40s"):
    fs = dict(h100=speed_h100, a100=speed_a100, l40s=speed_l40s)
    calls = [(g, fs[g].spawn([int(b) for b in batches.split(",")], micro)) for g in gpus.split(",")]
    for g, c in calls:
        try:
            print(json.dumps(c.get()))
        except Exception as e:
            print(g, "FAILED", repr(e)[:500])


@app.local_entrypoint()
def train(fmt: str, positions: int, label: str, epochs: float = 1.0, batch_size: int = 512, lr_frac: float = 0.8,
          eval_every: int = 0, max_minutes: float = 30.0, micro: int = 256, gpu: str = "h100", save: bool = False,
          save_every: int = 0, max_steps: int = 0, resume: bool = False, start: str = "", decay: float = 0.5):
    f = dict(h100=train_h100, a100=train_a100, l40s=train_l40s)[gpu]
    # spawn, not remote: with remote, a dropped connection on this machine cancels the job, even with --detach.
    call = f.spawn(fmt=fmt, label=label, save=save, positions=positions, epochs=epochs, batch_size=batch_size,
                   lr_frac=lr_frac, eval_every=eval_every, max_minutes=max_minutes, micro=micro,
                   save_every=save_every, max_steps=max_steps, resume=resume, start=start or None, decay=decay)
    print("started", label, call.object_id, "- needs `modal run --detach`; then fetch the result with:")
    print(f"  modal volume get chess-ashlm {label}.json data/runs/")
