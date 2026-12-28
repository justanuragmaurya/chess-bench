"""Teach ashLM chess moves on one GPU. Uses ashLM's model and optimizer; only the loop and data are new.

Differences from ashLM's own fine-tuning: every row is one position (nothing packed together), and only the
move is graded. The output head runs only on the 6 answer slots, which saves memory and time.
"""
import json, math, os, time
from itertools import islice
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ashlm.model import SOFTCAP, rms_norm
from ashlm.common import COMPUTE_DTYPE
from ashlm.optim import build_optimizer
from training.encode import ANSWER

REFERENCE_BATCH = 2**19   # ashLM's learning rates were tuned for this many tokens per step


class AnswerModel(nn.Module):
    """ashLM's forward pass (ashlm.model.GPT.forward), but with logits only for the last k positions."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, idx, k: int = ANSWER):
        m = self.gpt
        cos, sin = m.cos[:, : idx.size(1)], m.sin[:, : idx.size(1)]
        x = m._smear(rms_norm(m.wte(idx).to(COMPUTE_DTYPE)), None)
        x0 = x_middle = x
        for i, block in enumerate(m.blocks):
            x = m.resid_lambdas[i].to(x.dtype) * x + m.x0_lambdas[i].to(x.dtype) * x0
            ve = m.value_embeds[str(i)](idx).to(x.dtype) if str(i) in m.value_embeds else None
            x = block(x, ve, cos, sin, m.windows[i], None)
            if i == m.config.n_layer // 2:
                x_middle = x
        x = rms_norm(x - m.backout_lambda.to(x.dtype) * x_middle)[:, -k:]
        logits = m.lm_head(x)[..., : m.config.vocab_size].float()
        return SOFTCAP * torch.tanh(logits / SOFTCAP)


def batch(x, y, idx, device):
    """Inputs (prompt + answer without its last token) and targets for the answer slots."""
    p = torch.from_numpy(x[idx].astype(np.int64))
    a = torch.from_numpy(y[idx].astype(np.int64))
    inp = torch.cat([p, a[:, :-1].clamp(min=0)], dim=1)   # ungraded slots hold token 0; nothing graded looks at them
    return inp.to(device, non_blocking=True), a.to(device, non_blocking=True)


def loss_fn(logits, targets, reduction="mean"):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1, reduction=reduction)


@torch.inference_mode()
def validate(net, x, y, size, device):
    """Loss per answer token, and how often the whole move is Stockfish's."""
    loss = tokens = right = n = 0
    for s in range(0, len(x) - size + 1, size):
        inp, tgt = batch(x, y, np.arange(s, s + size), device)
        logits = net(inp)
        loss += loss_fn(logits, tgt, "sum").item()
        tokens += (tgt >= 0).sum().item()
        right += ((logits.argmax(-1) == tgt) | (tgt < 0)).all(1).sum().item()
        n += size
    return dict(val_loss=loss / tokens, val_match=right / n)


@torch.inference_mode()
def answer(net, x, device, size=512):
    """Greedy answers, one row of 6 tokens per position. No help: illegal moves are possible."""
    out = []
    for s in range(0, len(x), size):
        ids = torch.from_numpy(x[s : s + size].astype(np.int64)).to(device)
        n = ids.size(1)
        for _ in range(ANSWER):
            ids = torch.cat([ids, net(ids, 1)[:, -1].argmax(-1, keepdim=True)], dim=1)
        out += ids[:, n:].tolist()
    return out


def batches(n, size, seed):
    """Endless batches of row numbers: every row once per pass. The same seed always gives the same order."""
    rng, order = np.random.default_rng(seed), np.empty(0, np.int64)
    while True:
        if len(order) < size:
            order = np.concatenate([order, rng.permutation(n)])
        yield order[:size]
        order = order[size:]


def save_checkpoint(path, **state):
    """Write under a temporary name first, so an interruption never leaves half a checkpoint."""
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(model, data, device, positions, epochs=1.0, batch_size=512, lr_frac=0.8, warmup=0.02, decay=0.5,
          eval_every=0, val_n=4096, max_minutes=60.0, micro=0, compile=True, max_steps=0, seed=0, ckpt=None,
          save_every=0, on_save=lambda: None, log=print):
    """One run. Returns (history, seconds per step). The model is changed in place.

    micro: positions per forward pass. A step adds up batch_size / micro of them: same update, less memory.
    ckpt: file to save progress in every save_every steps. If it exists, training continues from it, and
    max_minutes still counts the time already used."""
    micro = micro or batch_size
    assert batch_size % micro == 0
    x, y, vx, vy = data["train_x"][:positions], data["train_y"][:positions], data["val_x"][:val_n], data["val_y"][:val_n]
    tokens = batch_size * (x.shape[1] + ANSWER - 1)
    scale = lr_frac * (tokens / REFERENCE_BATCH) ** 0.5    # ashLM's rule: learning rate grows with the root of the batch
    opt = build_optimizer(model, embedding_lr=0.3 * scale, unembedding_lr=0.008 * scale, matrix_lr=0.02 * scale,
                          scalar_lr=0.5 * scale, weight_decay=0.0)
    raw = AnswerModel(model)
    net = torch.compile(raw, dynamic=False) if compile else raw
    steps = int(epochs * len(x)) // batch_size
    stop = min(steps, max_steps or steps)
    history, times, start, used, smooth = [], [], 0, 0.0, None
    settings = dict(positions=len(x), steps=steps, batch_size=batch_size, lr_frac=lr_frac, warmup=warmup, decay=decay, seed=seed)
    if ckpt and os.path.exists(ckpt):
        c = torch.load(ckpt, map_location=device, mmap=True)
        assert c["settings"] == settings, f"checkpoint is from a different run: {c['settings']} vs {settings}"
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        history, start, used, smooth = c["history"], c["step"], c["used"], c["smooth"]
        del c
        log(f"resumed at step {start} after {used / 60:.1f} minutes of training")
    order = islice(batches(len(x), batch_size, seed), start, None)
    log(f"{len(x):,} positions x {epochs} = {steps} steps of {batch_size}, learning-rate scale {scale:.3f}")
    t0 = time.time() - used
    step = start - 1
    for step in range(start, stop):
        if ckpt and save_every and step % save_every == 0 and step > start:
            t = time.time()
            save_checkpoint(ckpt, model=model.state_dict(), opt=opt.state_dict(), settings=settings, history=history,
                            step=step, used=t - t0, smooth=smooth)
            on_save()
            log(f"saved progress at step {step} in {time.time() - t:.0f}s")
        if eval_every and step % eval_every == 0:
            history.append(dict(step=step, seen=step * batch_size, **validate(raw, vx, vy, micro, device)))
            log(json.dumps(history[-1]))
        idx = next(order)
        t = time.time()
        p = step / steps
        lrm = min(1.0, (step + 1) / max(1, warmup * steps), (1 - p) / decay)
        graded, value = int((y[idx] >= 0).sum()), 0.0
        for s in range(0, batch_size, micro):
            inp, tgt = batch(x, y, idx[s : s + micro], device)
            loss = loss_fn(net(inp), tgt, "sum") / graded
            loss.backward()
            value = value + loss.detach()
        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = 0.85 + 0.10 * min(step / 300, 1)
        opt.step()
        model.zero_grad(set_to_none=True)
        value = value.item()     # also waits for the GPU, so the timing is real
        times.append(time.time() - t)
        if not math.isfinite(value):
            raise RuntimeError(f"loss is {value} at step {step}")
        smooth = value if smooth is None else 0.95 * smooth + 0.05 * value
        if step % 20 == 0 or step == stop - 1:
            log(f"step {step + 1}/{steps} loss {smooth:.3f} lr x{lrm:.2f} {1000 * times[-1]:.0f} ms")
        if time.time() - t0 > 60 * max_minutes:
            log("time limit reached: stopping early")
            break
    history.append(dict(step=step + 1, seen=(step + 1) * batch_size, train_loss=smooth, **validate(raw, vx, vy, micro, device)))
    log(json.dumps(history[-1]))
    return history, float(np.median(times[5:] or times))
