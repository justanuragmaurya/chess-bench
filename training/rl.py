"""RL for chess moves: a simplified GRPO, the same recipe as ashLM's own math RL (ashlm/rl.py).

One step: the model writes several moves for each position (temperature 1), Stockfish's table scores them, and each move
is pushed up or down by how much better it did than the model's own average for that position. One update per batch of
fresh moves, no division by the standard deviation (that would blow up trivial differences between good moves).

    reward of a legal move    1 - win probability given away (0 to 1)
    reward of an illegal one  `penalty`, negative
    variety bonus             -`variety` x log(probability of the move). Without it the model soon plays one move every
                              time, all 8 answers agree, and there is nothing left to learn from.

Guards, because ashLM's math RL collapsed twice: only the transformer's matrices learn, the learning rate is low and falls
to 0, validation picks the best model, and the run stops when validation skill drops well below the best.
"""
import json, math, time
import numpy as np
import torch
from ashlm.model import KVCache
from ashlm.optim import build_optimizer
from training.encode import ANSWER
from training.train import AnswerModel, batch, batches, loss_fn


class Table:
    """Win probability of every legal move, looked up by the answer's tokens."""

    def __init__(self, data, name):
        self.x, self.start, self.moves, self.win = (data[f"{name}_{k}"] for k in ("x", "start", "moves", "win"))

    def losses(self, i, answers):
        """Win probability each answer gives away in position i; None = illegal. Also the best move's win probability."""
        a, b = self.start[i], self.start[i + 1]
        win = {m.tobytes(): w for m, w in zip(self.moves[a:b], self.win[a:b])}
        best = float(self.win[a:b].max())
        return [None if (w := win.get(t.tobytes())) is None else best - float(w) for t in answers], best


@torch.inference_mode()
def sample(gpt, x, n, end, device, greedy=False, rows=1024, logp=False):
    """n answers per prompt: (len(x), n, ANSWER) token numbers, -1 after the end token. logp: also each answer's log
    probability, (len(x), n)."""
    out, lps = [], []
    for s in range(0, len(x), rows // n):
        ids = torch.from_numpy(x[s : s + rows // n].astype(np.int64)).to(device)
        P, T = ids.shape
        first = KVCache(gpt.config, P, T, device)
        logits = gpt(ids, kv_cache=first)[:, -1]
        cache = KVCache(gpt.config, P * n, T + ANSWER, device)       # read each prompt once, then branch
        cache.k[:, :, :T] = first.k.repeat_interleave(n, 1)
        cache.v[:, :, :T] = first.v.repeat_interleave(n, 1)
        cache.prev_embedding = first.prev_embedding.repeat_interleave(n, 0)
        cache.advance(T)
        del first
        logits = logits.repeat_interleave(n, 0)
        tokens, lp, over = [], 0.0, torch.zeros(P * n, dtype=torch.bool, device=device)
        for k in range(ANSWER):
            t = logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1)[:, 0]
            tokens.append(torch.where(over, -1, t))
            lp = lp + torch.where(over, 0.0, logits.log_softmax(-1).gather(1, t[:, None])[:, 0])
            over = over | (t == end)
            if k < ANSWER - 1:
                logits = gpt(t[:, None], kv_cache=cache)[:, -1]
        out.append(torch.stack(tokens, 1).view(P, n, ANSWER).cpu())
        lps.append(lp.view(P, n).cpu())
        del cache
    out = torch.cat(out).numpy().astype(np.int32)
    return (out, torch.cat(lps).numpy()) if logp else out


def evaluate(gpt, table, end, device):
    """Greedy moves on validation. Skill as in the benchmark: 100 = Stockfish, 0 = random legal moves."""
    lost = random = legal = big = 0
    each = []
    answers = sample(gpt, table.x, 1, end, device, greedy=True)
    for i, a in enumerate(answers):
        (l,), best = table.losses(i, a)
        legal += l is not None
        l = best if l is None else l
        lost += l
        each.append(round(l, 4))
        big += l >= 0.2
        random += best - float(table.win[table.start[i] : table.start[i + 1]].mean())
    n = len(answers)
    return dict(skill=100 * (1 - lost / random), legal=legal / n, blunders=big / n, each=each)


def judge(gpt, data, end, device):
    """Validation skill as the benchmark mixes it: a quarter tactics (if there is a tactical set), the rest ordinary."""
    r = evaluate(gpt, Table(data, "val"), end, device)
    if "tac_x" in data:
        t = evaluate(gpt, Table(data, "tac"), end, device)
        r.update(general=r["skill"], tactics=t["skill"], skill=0.75 * r["skill"] + 0.25 * t["skill"], each_tactics=t["each"])
    return r


def pushes(table, idx, answers, penalty, bonus=None):
    """Training rows: each different sampled answer once, with its total push. Also the average reward and legal rate.
    bonus: extra reward per answer, not counted in the reported reward."""
    rows, ys, ws, total, legal = [], [], [], 0.0, 0
    for j, (i, group) in enumerate(zip(idx, answers)):
        ls, _ = table.losses(i, group)
        r = np.array([penalty if l is None else 1 - l for l in ls])
        total += r.mean()
        legal += sum(l is not None for l in ls) / len(ls)
        r = r if bonus is None else r + bonus[j]
        weight = {}
        for t, a in zip(group, r - r.mean()):
            weight[t.tobytes()] = weight.get(t.tobytes(), 0.0) + a / (len(r) - 1)    # n-1: the mean includes the answer itself
        for t, w in weight.items():
            if abs(w) > 1e-3:
                rows.append(i); ys.append(np.frombuffer(t, np.int32)); ws.append(w)
    return np.array(rows, np.int64), np.array(ys, np.int32).reshape(-1, ANSWER), np.array(ws, np.float32), total / len(idx), legal / len(idx)


def rl(model, data, end, device, steps, positions=256, samples=8, lr_frac=0.02, penalty=-0.5, variety=0.0, warmup=10, eval_every=100,
       max_minutes=10.0, micro=256, net=None, seed=0, drop=10.0, on_best=lambda m: None, log=print):
    """Changes the model in place and leaves the best version in it. Returns the history (validation and training rows)."""
    train = Table(data, "train")
    model.requires_grad_(False)
    model.blocks.requires_grad_(True)
    opt = build_optimizer(model, matrix_lr=0.02 * lr_frac, weight_decay=0.0)
    opt.param_groups = [g for g in opt.param_groups if g["kind"] == "muon"]
    net = net or AnswerModel(model)
    torch.manual_seed(seed)
    order, history, t0 = batches(len(train.x), positions, seed), [], time.time()

    def check(step):
        history.append(dict(step=step, minutes=round((time.time() - t0) / 60, 2), **judge(model, data, end, device)))
        log(json.dumps({k: v for k, v in history[-1].items() if not k.startswith("each")}))     # each: win probability lost per position
        return history[-1]["skill"]

    best, best_step = check(0), 0
    keep = [p.detach().clone() for p in model.blocks.parameters()]
    reward = ok = used = spread = None
    for step in range(steps):
        t = time.time()
        idx = next(order)
        answers, lp = sample(model, train.x[idx], samples, end, device, logp=True)
        rows, ys, ws, r, l = pushes(train, idx, answers, penalty, -variety * lp if variety else None)
        t_sample = time.time() - t
        for s in range(0, len(rows), micro):
            part = np.arange(s, s + micro)
            w = np.where(part < len(rows), ws[np.minimum(part, len(rows) - 1)], 0)     # filler rows keep the shape fixed
            part = np.minimum(part, len(rows) - 1)
            inp, tgt = batch(train.x[rows], ys, part, device)
            nll = loss_fn(net(inp), tgt, "none").view(tgt.shape).sum(1)
            ((nll * torch.from_numpy(w.astype(np.float32)).to(device)).sum() / positions).backward()
        if len(rows):
            for g in opt.param_groups:
                g["lr"] = g["initial_lr"] * min(1.0, (step + 1) / warmup) * (1 - step / steps)
            opt.step()
            model.zero_grad(set_to_none=True)
        mix = lambda old, new: new if old is None else 0.95 * old + 0.05 * new
        reward, ok, used = mix(reward, r), mix(ok, l), mix(used, len(rows))
        spread = mix(spread, -float(lp.mean()))
        if not math.isfinite(float(r)):
            raise RuntimeError(f"reward is {r} at step {step}")
        if step % 20 == 0:
            log(f"step {step + 1}/{steps} reward {reward:.4f} legal {ok:.3f} rows {used:.0f} variety {spread:.2f} "
                f"sample {t_sample:.2f}s all {time.time() - t:.2f}s")
        late = time.time() - t0 > 60 * max_minutes
        if (step + 1) % eval_every == 0 or step == steps - 1 or late:
            history_reward = dict(reward=round(reward, 4), sampled_legal=round(ok, 4), variety=round(spread, 3))
            skill = check(step + 1)
            history[-1].update(history_reward)
            if skill > best:
                best, best_step = skill, step + 1
                for k, p in zip(keep, model.blocks.parameters()):
                    k.copy_(p.detach())
                on_best(model)
            if skill < best - drop:
                log("validation skill collapsed: stopping")
                break
        if late:
            log("time limit reached: stopping early")
            break
    with torch.no_grad():
        for k, p in zip(keep, model.blocks.parameters()):
            p.copy_(k)
    log(f"best validation skill {best:.1f} at step {best_step}")
    return history, best_step
