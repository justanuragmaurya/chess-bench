"""Needs torch: run with ashLM's Python (see README). Skipped otherwise."""
import os
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("ashlm")
import numpy as np
from ashlm.tokenizer import Tokenizer
from training.encode import ANSWER, Encoder
from training.encode_rl import pack
from training.rl import Table, evaluate, pushes, rl, sample
from training.train import answer, AnswerModel
from test_train import tiny

enc = Encoder(Tokenizer.load(os.environ["ASHLM_TOKENIZER"]), "fen")
A = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQq d6 0 1"
B = "8/P6k/8/8/8/8/8/K7 w - - 0 1"
ROWS = [dict(fen=A, moves={"e1g1": 0.6, "e5d6": 0.5, "a1a8": 0.1}), dict(fen=B, moves={"a7a8q": 1.0, "a7a8n": 0.5, "a1b1": 0.9})]


def data():
    p = pack(enc, ROWS)
    return {f"{n}_{k}": v for n in ("train", "val") for k, v in p.items()}


def test_table():
    t = Table(data(), "val")
    a = np.array([enc.answer(m) for m in ("e1g1", "a1a8", "e1h1")], np.int32)
    ls, best = t.losses(0, a)
    assert best == pytest.approx(0.6) and ls[0] == 0 and ls[1] == pytest.approx(0.5) and ls[2] is None
    assert t.losses(1, np.array([enc.answer("a7a8n")], np.int32))[0][0] == pytest.approx(0.5)


def test_cached_sampling_matches_plain_answers():
    m, x = tiny(), data()["val_x"]
    plain = answer(AnswerModel(m), x, "cpu")
    fast = sample(m, x, 3, enc.end, "cpu", greedy=True)
    for p, f in zip(plain, fast):
        n = p.index(enc.end) + 1 if enc.end in p else ANSWER
        assert all(list(r[:n]) == p[:n] and (r[n:] == -1).all() for r in f)


def test_pushes():
    t = Table(data(), "train")
    g = np.array([[enc.answer(m) for m in ("e1g1", "e1g1", "a1a8", "e1h1")]], np.int32)
    rows, ys, ws, reward, legal = pushes(t, [0], g, -0.5)
    assert len(rows) == 2 and legal == 0.75 and reward == pytest.approx((1 + 1 + 0.5 - 0.5) / 4)
    by = {enc.decode([k for k in y if k >= 0]): w for y, w in zip(ys, ws)}
    assert by["e1g1"] == pytest.approx(1 / 3) and "a1a8" not in by       # exactly average: no push
    assert by["e1h1"] == pytest.approx(-1 / 3)
    same = np.repeat(g[:, :1], 4, 1)
    assert len(pushes(t, [0], same, -0.5)[0]) == 0        # all answers equal: nothing to learn


def test_log_probability_and_variety_bonus():
    from training.train import batch, loss_fn
    m, d = tiny(), data()
    a, lp = sample(m, d["val_x"], 4, enc.end, "cpu", logp=True)
    for i in range(2):
        inp, tgt = batch(np.repeat(d["val_x"][i : i + 1], 4, 0), a[i], np.arange(4), "cpu")
        nll = loss_fn(AnswerModel(m)(inp), tgt, "none").view(tgt.shape).sum(1)
        assert np.allclose(lp[i], -nll.detach().numpy(), atol=1e-3)
    t = Table(d, "train")
    g = np.array([[enc.answer(m) for m in ("e1g1", "e1g1", "e1g1", "e5d6")]], np.int32)
    w = lambda b: dict(zip([y[1] for y in pushes(t, [0], g, -0.5, b)[1].tolist()], pushes(t, [0], g, -0.5, b)[2]))
    rare = enc.answer("e5d6")[1]
    assert w(None)[rare] < 0 < w(np.array([[0.0, 0, 0, 0.3]]))[rare]      # a rare move can win with a big enough bonus


def test_learns_better_moves_and_freezes_the_rest():
    from training.train import train
    m, d = tiny(), data()
    y = np.array([enc.answer("a1a8"), enc.answer("a1b1")], np.int32)       # warm up on mediocre moves
    y2 = np.array([enc.answer("e1g1"), enc.answer("a7a8q")], np.int32)
    s = dict(train_x=np.concatenate([d["train_x"]] * 2), train_y=np.concatenate([y, y2]))
    s.update(val_x=s["train_x"], val_y=s["train_y"])
    train(m, s, "cpu", 4, epochs=60, batch_size=4, lr_frac=40, compile=False, val_n=4, log=lambda *_: None)
    frozen = {k: v.clone() for k, v in m.state_dict().items() if not k.startswith("blocks")}
    p0 = np.mean([l is not None and l < 0.05 for i, g in enumerate(sample(m, d["val_x"], 200, enc.end, "cpu")) for l in Table(d, "val").losses(i, g)[0]])
    rl(m, d, enc.end, "cpu", steps=40, positions=2, samples=16, lr_frac=0.1, eval_every=20, micro=16, drop=1e9, log=lambda *_: None)
    p1 = np.mean([l is not None and l < 0.05 for i, g in enumerate(sample(m, d["val_x"], 200, enc.end, "cpu")) for l in Table(d, "val").losses(i, g)[0]])
    print(p0, p1)
    assert p1 > p0 + 0.1 or p1 > 0.95
    assert all(torch.equal(v, m.state_dict()[k]) for k, v in frozen.items())


def test_judge_mixes_tactics_like_the_benchmark():
    from training.rl import judge
    m, d = tiny(), data()
    d.update({f"tac_{k}": d[f"val_{k}"] for k in ("x", "start", "moves", "win")})
    r = judge(m, d, enc.end, "cpu")
    assert r["skill"] == pytest.approx(0.75 * r["general"] + 0.25 * r["tactics"]) and r["general"] == r["tactics"]
