"""Needs torch: run with ashLM's Python (see README). Skipped otherwise."""
import os
import pytest
torch = pytest.importorskip("torch")
pytest.importorskip("ashlm")
import numpy as np
from ashlm.model import GPT, ModelConfig
from ashlm.tokenizer import Tokenizer
from training.encode import ANSWER, Encoder, squares_text
from training.train import AnswerModel, answer, batch, train

FEN = "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQq d6 0 1"
tok = Tokenizer.load(os.environ["ASHLM_TOKENIZER"])


def tiny():
    torch.manual_seed(0)
    m = GPT(ModelConfig(n_layer=4, n_embd=128, n_head=1, n_kv_head=1, sequence_len=256))
    m.init_weights()
    for b in m.blocks:   # fresh models start with silent layers; wake them so the comparison means something
        torch.nn.init.normal_(b.attn.c_proj.weight, std=0.02)
        torch.nn.init.normal_(b.mlp.c_proj.weight, std=0.02)
    return m


def test_squares_text():
    s = squares_text(FEN)
    assert len(s) == 71 and s[0] == "r" and s[7] == "r" and s[63] == "R" and s[60] == "K" and s[64:] == "wKQ-qd6"
    assert s[3 * 8 + 3] == "p" and s[3 * 8 + 4] == "P"


@pytest.mark.parametrize("fmt", ["squares", "fen"])
def test_round_trip(fmt):
    e = Encoder(tok, fmt)
    assert len(e.prompt(FEN)) == e.length and e.prompt(FEN)[-1] == e.start
    for mv in ("e1g1", "a7a8q"):
        a = e.answer(mv)
        assert len(a) == ANSWER and e.decode([t for t in a if t >= 0]) == mv


def test_forward_matches_ashlm():
    m, ids = tiny(), torch.randint(0, 30000, (2, 78))
    assert torch.allclose(AnswerModel(m)(ids), m(ids)[:, -ANSWER:], atol=1e-5)


def test_learns_and_answers():
    e = Encoder(tok, "squares")
    fens = [FEN, "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", "4k3/4p3/8/8/8/8/8/4K3 b - - 0 1", "8/P7/8/8/8/8/k7/2K5 w - - 0 1"]
    moves = ["e1g1", "e2e4", "e7e5", "a7a8q"]
    x = np.array([e.prompt(f) for f in fens], np.uint16)
    y = np.array([e.answer(m) for m in moves], np.int32)
    d = dict(train_x=x, train_y=y, val_x=x, val_y=y)
    m = tiny()
    hist, _ = train(m, d, "cpu", 4, epochs=80, batch_size=4, lr_frac=8, compile=False, log=lambda *_: None)
    assert hist[-1]["val_match"] == 1.0
    assert [e.decode(r) for r in answer(AnswerModel(m), x, "cpu")] == moves


def test_resume_gives_the_same_model(tmp_path):
    rng = np.random.default_rng(0)
    d = dict(train_x=rng.integers(0, 30000, (40, 20)).astype(np.uint16), train_y=rng.integers(0, 30000, (40, ANSWER)).astype(np.int32))
    d.update(val_x=d["train_x"][:4], val_y=d["train_y"][:4])
    kw = dict(epochs=2, batch_size=4, compile=False, eval_every=5)
    a, b, ck, logs = tiny(), tiny(), str(tmp_path / "c.pt"), []
    ha, _ = train(a, d, "cpu", 40, log=logs.append, **kw)
    train(b, d, "cpu", 40, ckpt=ck, save_every=6, max_steps=15, log=logs.append, **kw)     # "crashes" at 15, saved at 12
    fresh = tiny()
    hb, _ = train(fresh, d, "cpu", 40, ckpt=ck, save_every=6, log=logs.append, **kw)
    assert any("resumed at step 12" in str(l) for l in logs)
    for p, q in zip(a.parameters(), fresh.parameters()):
        assert torch.equal(p, q)
    assert [h["step"] for h in ha] == [h["step"] for h in hb] and ha[-1]["val_loss"] == hb[-1]["val_loss"]
    with pytest.raises(AssertionError):      # settings changed: refuse to mix two runs
        train(tiny(), d, "cpu", 40, ckpt=ck, log=logs.append, **{**kw, "lr_frac": 0.1})


def test_small_pieces_give_the_same_update():
    rng = np.random.default_rng(0)
    d = dict(train_x=rng.integers(0, 30000, (8, 20)).astype(np.uint16), train_y=rng.integers(0, 30000, (8, ANSWER)).astype(np.int32))
    d["train_y"][:3, -1] = -1     # answers of different lengths must still count equally
    d.update(val_x=d["train_x"], val_y=d["train_y"])
    a, b = tiny(), tiny()
    train(a, d, "cpu", 8, epochs=2, batch_size=8, compile=False, log=lambda *_: None)
    train(b, d, "cpu", 8, epochs=2, batch_size=8, micro=2, compile=False, log=lambda *_: None)
    for p, q in zip(a.parameters(), b.parameters()):
        assert torch.allclose(p, q, atol=2e-4)
