"""Scored positions (training/score.py) as arrays for RL: writes data/rl.npz.

    PYTHONPATH=.:<ashLM repo> <ashLM repo>/.venv/bin/python -m training.encode_rl <folder with tokenizer.tiktoken>

For train_ and val_: x (prompts), and for the moves of position i the rows start[i]:start[i+1] of moves (answer tokens)
and win (win probability). Training positions where even a random legal move costs little are left out: they teach nothing.
"""
import json, sys
import numpy as np
from training.encode import ROOT, Encoder

STAKES = 0.03       # a random legal move must give away at least this much win probability


def pack(enc, rows):
    start = np.cumsum([0] + [len(r["moves"]) for r in rows])
    return dict(x=np.array([enc.prompt(r["fen"]) for r in rows], np.uint16), start=start,
                moves=np.array([enc.answer(m) for r in rows for m in r["moves"]], np.int32),
                win=np.array([w for r in rows for w in r["moves"].values()], np.float32))


def stakes(r):
    v = r["moves"].values()
    return max(v) - sum(v) / len(v)


def main():
    from ashlm.tokenizer import Tokenizer
    enc, out = Encoder(Tokenizer.load(sys.argv[1]), "fen"), {}
    files = dict(train=["train"], val=["val"])
    if (ROOT / "data/rl_tac_train.jsonl").exists():      # tactics too: mixed into training, a validation set of their own
        files.update(train=["train", "tac_train"], tac=["tac_val"])
    for name in files:
        rows = [json.loads(l) for f in files[name] for l in open(ROOT / f"data/rl_{f}.jsonl")]
        n = len(rows)
        if name == "train":
            rows = [r for r in rows if stakes(r) >= STAKES]
        print(f"{name}: {len(rows):,} of {n:,} scored positions kept")
        out.update({f"{name}_{k}": v for k, v in pack(enc, rows).items()})
    np.savez_compressed(ROOT / "data/rl.npz", **out)


if __name__ == "__main__":
    main()
