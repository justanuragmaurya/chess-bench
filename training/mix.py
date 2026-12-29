"""Training rows for the tactics run: half puzzles, half ordinary positions. Writes data/tactics.npz.

    PYTHONPATH=.:<ashLM repo> <ashLM repo>/.venv/bin/python -m training.mix <folder with tokenizer.tiktoken> <puzzle rows> <ordinary rows>

Ordinary positions keep the rest of its chess from fading: first those after the 5M the model already saw, then a share of
the old ones. Validation and benchmark rows are copied from data/fen.npz, so results stay comparable.
"""
import json, sys
from itertools import islice
import numpy as np
from training.encode import ROOT, Encoder

SEEN = 5_000_000


def encode(enc, lines, n):
    x, y = np.empty((n, enc.length), np.uint16), np.empty((n, 6), np.int32)
    i = -1
    for i, line in enumerate(islice(lines, n)):
        r = json.loads(line)
        x[i], y[i] = enc.prompt(r["fen"]), enc.answer(r["move"])
    return x[: i + 1], y[: i + 1]


def main():
    from ashlm.tokenizer import Tokenizer
    enc, puzzles, ordinary = Encoder(Tokenizer.load(sys.argv[1]), "fen"), int(sys.argv[2]), int(sys.argv[3])
    px, py = encode(enc, open(ROOT / "data/tac_train.jsonl"), puzzles)
    nx, ny = encode(enc, islice(open(ROOT / "data/train.jsonl"), SEEN, None), ordinary)
    with np.load(ROOT / "data/fen.npz") as z:
        old = ordinary - len(nx)
        ox, oy = z["train_x"][:old], z["train_y"][:old]
        rest = {k: z[k] for k in ("val_x", "val_y", "bench_x")}
    print(f"{len(px):,} puzzle rows, {len(nx):,} new ordinary rows, {len(ox):,} seen before")
    x, y = np.concatenate([px, nx, ox]), np.concatenate([py, ny, oy])
    p = np.random.default_rng(0).permutation(len(x))
    np.savez_compressed(ROOT / "data/tactics.npz", train_x=x[p], train_y=y[p], **rest)
    print("total", f"{len(x):,}")


if __name__ == "__main__":
    main()
