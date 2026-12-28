"""Positions and moves as ashLM tokens, in two board formats. Run once per format (free, on the Mac):

    PYTHONPATH=.:<ashLM repo> <ashLM repo>/.venv/bin/python -m training.encode squares <folder with tokenizer.tiktoken>

A row is a fixed-length prompt, then the answer:
    prompt  [bos] board, side to move, castling, en passant [assistant_start]     (padded on the left with bos)
    answer  the move's 4 or 5 tokens [assistant_end]                              (padded on the right with -1)

Formats:
    squares  one token per square (a8, b8 ... h1, "." = empty), then 7 tokens of state. Always the same length, so
             each square always sits at the same place.
    fen      the FEN text as the tokenizer happens to cut it, without move counters.
"""
import json, sys
from pathlib import Path
import numpy as np

ANSWER = 6                              # 5 move tokens at most, plus the end token
PROMPT = dict(squares=73, fen=72)       # longest prompt, including bos and assistant_start
ROOT = Path(__file__).resolve().parent.parent


def squares_text(fen):
    """71 characters: 64 squares, side to move, 4 castling slots, 2 for the en-passant square."""
    place, turn, castling, ep = fen.split()[:4]
    for n in "12345678":
        place = place.replace(n, "." * int(n))
    rights = "".join(c if c in castling else "-" for c in "KQkq")
    return place.replace("/", "") + turn + rights + (ep if ep != "-" else "--")


class Encoder:
    def __init__(self, tok, fmt):
        self.tok, self.fmt, self.length = tok, fmt, PROMPT[fmt]
        self.start, self.end = tok.special_id("<|assistant_start|>"), tok.special_id("<|assistant_end|>")
        self.char = {c: self._one(c) for c in ".pnbrqkPNBRQKw-abcdefgh12345678"}

    def _one(self, c):
        ids = self.tok.encode(c)
        assert len(ids) == 1, c
        return ids[0]

    def prompt(self, fen):
        if self.fmt == "squares":
            ids = [self.char[c] for c in squares_text(fen)]
        else:
            ids = self.tok.encode(" ".join(fen.split()[:4]))
        ids = [self.tok.bos_id] + ids + [self.start]
        assert len(ids) <= self.length, (len(ids), fen)
        return [self.tok.bos_id] * (self.length - len(ids)) + ids

    def answer(self, move):
        ids = [self.char[c] for c in move] + [self.end]
        return ids + [-1] * (ANSWER - len(ids))

    def decode(self, ids):
        ids = [int(i) for i in ids]
        return self.tok.decode(ids[: ids.index(self.end)] if self.end in ids else ids)


def main():
    from ashlm.tokenizer import Tokenizer
    fmt, enc = sys.argv[1], None
    enc = Encoder(Tokenizer.load(sys.argv[2]), fmt)
    out = {}
    for name in ("train", "val"):
        rows = [json.loads(l) for l in open(ROOT / f"data/{name}.jsonl")]
        if fmt == "fen":   # a few odd positions can be cut into more tokens than fit
            keep = [r for r in rows if len(enc.tok.encode(" ".join(r["fen"].split()[:4]))) <= enc.length - 2]
            print(f"{name}: {len(rows) - len(keep)} too long, dropped")
            rows = keep
        out[name + "_x"] = np.array([enc.prompt(r["fen"]) for r in rows], dtype=np.uint16)
        out[name + "_y"] = np.array([enc.answer(r["move"]) for r in rows], dtype=np.int32)
        print(name, out[name + "_x"].shape)
        if name == "val":
            (ROOT / f"data/val_{fmt}.json").write_text(json.dumps([[r["fen"], r["move"]] for r in rows]))
    bench = [json.loads(l)["fen"] for l in open(ROOT / "data/positions.jsonl")]
    out["bench_x"] = np.array([enc.prompt(f) for f in bench], dtype=np.uint16)
    np.savez_compressed(ROOT / f"data/{fmt}.npz", **out)


if __name__ == "__main__":
    main()
