"""Grade a finished run on the Mac, for free: legal rate on validation, and the benchmark in its usual format.

    uv run python -m training.grade data/runs/sq-100k.json

Writes results/<label>.jsonl, so `python -m chessbench report` lists the run next to the frontier models. The model
answered in its own board format, not the frontier models' text prompt.
"""
import json, math, sys
import chess
from chessbench.core import RESULTS, ROOT, bench_id, load_positions, parse_move


def legal(fen, text):
    """Exact text match. (`move in board.legal_moves` would also accept king-takes-rook castling, e1h1.)"""
    return text in {m.uci() for m in chess.Board(fen).legal_moves}


def main():
    for path in sys.argv[1:]:
        r = json.loads(open(path).read())
        val = json.loads((ROOT / f"data/val_{r['fmt']}.json").read_text())[: len(r["val"])]
        ok = [legal(f, t) for (f, _), t in zip(val, r["val"])]
        same = [t == m for (_, m), t in zip(val, r["val"])]
        n, p = len(ok), sum(ok) / len(ok)
        print(f"{r['label']}: validation legal {p:.1%} (+/- {196 * math.sqrt(p * (1 - p) / n):.1f}), "
              f"Stockfish's move {sum(same) / n:.1%}, loss {r['history'][-1]['val_loss']:.3f}, ${r['job_usd']}")
        rows = [dict(id=q["id"], bench=bench_id(), run=r["label"], move=parse_move("MOVE: " + t), seconds=0,
                     text="MOVE: " + t, status="ok") for q, t in zip(load_positions(), r["bench"])]
        (RESULTS / f"{r['label']}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))


if __name__ == "__main__":
    main()
