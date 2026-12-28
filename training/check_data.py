"""Check data/train.jsonl and data/val.jsonl: leaks, legality, mix, and the quality of the moves (about a minute).

Quality: Stockfish scores every legal move in 160 validation positions (1M nodes, as in the benchmark), and
we see how much win probability the stored move gives away. The benchmark's own noise is 0.25% on average.
"""
import json, random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import chess
from chessbench import generate
from chessbench.core import ROOT, load_positions
from training.data import benchmark_keys, fast_key


def loss(row):
    s = generate.score_moves(chess.Board(row["fen"]), 1_000_000)
    return max(s.values()) - s[row["move"]]


def kind(fen):
    n = sum(c.isalpha() for c in fen.split()[0])
    return "up to 10 pieces" if n <= 10 else "11-20 pieces" if n <= 20 else "21-28 pieces" if n <= 28 else "29-32 pieces"


def main():
    keys, held, exact = {}, benchmark_keys(), {fast_key(p["fen"]) for p in load_positions()}
    for name in ("train", "val"):
        rows = [json.loads(l) for l in open(ROOT / f"data/{name}.jsonl")]
        keys[name] = {fast_key(r["fen"]) for r in rows}
        n, mix = len(rows), Counter(kind(r["fen"]) for r in rows)
        print(f"{name}: {n:,} positions, {n - len(keys[name]):,} mirror-image repeats, "
              f"White to move {sum(' w ' in r['fen'] for r in rows) / n:.0%}, "
              f"with other moves scored {sum(bool(r['alts']) for r in rows) / n:.0%}")
        print("   " + ", ".join(f"{k} {v / n:.0%}" for k, v in sorted(mix.items())))
        for r in random.Random(1).sample(rows, min(n, 20_000)):
            assert chess.Move.from_uci(r["move"]) in chess.Board(r["fen"]).legal_moves, r
        print(f"   benchmark positions: {len(keys[name] & exact)}, from benchmark games: {len(keys[name] & held)}; "
              "20,000 sampled moves all legal" if n >= 20_000 else
              f"   benchmark positions: {len(keys[name] & exact)}, from benchmark games: {len(keys[name] & held)}; all moves legal")
    print(f"positions in both train and val: {len(keys['train'] & keys['val'])}")
    sample = random.Random(2).sample(rows, 160)
    with ProcessPoolExecutor(10, initializer=generate._init) as ex:
        ls = sorted(ex.map(loss, sample))
    print(f"stored move vs fresh Stockfish ({len(ls)} positions): gives away {100 * sum(ls) / len(ls):.2f}% on average, "
          f"worst {100 * ls[-1]:.1f}%, over 5%: {sum(l > .05 for l in ls)}")


if __name__ == "__main__":
    main()
