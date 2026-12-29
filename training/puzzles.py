"""Tactical positions from the Lichess puzzles (CC0): real game positions where one move is clearly best.

    uv run python -m training.puzzles data/raw/lichess_db_puzzle.csv.zst

A puzzle is a position, the opponent's move, then the solution: our move, their reply, our move... Every position where
it is our turn becomes one row. Writes data/tac_train.jsonl and data/tac_val.jsonl (fen, move, puzzle rating).
Whole puzzles go to one side of the split. Left out: everything related to the benchmark, puzzles from the benchmark's
games, positions in data/val.jsonl, and puzzles that players voted down.
"""
import csv, hashlib, json, random, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import chess
from chessbench.core import ROOT, load_positions
from training.data import VAL_PERCENT, benchmark_keys, fast_key, lines


def rows(fen, moves):
    """(fen, our move) for each of our turns."""
    b, out = chess.Board(fen), []
    for i, u in enumerate(moves.split()):
        m = chess.Move.from_uci(u)
        if m not in b.legal_moves or m.uci() != b.uci(m):
            return []
        if i % 2:
            out.append((b.fen(), u))
        b.push(m)
    return out


def work(part):
    out, dropped = [], Counter()
    for fen, moves, rating, popularity, game in part:
        if int(popularity) <= 0:
            dropped["voted down"] += 1
        elif game.split("/")[3].split("#")[0][:8] in _games:
            dropped["benchmark game"] += 1
        else:
            rs = rows(fen, moves)
            ks = [fast_key(f) for f, _ in rs]
            if not rs:
                dropped["illegal"] += 1
            elif any(k in _held for k in ks):
                dropped["benchmark or validation position"] += 1
            else:
                h = int(hashlib.sha256(ks[0].encode()).hexdigest()[:8], 16) % 100 < VAL_PERCENT
                out += [(h, k, json.dumps(dict(fen=f, move=m, rating=int(rating)), separators=(",", ":"))) for k, (f, m) in zip(ks, rs)]
    return out, dropped


def _init(held, games):
    global _held, _games
    _held, _games = held, games


def main():
    t0 = time.time()
    held = benchmark_keys() | {fast_key(json.loads(l)["fen"]) for l in open(ROOT / "data/val.jsonl")}
    games = {p["game"].rsplit("/", 1)[-1][:8] for p in load_positions()}
    dropped, train, val, val_keys = Counter(), [], [], set()
    with ProcessPoolExecutor(8, initializer=_init, initargs=(held, games)) as ex:
        src = csv.DictReader(lines(sys.argv[1]))       # works on a partial download too
        src = ((r["FEN"], r["Moves"], r["Rating"], r["Popularity"], r["GameUrl"]) for r in src)
        chunks = iter(lambda: list(islice(src, 4000)), [])
        while part := list(islice(chunks, 32)):
            for out, d in ex.map(work, part):
                dropped += d
                for is_val, k, rec in out:
                    if is_val:
                        val_keys.add(k); val.append(rec)
                    else:
                        train.append((k, rec))
    n = len(train)
    train = [r for k, r in train if k not in val_keys]
    dropped["also in tactical validation"] = n - len(train)
    for name, rs in (("tac_train", train), ("tac_val", val)):
        random.Random(0).shuffle(rs)
        (ROOT / f"data/{name}.jsonl").write_text("\n".join(rs) + "\n")
        print(f"{name}: {len(rs):,}")
    print("dropped:", dict(dropped), f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
