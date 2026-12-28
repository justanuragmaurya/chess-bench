"""Turn a slice of the Lichess evaluations file into training and validation positions.

    python -m training.data data/raw/lichess_db_eval.part.zst [--keep-val]

--keep-val leaves data/val.jsonl as it is, so runs on more data are still measured on the same positions. New
positions that belong to validation are then left out of both files.

Writes data/train.jsonl and data/val.jsonl, one position per line:
    fen    the position (Lichess leaves out the move counters, so they are always "0 1")
    move   Stockfish's best move, from the deepest saved search (UCI, normal castling: e1g1)
    depth  how deep that search was
    alts   other searched moves: [move, win probability it gives away compared with the best]

Dropped: benchmark positions (also colour-swapped or mirrored), positions from the middle and end of the
games the benchmark came from, shallow searches, broken positions and illegal moves.
"""
import hashlib, io, json, math, random, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import chess, chess.pgn
import zstandard
from chessbench.core import ROOT, load_positions
from chessbench.lichess import games

MIN_DEPTH = 20
VAL_PERCENT = 1
GAME_PLY = 12   # before this, benchmark games share their positions with thousands of other games
DUMP = ROOT / "data/raw/2026-11.part.zst"


def fast_key(fen):
    """Same value as chessbench.core.canonical_key, without building boards (about 100x faster)."""
    place, turn = fen.split(" ", 2)[:2]
    swapped = "/".join(reversed(place.split("/"))).swapcase()
    flip = lambda p: "/".join(r[::-1] for r in p.split("/"))
    other = "b" if turn == "w" else "w"
    return min(f"{place} {turn}", f"{flip(place)} {turn}", f"{swapped} {other}", f"{flip(swapped)} {other}")


def benchmark_keys():
    """Keys of every benchmark position, and of the later positions in the games they came from."""
    pos = load_positions()
    keys, want, found = {fast_key(p["fen"]) for p in pos}, {p["game"] for p in pos}, 0
    for tags, text in games(DUMP, 10**9):
        if tags.get("Site") in want or tags.get("Site", "").rsplit("/", 1)[-1] in want:
            found += 1
            b = chess.Board()
            for i, m in enumerate(chess.pgn.read_game(io.StringIO(text)).mainline_moves(), 1):
                b.push(m)
                if i >= GAME_PLY:
                    keys.add(fast_key(b.fen()))
    assert found == len(want), f"found {found} of {len(want)} benchmark games in {DUMP.name}"
    return keys


def win(pv, white):
    """Win probability (0 to 1) for the side to move. Lichess scores are from White's side."""
    if "mate" in pv:
        return 1.0 if (pv["mate"] > 0) == white else 0.0
    return 1 / (1 + math.exp(-0.00368208 * (pv["cp"] if white else -pv["cp"])))


def normal_uci(b, uci):
    """Legal move in normal UCI, or None. Lichess writes castling as king-takes-rook (e1h1)."""
    try:
        m = b.parse_uci(uci)   # accepts both castling forms and returns the normal one
    except ValueError:
        return None
    return m.uci() if m in b.legal_moves else None


def clean(line, held):
    """(record, None) or (None, reason it was dropped)."""
    d = json.loads(line)
    if fast_key(d["fen"]) in held:
        return None, "benchmark"
    e = max(d["evals"], key=lambda e: (e["depth"], e.get("knodes", 0)))
    if e["depth"] < MIN_DEPTH:
        return None, "shallow"
    b = chess.Board(d["fen"])
    if not b.is_valid():
        return None, "broken position"
    pvs = [(normal_uci(b, p["line"].split(" ", 1)[0]), p) for p in e["pvs"] if p.get("line")]
    if not pvs or pvs[0][0] is None:
        return None, "illegal move"
    best = win(pvs[0][1], b.turn)
    alts = [[m, round(max(0.0, best - win(p, b.turn)), 4)] for m, p in pvs[1:] if m]
    return dict(fen=b.fen(), move=pvs[0][0], depth=e["depth"], alts=alts), None


_held = None


def _init(held):
    global _held
    _held = held


def work(lines):
    out, dropped = [], Counter()
    for line in lines:
        rec, why = clean(line, _held)
        if rec:
            # Split by key, so a position and its mirror image always land on the same side.
            h = int(hashlib.sha256(fast_key(rec["fen"]).encode()).hexdigest()[:8], 16)
            out.append((h % 100 < VAL_PERCENT, json.dumps(rec, separators=(",", ":"))))
        else:
            dropped[why] += 1
    return out, dropped


def lines(path):
    """Whole lines of a zst file that was cut off part-way."""
    with open(path, "rb") as f:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(f), encoding="utf-8")
        for line in text:
            if line.endswith("\n"):
                yield line


def main():
    t0, held = time.time(), benchmark_keys()
    print(f"{len(held):,} benchmark-related positions to keep out")
    src, dropped, train, val = lines(sys.argv[1]), Counter(), [], []
    chunks = iter(lambda: list(islice(src, 4000)), [])
    with ProcessPoolExecutor(8, initializer=_init, initargs=(held,)) as ex:
        while batch := list(islice(chunks, 32)):   # a few chunks at a time, so memory stays small
            for out, d in ex.map(work, batch):
                dropped += d
                for is_val, rec in out:
                    (val if is_val else train).append(rec)
    todo = [("train", train), ("val", val)]
    if "--keep-val" in sys.argv:
        old = {json.loads(l)["fen"] for l in open(ROOT / "data/val.jsonl")}
        missing = len(old - {json.loads(l)["fen"] for l in val})
        assert not missing, f"{missing} old validation positions are not in the new validation share"
        todo.pop()
        print(f"val: kept the existing {len(old):,}; {len(val) - len(old):,} new ones left out of training")
    for name, rows in todo:
        random.Random(0).shuffle(rows)   # so "the first 100k" is a fair sample
        (ROOT / f"data/{name}.jsonl").write_text("\n".join(rows) + "\n")
        print(f"{name}: {len(rows):,}")
    print("dropped:", dict(dropped), f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
