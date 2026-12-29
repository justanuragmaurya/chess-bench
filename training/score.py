"""Score every legal move with Stockfish, for RL rewards. Free, on the Mac.

    uv run python -m training.score train 200000     # writes data/rl_train.jsonl: positions after the first 5M, so unseen
    uv run python -m training.score val 3000         # writes data/rl_val.jsonl: the start of validation, scored more deeply
    (tac_train and tac_val: the same for puzzle positions, from the start of each file)

Each line: fen, moves {uci: win probability for the side to move}. Rerun the same command to continue where it stopped.
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
import chess
from chessbench import generate
from chessbench.core import ROOT

SKIP = dict(train=5_000_000, val=0, tac_train=0, tac_val=0)        # the supervised run used the first 5M training rows
NODES = dict(train=40_000, val=150_000)      # the same for tac_train and tac_val
WORKERS = 11                               # leaves a few cores for everything else


def score(fen):
    b = chess.Board(fen)
    if b.legal_moves.count() < 2:
        return None                        # nothing to choose
    moves = generate.score_moves(b, NODES["val" if _val else "train"])
    return json.dumps(dict(fen=fen, moves=moves)) if len(moves) == b.legal_moves.count() else None


def init(val):
    global _val
    _val = val
    generate._init()


def main():
    name, n = sys.argv[1], int(sys.argv[2])
    path, seen = ROOT / f"data/rl_{name}.jsonl", ROOT / f"data/rl_{name}.done"     # .done counts rows read, scored or not
    done = int(seen.read_text()) if seen.exists() else 0
    t = time.time()
    with open(ROOT / f"data/{name}.jsonl") as f, open(path, "a") as out, \
            ProcessPoolExecutor(WORKERS, initializer=init, initargs=(name.endswith("val"),)) as ex:
        rows = islice(f, SKIP[name] + done, SKIP[name] + n)
        while part := [json.loads(l)["fen"] for l in islice(rows, 5000)]:
            out.write("".join(r + "\n" for r in ex.map(score, part, chunksize=20) if r))
            out.flush()
            done += len(part)
            seen.write_text(str(done))
            print(f"{done:,} of {n:,}, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
