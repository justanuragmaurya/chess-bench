"""How much do the stored move scores change under a 4x deeper search? (mini set, about 1 minute)"""
from concurrent.futures import ProcessPoolExecutor
import chess
from .core import load_positions
from .generate import _init, score_moves


def one(p):
    deep = score_moves(chess.Board(p["fen"]), 4_000_000)
    best = max(deep.values())
    top = max(p["moves"], key=p["moves"].get)
    diffs = [abs((p["best"] - p["moves"][m]) - (best - deep[m])) for m in deep]
    return p["id"], best - deep[top], sum(diffs) / len(diffs)


if __name__ == "__main__":
    with ProcessPoolExecutor(8, initializer=_init) as ex:
        r = list(ex.map(one, load_positions("mini")))
    print(f"stored best move, loss under deeper search: mean {100*sum(x[1] for x in r)/len(r):.2f}%, worst {100*max(x[1] for x in r):.1f}%")
    print(f"average change in a move's loss: {100*sum(x[2] for x in r)/len(r):.2f}%")
    print("positions where the stored best move loses over 5%:", [x[0] for x in r if x[1] > .05])
