import random
import chess


def grade(pos, move):
    """Loss = win probability given away. An illegal or missing move forfeits, losing everything."""
    legal = move in pos["moves"]
    loss = pos["best"] - pos["moves"][move] if legal else pos["best"]
    return dict(legal=legal, loss=round(loss, 4), near_best=legal and loss <= 0.02, blunder=(not legal) or loss >= 0.2)


def skill(pairs):
    """100 = Stockfish's choice every time, 0 = random legal moves, below 0 = worse than random."""
    return 100 * (1 - sum(g["loss"] for _, g in pairs) / sum(p["random_loss"] for p, _ in pairs))


def interval(pairs, fn, n=1000):
    rng = random.Random(0)
    v = sorted(fn(rng.choices(pairs, k=len(pairs))) for _ in range(n))
    return v[int(.025 * n)], v[int(.975 * n)]


def summary(pairs):
    pct = lambda k, ps=pairs: 100 * sum(g[k] for _, g in ps) / len(ps) if ps else float("nan")
    leg = [x for x in pairs if x[1]["legal"]]
    return dict(n=len(pairs), skill=skill(pairs), ci=interval(pairs, skill), legal=pct("legal"),
                near_best=pct("near_best"), blunder=pct("blunder"), legal_skill=skill(leg) if leg else float("nan"))
