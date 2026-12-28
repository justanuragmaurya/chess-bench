"""Build data/positions.jsonl from real Lichess games. Deterministic: seeded per candidate, fixed nodes, one thread each."""
import argparse, io, json, random, re, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import chess, chess.engine, chess.pgn
from .core import POSITIONS, ROOT, canonical_key, win_prob
from .lichess import games

CATS = ["opening", "middlegame", "tactical", "endgame"]
DUMP = ROOT / "data" / "raw" / "2026-11.part.zst"
INFO = re.compile(r" score (cp|mate) (-?\d+) .*? pv (\S+)")
_e = None


class Engine:
    """Stockfish over a plain pipe. (python-chess's engine thread stops pool workers from exiting.)"""

    def __init__(self):
        self.p = subprocess.Popen(["stockfish"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        self.send("setoption name Threads value 1", "setoption name Hash value 64")

    def send(self, *lines):
        self.p.stdin.write("\n".join(lines) + "\n")

    def score_moves(self, board, nodes):
        """Win probability of every legal move, all from one search."""
        self.send("ucinewgame", f"setoption name MultiPV value {board.legal_moves.count()}",
                  f"position fen {board.fen()}", f"go nodes {nodes}")
        out = {}
        for line in self.p.stdout:
            if line.startswith("bestmove"):
                return out
            m = INFO.search(line)
            if m and "bound" not in line:
                sc = chess.engine.Cp(int(m[2])) if m[1] == "cp" else chess.engine.Mate(int(m[2]))
                out[m[3]] = round(win_prob(chess.engine.PovScore(sc, board.turn), board.turn), 4)
        raise RuntimeError("stockfish exited")


def _init():
    global _e
    _e = Engine()


def score_moves(board, nodes):
    return _e.score_moves(board, nodes)


def pick(cat, movetext, rng):
    """One random position of the wanted kind from one real game."""
    g = chess.pgn.read_game(io.StringIO(movetext))
    b, ok = chess.Board(), []
    for m in g.mainline_moves():
        b.push(m)
        n, ply = chess.popcount(b.occupied), b.ply()
        if b.is_game_over() or b.legal_moves.count() < 5:
            continue
        if {"opening": 10 <= ply <= 20, "middlegame": ply > 20 and n >= 16,
                "tactical": ply > 16, "endgame": n <= 10}[cat]:
            ok.append((b.fen(), m.to_square))
    return rng.choice(ok) if ok else None


def candidate(args):
    cat, i, url, elos, movetext = args
    got = pick(cat, movetext, random.Random(f"bench-v1-{cat}-{i}"))
    if not got:
        return None
    fen, last = got
    b = chess.Board(fen)
    c = dict(cat=cat, fen=fen, last=last, game=url, elos=elos)
    return c if keep(b, cat, score_moves(b, 60000), last) else None


def keep(b, cat, mv, last):
    if len(mv) < b.legal_moves.count():
        return False
    v = sorted(mv.values(), reverse=True)
    gap, rand_loss = v[0] - v[1], v[0] - sum(v) / len(v)
    if not 0.25 <= v[0] or rand_loss < 0.06:      # something must be at stake
        return False
    if cat == "tactical":                          # one clear best move, not just a recapture
        return gap >= 0.20 and chess.Move.from_uci(max(mv, key=mv.get)).to_square != last
    if cat in ("opening", "middlegame"):           # judgement rather than one forced move
        return gap < 0.10 and v[0] <= 0.9
    return True


def finalize(args):
    c, nodes = args
    b = chess.Board(c["fen"])
    mv = score_moves(b, nodes)
    return {**c, "moves": mv} if keep(b, c["cat"], mv, c["last"]) else None


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--per-cat", type=int, default=50)
    a.add_argument("--nodes", type=int, default=1_000_000)
    a.add_argument("--workers", type=int, default=10)
    a.add_argument("--out", default=str(POSITIONS))
    o = a.parse_args()
    t = time.time()
    tries = {"opening": 6, "middlegame": 5, "tactical": 44, "endgame": 20}   # games per wanted position
    src = games(DUMP, 10**9)                       # each game is used at most once
    jobs = [(c, i, t["Site"], [int(t["WhiteElo"]), int(t["BlackElo"])], mt)
            for c in CATS for i, (t, mt) in zip(range(tries[c] * o.per_cat), src)]
    want = int(o.per_cat * 1.3) + 2
    with ProcessPoolExecutor(o.workers, initializer=_init) as ex:
        found = [c for c in ex.map(candidate, jobs, chunksize=4) if c]
        seen, pool = set(), []
        for c in found:
            k = canonical_key(c["fen"])
            if k not in seen and sum(p["cat"] == c["cat"] for p in pool) < want:
                seen.add(k); pool.append(c)
        print({c: sum(p["cat"] == c for p in found) for c in CATS}, f"candidates, {time.time()-t:.0f}s", flush=True)
        done = [r for r in ex.map(finalize, [(c, o.nodes) for c in pool]) if r]
    rows = []
    for cat in CATS:
        sel = [r for r in done if r["cat"] == cat][:o.per_cat]
        if len(sel) < o.per_cat:
            raise SystemExit(f"only {len(sel)} {cat} positions; raise its entry in `tries`")
        for n, r in enumerate(sel):
            v = r["moves"].values()
            rows.append(dict(id=f"{cat}-{n:03d}", category=cat, mini=n < o.per_cat // 5, fen=r["fen"], game=r["game"], elos=r["elos"],
                             best=max(v), random_loss=round(max(v) - sum(v) / len(v), 4), moves=r["moves"]))
    open(o.out, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    print(f"wrote {len(rows)} positions in {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
