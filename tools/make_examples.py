"""Four solved positions from real games, shown to base models as examples. Never benchmark positions."""
import io, json, random, sys
from pathlib import Path
import chess, chess.engine, chess.pgn
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chessbench.core import ROOT, is_held_out
from chessbench.lichess import games

rng, out, want = random.Random(7), [], [(12, chess.WHITE), (25, chess.BLACK), (40, chess.WHITE), (61, chess.BLACK)]
sf = chess.engine.SimpleEngine.popen_uci("stockfish")
for _, text in games(ROOT / "data/raw/2026-11.part.zst", 400):
    if len(out) == len(want):
        break
    moves = list(chess.pgn.read_game(io.StringIO(text)).mainline_moves())
    ply, turn = want[len(out)]
    if len(moves) < ply + 10 or rng.random() < 0.8:
        continue
    b = chess.Board()
    for m in moves[:ply]:
        b.push(m)
    if b.turn != turn or is_held_out(b.fen()):
        continue
    out.append(dict(fen=b.fen(), move=sf.play(b, chess.engine.Limit(nodes=1_000_000)).move.uci()))
sf.quit()
(ROOT / "data/examples.json").write_text(json.dumps(out, indent=1))
print(*out, sep="\n")
