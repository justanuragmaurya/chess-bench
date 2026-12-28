"""Shared pieces: win probability, prompt, answer parsing, held-out filter."""
import hashlib, json, math, re
from pathlib import Path
import chess, chess.engine

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = ROOT / "data" / "positions.jsonl"
RESULTS = ROOT / "results"


def win_prob(score: chess.engine.PovScore, turn: bool) -> float:
    """Expected result (0..1) for `turn`, using Lichess's centipawn formula."""
    s = score.pov(turn)
    if s.is_mate():
        return 1.0 if s.score(mate_score=100000) > 0 else 0.0
    return 1 / (1 + math.exp(-0.00368208 * s.score()))


def load_positions(subset="full"):
    rows = [json.loads(l) for l in POSITIONS.read_text().splitlines()]
    return [r for r in rows if subset == "full" or r["mini"]]


def bench_id():
    return hashlib.sha256(POSITIONS.read_bytes()).hexdigest()[:10]


SYSTEM = "You are a chess player."


def make_prompt(fen: str, show_legal=False) -> str:
    b = chess.Board(fen)
    rows = str(b).splitlines()
    grid = "\n".join(f"{8 - i} {r}" for i, r in enumerate(rows)) + "\n  a b c d e f g h"
    p = (f"Find the best move for {'White' if b.turn else 'Black'} in this chess position.\n\n"
         f"FEN: {fen}\n\nBoard (uppercase = White, lowercase = Black):\n{grid}\n\n")
    if show_legal:
        p += "Legal moves: " + " ".join(sorted(m.uci() for m in b.legal_moves)) + "\n\n"
    return p + ("Do not use any tools or run commands. Give the move in UCI format "
                "(from-square then to-square, e.g. e2e4; castling is the king's move, e.g. e1g1; "
                "promotions add the piece, e.g. e7e8q). "
                "End your reply with one line in exactly this form:\nMOVE: <uci>")


UCI = r"([a-h][1-8][a-h][1-8][qrbn]?)"


def parse_move(text: str):
    """Last 'MOVE: xxxx' line, else the last UCI-looking token, else None."""
    t = (text or "").lower()
    hits = re.findall(r"move\W{1,8}" + UCI + r"\b", t) or re.findall(r"\b" + UCI + r"\b", t)
    return hits[-1] if hits else None


def canonical_key(fen: str) -> str:
    """Same key for a position, its colour-swapped twin and its left-right mirror."""
    b = chess.Board(fen)
    out = []
    for x in (b, b.mirror()):
        for y in (x, x.transform(chess.flip_horizontal)):
            out.append(y.board_fen() + (" w" if x.turn else " b"))
    return min(out)


_held = None


def is_held_out(fen: str) -> bool:
    """True if this position must NOT be used for training."""
    global _held
    if _held is None:
        _held = {canonical_key(r["fen"]) for r in load_positions()}
    return canonical_key(fen) in _held
