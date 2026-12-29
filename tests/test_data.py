import json, random
import chess
import pytest
from chessbench.core import canonical_key
from training.data import clean, fast_key, normal_uci


def test_fast_key_matches_the_benchmark_key():
    rng = random.Random(1)
    for _ in range(40):
        b = chess.Board()
        for _ in range(rng.randrange(80)):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        assert fast_key(b.fen()) == canonical_key(b.fen())
        assert fast_key(b.mirror().fen()) == fast_key(b.fen())


@pytest.mark.parametrize("fen,uci,want", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq -", "e1h1", "e1g1"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq -", "e8a8", "e8c8"),
    ("8/8/8/8/8/4k3/8/4K2R w - -", "h1h8", "h1h8"),
    ("4k3/8/8/8/8/8/8/4K2R w - -", "e1h1", None),      # no castling rights
    ("8/P7/8/8/8/8/k7/2K5 w - -", "a7a8q", "a7a8q"),
])
def test_moves_become_normal_uci(fen, uci, want):
    assert normal_uci(chess.Board(fen), uci) == want


def line(fen, evals):
    return json.dumps(dict(fen=fen, evals=evals))


START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR"


def test_uses_deepest_search_and_scores_from_the_mover():
    shallow = dict(depth=25, knodes=9, pvs=[dict(cp=0, line="a7a6")])
    deep = dict(depth=40, knodes=5, pvs=[dict(cp=-50, line="e7e5 a2a3"), dict(cp=100, line="d7d5"), dict(mate=3, line="g7g5")])
    rec, why = clean(line(START + " b KQkq -", [shallow, deep]), set())
    assert why is None and rec["move"] == "e7e5" and rec["depth"] == 40
    (d5, l5), (g5, lg) = rec["alts"]
    assert (d5, g5) == ("d7d5", "g7g5") and 0.1 < l5 < 0.2 and 0.5 < lg < 0.6   # White's gain is Black's loss


def test_drops():
    ok = [dict(depth=30, pvs=[dict(cp=0, line="e2e4")])]
    fen = START + " w KQkq -"
    assert clean(line(fen, ok), {fast_key(fen)})[1] == "benchmark"
    assert clean(line(fen, [dict(ok[0], depth=10)]), set())[1] == "shallow"
    assert clean(line(fen, [dict(depth=30, pvs=[dict(cp=0, line="e2e5")])]), set())[1] == "illegal move"
    assert clean(line("8/8/8/8/8/8/8/K7 w - -", ok), set())[1] == "broken position"


def test_puzzle_rows():
    from training.puzzles import rows
    fen = "6k1/5ppp/8/8/8/7r/5PPP/R5K1 b - - 0 1"
    out = rows(fen, "h3b3 a1a8 b3b8 a8b8")
    assert [m for _, m in out] == ["a1a8", "a8b8"] and all(" w " in f for f, _ in out)
    assert rows(fen, "h3b3 a1h8") == []          # an illegal solution is dropped
