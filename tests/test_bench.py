import json
import chess, pytest
from chessbench.core import canonical_key, is_held_out, load_positions, make_prompt, parse_move
from chessbench.providers import InfraError, parse_claude, parse_codex
from chessbench.scoring import grade, skill

POS = load_positions()


@pytest.mark.parametrize("text,want", [
    ("MOVE: d1d8", "d1d8"), ("d1d8", "d1d8"), ("I like e2e4.\nMOVE: g1f3", "g1f3"), ("**MOVE: e7e8q**", "e7e8q"),
    ("MOVE: e2e4 no wait\nMOVE: d2d4", "d2d4"), ("MOVE: `E2E4`", "e2e4"), ("MOVE: Nf3", None), ("", None), (None, None)])
def test_parse(text, want):
    assert parse_move(text) == want


def test_positions_are_sound():
    assert len(POS) == 200 and sum(p["mini"] for p in POS) == 40
    assert len({canonical_key(p["fen"]) for p in POS}) == 200 and len({p["game"] for p in POS}) == 200
    for p in POS:
        b = chess.Board(p["fen"])
        assert b.is_valid() and set(p["moves"]) == {m.uci() for m in b.legal_moves}
        assert p["best"] == max(p["moves"].values())


def test_scoring_anchors():
    best = [(p, grade(p, max(p["moves"], key=p["moves"].get))) for p in POS]
    assert skill(best) == 100
    # averaged over every legal move, loss equals random_loss, so skill is 0
    for p in POS:
        assert sum(grade(p, m)["loss"] for m in p["moves"]) / len(p["moves"]) == pytest.approx(p["random_loss"], abs=2e-3)
    assert skill([(p, grade(p, None)) for p in POS]) < 0
    assert all(grade(p, "a1a1")["loss"] >= max(grade(p, m)["loss"] for m in p["moves"]) for p in POS)


def test_filter_catches_disguises():
    for p in POS:
        b = chess.Board(p["fen"])
        assert is_held_out(p["fen"]) and is_held_out(b.mirror().fen())
        assert is_held_out(b.transform(chess.flip_horizontal).fen())
        c = b.copy(); c.halfmove_clock, c.fullmove_number = 0, 1
        assert is_held_out(c.fen())
    assert not is_held_out(chess.STARTING_FEN)


def test_prompt_does_not_leak():
    p = POS[0]
    assert p["fen"] in make_prompt(p["fen"]) and "Legal moves" not in make_prompt(p["fen"])


def ev(*items, end="turn.completed"):
    return "\n".join(["noise"] + [json.dumps({"type": "item.completed", "item": i}) for i in items] + [json.dumps({"type": end})])


def test_codex_log():
    msg = {"type": "agent_message", "text": "MOVE: d1d8"}
    assert parse_codex(ev(msg))["status"] == "ok"
    assert parse_codex(ev({"type": "command_execution"}, msg))["status"] == "tool_use"
    with pytest.raises(InfraError):
        parse_codex(ev(msg, end="turn.failed"))


def test_claude_log():
    d = dict(is_error=False, result="MOVE: d1d8", modelUsage={"claude-opus-5-6": {}}, usage={})
    assert parse_claude(json.dumps(d), "", "claude-opus-5-6")["text"] == "MOVE: d1d8"
    for bad in (json.dumps({**d, "is_error": True}), json.dumps({**d, "modelUsage": {"other": {}}}), "limit reached"):
        with pytest.raises(InfraError):
            parse_claude(bad, "", "claude-opus-5-6")


def test_illegal_move_loses_for_whoever_plays_it():
    from chessbench.cli import play_game

    class Fixed:
        def __init__(self, move):
            self.move = move

        def ask(self, prompt, fen=None):
            return dict(text="MOVE: " + self.move, status="ok")
    assert play_game(Fixed("e2e5"), Fixed("e7e5"), True, 10)[0] == 0.0
    assert play_game(Fixed("e7e5"), Fixed("e2e5"), False, 10)[0] == 1.0
