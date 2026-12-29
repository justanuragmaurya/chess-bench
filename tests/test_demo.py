import chess, pytest
from demo.server import PIECES, ending, replay, state


def test_start_and_special_moves():
    s = state(chess.Board())
    assert len(s["legal"]) == 20 and s["turn"] == "w" and s["result"] is None and len(PIECES) == 12
    s = state(replay("e2e4 a7a6 e4e5 d7d5 e5d6 a6a5 g1f3 a5a4 f1e2 a4a3 e1g1".split()))      # en passant, castling
    assert s["san"][4] == "exd6" and s["san"][-1] == "O-O" and s["moves"][-1] == "e1g1"


def test_games_end():
    mate = state(replay("f2f3 e7e5 g2g4 d8h4".split()))
    assert (mate["result"], mate["reason"], mate["legal"]) == ("0-1", "checkmate", [])
    shuffle = "g1f3 g8f6 f3g1 f6g8 ".split()
    assert ending(replay(shuffle)) is None
    assert ending(replay(shuffle * 2))[0] == "1/2-1/2"


@pytest.mark.parametrize("moves", [["e2e5"], ["nonsense"], ["e7e5"]])
def test_bad_moves_are_refused(moves):
    with pytest.raises(ValueError):
        replay(moves)
