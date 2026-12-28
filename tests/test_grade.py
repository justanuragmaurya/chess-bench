from training.grade import legal


def test_legal():
    fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"
    assert legal(fen, "e1g1") and legal(fen, "a1a8")
    assert not legal(fen, "e8g8")      # the opponent's king
    assert not legal(fen, "e1h1")      # castling the Lichess way
    assert not legal(fen, "") and not legal(fen, "e4") and not legal(fen, "e1g1 e8g8")
