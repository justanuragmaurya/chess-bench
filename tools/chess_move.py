"""Ask ashLM-chess for a move. Needs ashLM's code (https://github.com/justanuragmaurya/ashLM); run it from that folder:

    uv run --with chess python chess_move.py "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    uv run --with chess python chess_move.py --legal "<FEN>"

Without --legal you get the model's own answer, which is illegal about 2% of the time.
With --legal you get the legal move the model finds most likely.
"""
import argparse
import torch

PROMPT, ANSWER = 72, 6      # the prompt is always 72 tokens; a move is 4 or 5 tokens plus an end token


def prompt(tok, fen):
    """[bos, repeated to fill 72] board, side to move, castling, en passant [assistant_start]. No move counters."""
    ids = tok.encode(" ".join(fen.split()[:4])) + [tok.special_id("<|assistant_start|>")]
    return [tok.bos_id] * (PROMPT - len(ids)) + ids


@torch.inference_mode()
def best_move(model, tok, fen, device="cpu"):
    ids, end, out = prompt(tok, fen), tok.special_id("<|assistant_end|>"), []
    for _ in range(ANSWER):
        t = int(model(torch.tensor([ids + out], device=device))[0, -1].argmax())
        if t == end:
            break
        out.append(t)
    return tok.decode(out)


@torch.inference_mode()
def best_legal_move(model, tok, fen, device="cpu"):
    import chess
    moves = [m.uci() for m in chess.Board(fen).legal_moves]
    p, end = prompt(tok, fen), tok.special_id("<|assistant_end|>")
    answers = [[tok.encode(c)[0] for c in m] + [end] for m in moves]      # one token per character
    rows = torch.tensor([p + a + [end] * (ANSWER - len(a)) for a in answers], device=device)
    logp = model(rows[:, :-1])[:, PROMPT - 1 :].float().log_softmax(-1)
    each = logp.gather(2, rows[:, PROMPT:, None])[..., 0]
    scores = [each[i, : len(a)].sum().item() for i, a in enumerate(answers)]
    return moves[scores.index(max(scores))]


if __name__ == "__main__":
    from ashlm import hub
    ap = argparse.ArgumentParser()
    ap.add_argument("fen")
    ap.add_argument("--legal", action="store_true")
    ap.add_argument("--model", default="justanurag/ashLM-chess")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    a = ap.parse_args()
    model, tok, _ = hub.load(a.model, device=a.device)
    model.eval()
    print((best_legal_move if a.legal else best_move)(model, tok, a.fen, a.device))
