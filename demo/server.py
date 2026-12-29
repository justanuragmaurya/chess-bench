# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.9.1", "numpy", "chess", "tiktoken", "rustbpe", "safetensors", "huggingface-hub"]
# ///
"""Play chess against ashLM-chess in the browser:

    uv run demo/server.py            then open http://127.0.0.1:8000

Weights: data/hf_export if it exists, otherwise justanurag/ashLM-chess from Hugging Face (5.2 GB, first run only).
ashLM's own code: the folder in ASHLM_REPO if set, otherwise a copy is cloned into data/ashLM.

The page keeps the game and sends the whole move list each time, so the server remembers nothing between requests.
The model always gets the harness: it scores every legal move and plays the one it finds most likely.
"""
import argparse, json, os, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import chess, chess.svg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CODE, COMMIT = "https://github.com/justanuragmaurya/ashLM", "e0c778c1aba1a4a76398470f7b76b631246a7c3c"
PIECES = {f"/piece/{c}{p.upper()}.svg": chess.svg.piece(chess.Piece.from_symbol(p.upper() if c == "w" else p)).encode()
          for c in "wb" for p in "pnbrqk"}


def replay(moves):
    """The board after these moves (UCI). Raises ValueError if one is not legal."""
    board = chess.Board()
    for m in moves:
        board.push_uci(m)
    return board


def ending(board):
    """(result, reason) when the game is over, else None. Repetition and the 50-move rule end it without a claim."""
    out = board.outcome()
    if out:
        return out.result(), out.termination.name.lower().replace("_", " ")
    if board.is_repetition(3):
        return "1/2-1/2", "the same position came up three times"
    if board.halfmove_clock >= 100:
        return "1/2-1/2", "50 moves without a capture or pawn move"
    return None


def state(board):
    """Everything the page needs to draw the game."""
    end, b, san = ending(board), chess.Board(), []
    for m in board.move_stack:
        san.append(b.san(m))
        b.push(m)
    return dict(fen=board.fen(), turn="w" if board.turn else "b", check=board.is_check(), san=san,
                moves=[m.uci() for m in board.move_stack], legal=[] if end else [m.uci() for m in board.legal_moves],
                result=end and end[0], reason=end and end[1])


class Player:
    def __init__(self, source, device=None):
        repo = os.environ.get("ASHLM_REPO") or fetch_code()
        sys.path[:0] = [str(ROOT), str(repo)]
        import torch
        from ashlm import hub
        from training.train import AnswerModel
        self.torch, self.lock = torch, threading.Lock()
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        self.model, self.tok, _ = hub.load(str(source), device=self.device)
        self.model.eval()
        self.net = AnswerModel(self.model)      # scores only the answer's tokens: a full pass needs gigabytes
        self.rank(chess.Board())      # the first pass is slow: do it before anyone waits for it

    def rank(self, board):
        """Every legal move with the chance the model gives it, best first. What is missing from 1 went to illegal moves."""
        from tools.chess_move import ANSWER, prompt
        torch, moves = self.torch, list(board.legal_moves)
        p, end = prompt(self.tok, board.fen()), self.tok.special_id("<|assistant_end|>")
        answers = [[self.tok.encode(c)[0] for c in m.uci()] + [end] for m in moves]
        with self.lock, torch.inference_mode():
            rows = torch.tensor([p + a + [end] * (ANSWER - len(a)) for a in answers], device=self.device)
            logp = self.net(rows[:, :-1], ANSWER).log_softmax(-1)
            each = logp.gather(2, rows[:, -ANSWER:, None])[..., 0].cpu()
            if self.device == "mps":
                torch.mps.empty_cache()      # otherwise the Mac keeps memory for every new number of legal moves
        chance = [each[i, : len(a)].sum().exp().item() for i, a in enumerate(answers)]
        return sorted(zip(moves, chance), key=lambda x: -x[1])


def fetch_code():
    repo = ROOT / "data/ashLM"
    if not (repo / "ashlm").is_dir():
        print("fetching ashLM's code into", repo, flush=True)
        subprocess.run(["git", "clone", "-q", CODE, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "-q", COMMIT], check=True)
    return repo


class Handler(BaseHTTPRequestHandler):
    player = None

    def send(self, body, kind, code=200, cache="no-store"):
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", cache)):
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def json(self, data, code=200):
        self.send(json.dumps(data).encode(), "application/json", code)

    def do_GET(self):
        if self.path == "/":
            self.send((HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path in PIECES:
            self.send(PIECES[self.path], "image/svg+xml", cache="max-age=86400")
        else:
            self.json(dict(error="not found"), 404)

    def do_POST(self):
        """/api/state: check the moves and describe the position. /api/reply: the same after the model has moved."""
        if self.path not in ("/api/state", "/api/reply"):
            return self.json(dict(error="not found"), 404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if size > 100_000:
                raise ValueError("too long")
            board = replay(json.loads(self.rfile.read(size))["moves"])
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return self.json(dict(error=f"bad request: {e}"), 400)
        if self.path == "/api/state":
            return self.json(state(board))
        if ending(board):
            return self.json(dict(error="the game is over"), 400)
        t = time.time()
        ranked = self.player.rank(board)
        thoughts = dict(top=[dict(san=board.san(m), chance=round(c, 4)) for m, c in ranked[:5]],
                        illegal=round(max(0.0, 1 - sum(c for _, c in ranked)), 4), seconds=round(time.time() - t, 2))
        board.push(ranked[0][0])
        self.json(dict(state(board), thoughts=thoughts))

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    local = ROOT / "data/hf_export"
    ap.add_argument("--model", default=str(local) if (local / "model.safetensors").exists() else "justanurag/ashLM-chess")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", help="cuda, mps or cpu; the best one available by default")
    a = ap.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)      # first: fails at once if the port is taken
    print("loading", a.model, flush=True)
    Handler.player = Player(a.model, a.device)
    print(f"ready on {Handler.player.device}: http://127.0.0.1:{a.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
