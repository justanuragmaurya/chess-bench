"""Serve a chess-trained ashLM to the benchmark and to full games. It answers in its own format: FEN in, move out.

    PYTHONPATH=.:<ashLM repo> <ashLM repo>/.venv/bin/python tools/chess_server.py <release folder of ashLM-base> <weights .pt> [port]
Then: CHESSBENCH_BASE_URL=http://127.0.0.1:8124/v1 ... chessbench play --model local:strict   (or local:legal)

strict  the model's own answer. An illegal move loses the game.
legal   the harness: the legal move the model likes best, so it can never break the rules.
"""
import json, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
import chess
import numpy as np
import torch
from ashlm import hub
from training.encode import Encoder
from training.train import AnswerModel, answer, batch, loss_fn

release, weights, port = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8124
device = "mps" if torch.backends.mps.is_available() else "cpu"
model, tok, _ = hub.load(release, device="cpu")
model.load_state_dict(torch.load(weights, map_location="cpu", mmap=True))
model.to(device).eval()
net, enc = AnswerModel(model), Encoder(tok, "fen")


@torch.inference_mode()
def choose(fen, legal):
    x = np.array([enc.prompt(fen)], np.uint16)
    if not legal:
        return enc.decode(answer(net, x, device)[0])
    moves = [m.uci() for m in chess.Board(fen).legal_moves]
    inp, tgt = batch(np.repeat(x, len(moves), 0), np.array([enc.answer(m) for m in moves], np.int32), np.arange(len(moves)), device)
    nll = loss_fn(net(inp), tgt, "none").view(tgt.shape).sum(1)
    return moves[int(nll.argmin())]


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        fen = re.search(r"^FEN: (.+)$", body["messages"][-1]["content"], re.M)[1]
        text = "MOVE: " + choose(fen, body["model"] == "legal")
        data = json.dumps(dict(choices=[dict(message=dict(content=text))])).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


HTTPServer.request_queue_size = 64      # many games can wait their turn
server = HTTPServer(("127.0.0.1", port), Handler)      # fails here if an older server still has the port
print(f"ready: {weights} on {device}, port {port}", flush=True)
server.serve_forever()
