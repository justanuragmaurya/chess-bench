"""Serve an ashLM model to the benchmark. Base models only continue text, so each prompt ends in "MOVE:".

Run with ashLM's own Python (it needs torch):
    <ashLM repo>/.venv/bin/python tools/ashlm_server.py <ashLM repo> <release folder> [port]
Then: CHESSBENCH_BASE_URL=http://localhost:8123/v1 ... chessbench run --model local:0shot   (or local:4shot)
"""
import json, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

repo, release, port = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8123
sys.path.insert(0, repo)
import torch
from ashlm import hub
from ashlm.engine import Engine

device = "mps" if torch.backends.mps.is_available() else "cpu"
model, tok, config = hub.load(release, device=device)
engine = Engine(model, tok)
examples = json.loads((Path(__file__).resolve().parent.parent / "data/examples_prompts.json").read_text())


def complete(prompt, max_tokens):
    ids = tok.encode(prompt, bos=True)
    assert len(ids) + max_tokens <= config["model_config"]["sequence_len"], f"prompt too long: {len(ids)} tokens"
    out = engine.generate_batch(ids, max_tokens=max_tokens, temperature=0)[0][0]
    return tok.decode([t for t in out if t not in engine.stop_tokens]), len(ids), len(out)


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][-1]["content"]
        if body["model"] != "raw":
            shots = examples if body["model"] == "4shot" else []
            prompt = "".join(f"{e['prompt']}\n\nMOVE: {e['move']}\n\n\n" for e in shots) + prompt + "\n\nMOVE:"
        text, n_in, n_out = complete(prompt, min(body["max_tokens"], 256))
        if body["model"] != "raw":   # the answer is the first line; anything after it is the model rambling on
            text = "MOVE:" + text.split("\n")[0]
        data = json.dumps(dict(choices=[dict(message=dict(content=text))],
                               usage=dict(prompt_tokens=n_in, completion_tokens=n_out))).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


print(f"ready: {release} on {device}, port {port}", flush=True)
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
