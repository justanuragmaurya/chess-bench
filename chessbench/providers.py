"""ask(prompt) -> dict(text, status, tokens...) for each kind of player.

status: "ok"       the model answered (its move may still be illegal)
        "tool_use" an agent CLI tried to use a tool, so the answer is discarded
Infrastructure problems (limits, network, timeouts) raise InfraError and are never scored.
"""
import json, os, random, subprocess, tempfile, threading, urllib.error, urllib.request
import chess, chess.engine
from .core import SYSTEM


class InfraError(Exception):
    pass


def _cli(cmd, prompt, timeout):
    # Drop API keys so the CLIs use your subscription rather than paid API billing.
    drop = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "OPENAI_API_KEY", "CODEX_API_KEY"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    with tempfile.TemporaryDirectory() as d:       # empty folder: nothing to look at
        try:
            return subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout, cwd=d, env=env)
        except subprocess.TimeoutExpired:
            raise InfraError(f"timed out after {timeout}s")


class Claude:
    def __init__(self, model, effort, timeout):
        self.model, self.timeout = model, timeout
        self.cmd = ["claude", "-p", "--model", model, "--effort", effort or "medium", "--output-format", "json",
                    "--tools", "", "--safe-mode", "--strict-mcp-config", "--no-session-persistence",
                    "--system-prompt", SYSTEM]

    def ask(self, prompt, fen=None):
        r = _cli(self.cmd, prompt, self.timeout)
        return parse_claude(r.stdout, r.stderr, self.model)


def parse_claude(out, err, model):
    try:
        d = json.loads(out)
    except ValueError:
        raise InfraError((err or out)[-300:])
    if d.get("is_error"):
        raise InfraError(str(d.get("result"))[:300])
    served = list(d.get("modelUsage", {}))
    if model.startswith("claude-") and not any(s.startswith(model) for s in served):
        raise InfraError(f"asked for {model} but got {served}")
    u = d.get("usage", {})
    return dict(text=d.get("result") or "", status="ok", served=served, output_tokens=u.get("output_tokens"))


class Codex:
    def __init__(self, model, effort, timeout):
        self.timeout = timeout
        self.cmd = ["codex", "exec", "--json", "--ephemeral", "--skip-git-repo-check", "--ignore-user-config",
                    "--web-search", "disabled", "--no-subagents", "-s", "read-only", "-m", model,
                    "--effort", effort or "medium", "-"]

    def ask(self, prompt, fen=None):
        r = _cli(self.cmd, prompt, self.timeout)
        return parse_codex(r.stdout, r.stderr)


def parse_codex(out, err=""):
    text, used, usage, done, fail = "", [], {}, False, ""
    for line in out.splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        item = e.get("item", {})
        kind = item.get("type")
        if kind == "agent_message":
            text = item.get("text", "")
        elif kind and kind not in ("reasoning", "error"):
            used.append(kind)
        if e.get("type") == "turn.completed":
            done, usage = True, e.get("usage", {})
        elif e.get("type") in ("turn.failed", "error"):
            fail = json.dumps(e)[:300]
    if not done:
        raise InfraError(fail or err[-300:] or "no completed turn")
    return dict(text=text, status="tool_use" if used else "ok", tools=sorted(set(used)),
                output_tokens=usage.get("output_tokens"), reasoning_tokens=usage.get("reasoning_output_tokens"))


class OpenAICompatible:
    """Local models: vLLM, mlx_lm.server, llama.cpp, Ollama... Set CHESSBENCH_BASE_URL."""
    def __init__(self, model, effort, timeout):
        self.model, self.timeout = model, timeout
        self.url = os.environ.get("CHESSBENCH_BASE_URL", "http://localhost:8000/v1") + "/chat/completions"

    def ask(self, prompt, fen=None):
        body = dict(model=self.model, temperature=0, max_tokens=int(os.environ.get("CHESSBENCH_MAX_TOKENS", 4096)),
                    messages=[dict(role="system", content=SYSTEM), dict(role="user", content=prompt)])
        head = {"Content-Type": "application/json"}
        if os.environ.get("CHESSBENCH_API_KEY"):
            head["Authorization"] = "Bearer " + os.environ["CHESSBENCH_API_KEY"]
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url, json.dumps(body).encode(), head),
                                        timeout=self.timeout) as r:
                d = json.load(r)
        except (OSError, ValueError) as e:   # includes HTTP errors, timeouts and dropped connections
            raise InfraError(f"{self.url}: {e}")
        return dict(text=d["choices"][0]["message"].get("content") or "", status="ok",
                    output_tokens=d.get("usage", {}).get("completion_tokens"))


class Random:
    def __init__(self, model, effort, timeout):
        self.seed = model

    def ask(self, prompt, fen=None):
        ms = sorted(m.uci() for m in chess.Board(fen).legal_moves)
        return dict(text="MOVE: " + random.Random(self.seed + fen).choice(ms), status="ok")


class Stockfish:
    """stockfish:1000 = a 1000-node search; stockfish:elo1320 = strength-limited."""
    def __init__(self, model, effort, timeout):
        self.lock = threading.Lock()
        self.e = chess.engine.SimpleEngine.popen_uci("stockfish")
        self.limit = chess.engine.Limit(nodes=50000 if model.startswith("elo") else int(model))
        if model.startswith("elo"):
            self.e.configure({"UCI_LimitStrength": True, "UCI_Elo": int(model[3:])})

    def ask(self, prompt, fen=None):
        with self.lock:
            return dict(text="MOVE: " + self.e.play(chess.Board(fen), self.limit, game=object()).move.uci(), status="ok")

    def close(self):
        self.e.quit()


KINDS = dict(claude=Claude, codex=Codex, local=OpenAICompatible, random=Random, stockfish=Stockfish)


def make(spec, effort=None, timeout=900):
    kind, _, model = spec.partition(":")
    if kind not in KINDS or not model:
        raise SystemExit(f"--model must look like {' | '.join(k + ':<name>' for k in KINDS)}")
    return KINDS[kind](model, effort, timeout)
