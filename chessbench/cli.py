import argparse, json, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import chess, chess.engine
from .core import RESULTS, bench_id, is_held_out, load_positions, make_prompt, parse_move, win_prob
from .providers import InfraError, make
from .scoring import grade, interval, skill, summary


def run_name(o):
    s = (o.label or o.model + (f"@{o.effort}" if o.effort else "")) + ("+legal" if o.show_legal else "")
    return s, RESULTS / (re.sub(r"[^\w.@+-]", "_", s) + ".jsonl")


def ask_retry(player, prompt, fen, tries=2):
    for k in range(tries):
        try:
            return player.ask(prompt, fen)
        except InfraError:
            if k == tries - 1:
                raise
            time.sleep(5)


def cmd_run(o):
    name, path = run_name(o)
    RESULTS.mkdir(exist_ok=True)
    bid = bench_id()
    done = {r["id"] for r in read(path) if r["bench"] == bid}
    todo = [p for p in load_positions(o.set) if p["id"] not in done]
    if o.limit:
        todo = todo[::max(1, len(todo) // o.limit)][:o.limit]
    print(f"{name}: {len(todo)} to do, {len(done)} already saved")
    player, lock, stop, streak, t0 = make(o.model, o.effort, o.timeout), threading.Lock(), threading.Event(), [0], time.time()

    def one(p):
        if stop.is_set():
            return
        t = time.time()
        try:
            a = ask_retry(player, make_prompt(p["fen"], o.show_legal), p["fen"])
        except InfraError as e:
            with lock:
                streak[0] += 1
                print(f"  {p['id']}: NOT SCORED, {e}", file=sys.stderr)
                if streak[0] >= 3 and not stop.is_set():
                    stop.set()
                    print("Stopping after 3 failures in a row (usage limit?). Rerun the same command to resume.", file=sys.stderr)
            return
        mv = parse_move(a["text"])
        row = dict(id=p["id"], bench=bid, run=name, move=mv, seconds=round(time.time() - t, 1), **a)
        with lock:
            streak[0] = 0
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            g = grade(p, mv)
            if not o.quiet:
                print(f"  {p['id']:15} {mv or '-':6} " + ("DISCARDED (tool use)" if a["status"] != "ok" else
                      "ILLEGAL" if not g["legal"] else f"loss {100*g['loss']:.0f}%") + f"  {row['seconds']}s", flush=True)

    with ThreadPoolExecutor(o.concurrency) as ex:
        list(ex.map(one, todo))
    getattr(player, "close", lambda: None)()
    print(f"finished in {time.time()-t0:.0f}s")


def read(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def cmd_report(o):
    pos, bid, runs = {p["id"]: p for p in load_positions(o.set)}, bench_id(), {}
    disc = {}
    for f in sorted(RESULTS.glob("*.jsonl")):
        for r in read(f):
            if r["bench"] == bid and r["id"] in pos:
                if r["status"] == "ok":
                    runs.setdefault(r["run"], {})[r["id"]] = (pos[r["id"]], grade(pos[r["id"]], r["move"]))
                else:
                    disc[r["run"]] = disc.get(r["run"], 0) + 1
    if not runs:
        raise SystemExit("no results yet")
    print(f"benchmark {bid}, {o.set} set ({len(pos)} positions). Skill: 100 = Stockfish, 0 = random legal moves.\n")
    print("| Run | Positions | Skill (95% range) | Legal | Near-best | Blunder/illegal | Skill, legal only | Discarded |\n|---|---|---|---|---|---|---|---|")
    order = sorted(runs, key=lambda r: -skill(list(runs[r].values())))
    for r in order:
        s = summary(list(runs[r].values()))
        print(f"| {r} | {s['n']}/{len(pos)} | {s['skill']:.0f} ({s['ci'][0]:.0f} to {s['ci'][1]:.0f}) | {s['legal']:.0f}% | "
              f"{s['near_best']:.0f}% | {s['blunder']:.0f}% | {s['legal_skill']:.0f} | {disc.get(r, 0)} |")
    cats = sorted({p["category"] for p in pos.values()})
    print("\nSkill by category:\n\n| Run | " + " | ".join(cats) + " |\n|---" + "|---" * len(cats) + "|")
    for r in order:
        cells = []
        for c in cats:
            ps = [x for x in runs[r].values() if x[0]["category"] == c]
            cells.append(f"{skill(ps):.0f} (n={len(ps)})" if ps else "-")
        print(f"| {r} | " + " | ".join(cells) + " |")
    if len(order) > 1:
        print("\nNeighbours compared on the positions both answered:")
        for a, b in zip(order, order[1:]):
            both = [(runs[a][i][0], runs[a][i][1], runs[b][i][1]) for i in runs[a] if i in runs[b]]
            if both:
                d = lambda t: skill([(p, x) for p, x, _ in t]) - skill([(p, y) for p, _, y in t])
                lo, hi = interval(both, d)
                print(f"- {a} vs {b}: {d(both):+.0f} ({lo:+.0f} to {hi:+.0f}), n={len(both)}: "
                      + ("clear difference" if lo > 0 or hi < 0 else "too close to call"))


def play_game(player, opp, white, max_plies):
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and b.ply() < max_plies:
        mine = b.turn == white
        a = ask_retry(player if mine else opp, make_prompt(b.fen()), b.fen())
        if a["status"] != "ok":
            return None, "discarded (tool use)", b
        mv = parse_move(a["text"])
        if mv not in {m.uci() for m in b.legal_moves}:
            return (0.0 if mine else 1.0), f"illegal move {mv} by {'the model' if mine else 'the opponent'} at move {b.fullmove_number}", b
        b.push_uci(mv)
    out = b.outcome(claim_draw=True)
    if out:
        return (0.5 if out.winner is None else float(out.winner == white)), out.termination.name.lower(), b
    with chess.engine.SimpleEngine.popen_uci("stockfish") as e:
        w = win_prob(e.analyse(b, chess.engine.Limit(nodes=500000))["score"], white)
    return (1.0 if w > .75 else 0.0 if w < .25 else 0.5), f"adjudicated at {max_plies} plies", b


def cmd_play(o):
    name, _ = run_name(o)
    RESULTS.mkdir(exist_ok=True)

    def one(i):
        me, opp = make(o.model, o.effort, o.timeout), make(o.opponent if o.opponent != "random" else f"random:{i}")
        try:
            return i, play_game(me, opp, i % 2 == 0, o.max_plies)
        finally:
            for x in (me, opp):
                getattr(x, "close", lambda: None)()

    pts = []
    with ThreadPoolExecutor(o.concurrency) as ex:
        for f in as_completed([ex.submit(one, i) for i in range(o.games)]):
            try:
                i, (res, why, b) = f.result()
            except InfraError as e:
                print(f"game not scored: {e}", file=sys.stderr)
                continue
            if res is not None:
                pts.append(res)
            with open(RESULTS / "games.log", "a") as g:
                g.write(json.dumps(dict(run=name, opponent=o.opponent, white=i % 2 == 0, score=res, why=why,
                                        moves=" ".join(m.uci() for m in b.move_stack))) + "\n")
            print(f"  game {i+1} as {'White' if i % 2 == 0 else 'Black'}: {res} ({why}, {b.ply()} plies)", flush=True)
    print(f"{name} vs {o.opponent}: {sum(pts)}/{len(pts)}")


def cmd_filter(o):
    kept = dropped = 0
    for line in sys.stdin:
        if line.strip() and is_held_out(line.strip()):
            dropped += 1
        elif line.strip():
            kept += 1
            print(line.strip())
    print(f"kept {kept}, dropped {dropped} benchmark positions", file=sys.stderr)


def main():
    a = argparse.ArgumentParser(prog="chessbench")
    s = a.add_subparsers(dest="cmd", required=True)
    for n, fn in (("run", cmd_run), ("play", cmd_play)):
        p = s.add_parser(n); p.set_defaults(fn=fn)
        p.add_argument("--model", required=True, help="claude:<m> codex:<m> local:<m> random:<seed> stockfish:<nodes|eloN>")
        p.add_argument("--label", help="name shown in the report (default: built from the model and options)")
        p.add_argument("--effort"); p.add_argument("--timeout", type=int, default=900)
        p.add_argument("--concurrency", type=int, default=4)
        p.add_argument("--show-legal", action="store_true", help="list legal moves in the prompt (easier test; run only)")
    s.choices["run"].add_argument("--set", choices=["mini", "full"], default="mini")
    s.choices["run"].add_argument("--limit", type=int)
    s.choices["run"].add_argument("--quiet", action="store_true")
    s.choices["play"].add_argument("--opponent", default="random")
    s.choices["play"].add_argument("--games", type=int, default=2)
    s.choices["play"].add_argument("--max-plies", type=int, default=200)
    p = s.add_parser("report"); p.set_defaults(fn=cmd_report); p.add_argument("--set", choices=["mini", "full"], default="full")
    p = s.add_parser("filter"); p.set_defaults(fn=cmd_filter)
    o = a.parse_args()
    o.fn(o)


if __name__ == "__main__":
    main()
