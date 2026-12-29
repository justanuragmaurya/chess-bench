# chess-bench

Held-out chess benchmark: 200 positions from 200 different rated Lichess games (1 Nov 2026, rapid or slower,
both players 1500+). 50 each of opening, middlegame, tactical and endgame. **Never train on these.**

## Run
```bash
uv run python -m chessbench run --model claude:claude-opus-5-6 --effort medium --set mini
uv run python -m chessbench run --model codex:gpt-6.3-astra --effort medium --set mini
uv run python -m chessbench report --set mini
```
- `mini` = 40 positions, `full` = 200. Results are saved as they arrive; rerun the same command to resume.
- Your own model: serve it with an OpenAI-compatible server (vLLM, mlx_lm.server), set `CHESSBENCH_BASE_URL`,
  then `--model local:<name>`.
- `--show-legal` lists the legal moves in the prompt (easier; reported as a separate run).
- Whole games: `play --model ... --opponent random|stockfish:elo1320 --games 2`. Each model move is one call.
  An illegal move loses the game.

## Scoring
Stockfish 19 scored every legal move in advance (1M nodes per position). A move's loss is the win probability it
gives away (Lichess formula). An illegal or missing move forfeits, so it loses everything the position was worth.
**Skill** = 100 x (1 - total loss / expected loss of random legal moves). 100 = Stockfish, 0 = random.
"Skill, legal only" ignores illegal moves: it separates "knows the rules" from "plays well".

Not scored: usage limits, timeouts, network errors (retried on resume), and answers where Codex used a tool
(listed as Discarded).

## Keep it out of training
```bash
cat train_fens.txt | uv run python -m chessbench filter > clean_fens.txt
```
Or call `chessbench.core.is_held_out(fen)`. It also catches colour-swapped and mirrored copies.
Also avoid the games in `data/positions.jsonl` (`game` field): use a different month for training.

## Limits
- CLI results test the model plus its CLI's own instructions, and effort levels are not equal across vendors.
- Openings can overlap with well-known theory, so memory may help there.
- `stockfish:elo1320` is a reference point, not a calibrated human rating.

## Rebuild or check
`data/` is not in git, including the benchmark positions, so a fresh clone cannot run the benchmark or all tests.
The positions will be released later as a chess benchmark.

`data/raw/2026-11.part.zst` is the first 27 MB of the November 2026 Lichess dump (CC0).
`python -m chessbench.generate` rebuilds the set (75s); `python -m chessbench.check_scores` rechecks it (40s).
Changing the positions changes the benchmark ID, and old results stop counting.

## Testing an ashLM model
ashLM runs on its own code, so a small server connects it. Base models only continue text, so prompts end in `MOVE:`.
```bash
<ashLM repo>/.venv/bin/python tools/ashlm_server.py <ashLM repo> <release folder> 8123
CHESSBENCH_BASE_URL=http://127.0.0.1:8123/v1 CHESSBENCH_MAX_TOKENS=10 uv run python -m chessbench run --model local:0shot --label ashlm-base-0shot --set mini --concurrency 1
```
`local:4shot` adds four solved positions from `data/examples_prompts.json` (made by `tools/make_examples.py`; never benchmark positions).

## Training data
`training/data.py` turns a slice of the [Lichess evaluations](https://database.lichess.org/#evals) (CC0) into `data/train.jsonl`
and `data/val.jsonl`, leaving out everything related to the benchmark. Lichess refuses parallel downloads, so use one connection.
```bash
curl -r 0-536870911 https://database.lichess.org/lichess_db_eval.jsonl.zst -o data/raw/lichess_db_eval.part.zst
uv run python -m training.data data/raw/lichess_db_eval.part.zst
uv run python -m training.check_data
```
Add `--keep-val` to `training.data` when enlarging the data: `data/val.jsonl` stays as it is, so runs remain comparable.

## Training
`training/train.py` trains ashLM on single positions, grading only the move. It imports ashLM's model and optimizer, so it needs
that repo. `modal_app.py` runs it on one H100 with a hard time limit per job.
```bash
export ASHLM_REPO=<ashLM repo>
PYTHONPATH=.:$ASHLM_REPO $ASHLM_REPO/.venv/bin/python -m training.encode fen <folder with tokenizer.tiktoken> 5000000   # at most 5M
uv run --with modal modal run modal_app.py::upload --fmt fen
uv run --with modal modal run --detach modal_app.py::train --fmt fen --positions 1000000 --label ashlm-1m-fen --save
uv run --with modal modal volume get chess-ashlm ashlm-1m-fen.json data/runs/     # when it has finished
uv run python -m training.grade data/runs/ashlm-1m-fen.json      # then: python -m chessbench report
```
For long runs add `--save-every 1000` (about 96 s per save) and raise `--max-minutes`. If the run dies, start the same command
again with `--resume`: it continues from the last save and refuses if the settings differ. The 5M run:
```bash
uv run --with modal modal run --detach modal_app.py::train --fmt fen --positions 5000000 --eval-every 1000 --save-every 1000 --max-minutes 110 --save --label ashlm-5m-fen
```
Tests for the trainer need ashLM's Python:
`PYTHONPATH=.:$ASHLM_REPO ASHLM_TOKENIZER=<tokenizer folder> $ASHLM_REPO/.venv/bin/python -m pytest tests/test_train.py`

## RL
```bash
uv run python -m training.score train 300000      # Stockfish scores for every legal move, about 115 positions/s
uv run python -m training.score val 3000
PYTHONPATH=.:$ASHLM_REPO $ASHLM_REPO/.venv/bin/python -m training.encode_rl <folder with tokenizer.tiktoken>
uv run --with modal modal run modal_app.py::upload --fmt rl
uv run --with modal modal run --detach modal_app.py::rl --label ashlm-rl --save --runs '[{"steps":1900,"lr_frac":0.06,"penalty":-0.5,"variety":0.02,"eval_every":100,"max_minutes":46}]'
```
`--runs` takes a list, so several short tests can share one job. Only runs with `--save` answer the benchmark; choose settings
on validation. Then fetch the JSON and grade it as above.

## Tactics
The published model, [justanurag/ashLM-chess](https://huggingface.co/justanurag/ashLM-chess), adds puzzles and a second RL run
to the 5M model. Get part of the [Lichess puzzles](https://database.lichess.org/#puzzles) as `data/raw/lichess_db_puzzle.part.zst`.
```bash
uv run python -m training.puzzles data/raw/lichess_db_puzzle.part.zst
PYTHONPATH=.:$ASHLM_REPO $ASHLM_REPO/.venv/bin/python -m training.mix <folder with tokenizer.tiktoken> 2200000 2200000
uv run --with modal modal run modal_app.py::upload --fmt tactics
uv run --with modal modal run --detach modal_app.py::train --fmt tactics --start ashlm-5m-fen --positions 4400000 --lr-frac 0.5 --decay 0.8 --eval-every 1000 --save-every 3000 --max-minutes 80 --save --label ashlm-tactics
```
Then score `tac_train` and `tac_val` with `training.score`, rebuild and upload `rl.npz` as above, raise `timeout` on `rl_h100`
(about 30 minutes for this run), and start RL from the new model:
```bash
uv run --with modal modal run --detach modal_app.py::rl --label ashlm-tactics-rl --start ashlm-tactics --compare ashlm-rl --save --runs '[{"steps":1350,"lr_frac":0.06,"penalty":-0.5,"variety":0.02,"eval_every":100,"max_minutes":31.5}]'
```

## Publish
```bash
PYTHONPATH=.:$ASHLM_REPO $ASHLM_REPO/.venv/bin/python tools/export_hf.py data/models/ashlm-tactics-rl.pt <release folder of ashLM-base> tools/model_card.md data/hf_export
cp tools/chess_move.py data/hf_export/
hf upload justanurag/ashLM-chess data/hf_export .
```
`tools/chess_move.py` is the small script people use to ask the model for a move.

## Play against it in the browser
```bash
uv run demo/server.py      # then open http://127.0.0.1:8000
```
The first run fetches ashLM's code into `data/ashLM` and, unless `data/hf_export` exists, the 5.2 GB weights from Hugging Face.
It needs about 8 GB of free memory. `demo/index.html` is the board; `demo/server.py` checks the rules and asks the model.
The model may play only legal moves here, and the page shows its five favourite moves and how sure it was.

## Full games
```bash
PYTHONPATH=.:$ASHLM_REPO:<this project's site-packages> $ASHLM_REPO/.venv/bin/python tools/chess_server.py <release folder of ashLM-base> <weights .pt>
CHESSBENCH_BASE_URL=http://127.0.0.1:8124/v1 uv run python -m chessbench play --model local:legal --label ashlm-rl-legal --opponent stockfish:elo1320 --games 20
```
`local:strict` plays the model's own answer, and an illegal move loses. `local:legal` allows only legal moves.
