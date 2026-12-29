---
license: apache-2.0
language:
- en
base_model: justanurag/ashLM-base
base_model_relation: finetune
pipeline_tag: text-generation
tags:
- chess
- reinforcement-learning
- grpo
- from-scratch
---

# ashLM-chess

A small language model that picks chess moves. It reads a position as text (FEN) and answers with one move, such as `f1b5`.
It does not search or think ahead: the move comes straight from the network.

It is a finetune of [ashLM-base](https://huggingface.co/justanurag/ashLM-base), a language model trained from scratch by Anurag
([@oganuragmaurya](https://x.com/oganuragmaurya)). Before this training, ashLM-base made 0 legal moves in 40 positions.

Training and benchmark code: https://github.com/justanuragmaurya/chess-bench · Model code: https://github.com/justanuragmaurya/ashLM

## Results

200 held-out positions from real Lichess games, 50 of each kind. **Skill:** 100 = Stockfish's choice every time, 0 = random legal
moves. An illegal move loses everything the position was worth. No model gets a list of legal moves.
GPT and Claude may reason before they answer; ashLM-chess cannot.

| Model | Skill (95% range) | Opening | Middlegame | Tactical | Endgame | Legal |
|---|---|---|---|---|---|---|
| GPT-6.3 Astra, medium effort | 87 (81 to 92) | 85 | 69 | 97 | 86 | 99% |
| Claude Opus 5.6, medium effort | 87 (81 to 92) | 91 | 70 | 91 | 91 | 98% |
| Stockfish limited to Elo 1320 | 78 (73 to 83) | 81 | 79 | 73 | 88 | 100% |
| **ashLM-chess** | **68 (60 to 75)** | 77 | 58 | 66 | 75 | 100% |

It does **not** match the frontier models: they are ahead by about 19 points (roughly 11 to 28). Single categories have only 50
positions, so treat those numbers as rough. The benchmark was never used for training or for choosing a model.

What each stage added, on separate validation positions (2,950 ordinary, 1,992 from puzzles):

| Stage | Ordinary | Tactical | Benchmark |
|---|---|---|---|
| Supervised, 5M positions | 57.9 | not measured | 55 |
| + supervised, 4.4M positions, half of them puzzles | 60.5 | 69.8 | 66 |
| **+ RL (this model)** | **65.5** | **69.5** | **68** |

Validation also picked the final checkpoint, so those numbers are slightly flattering.

## Use it

```bash
git clone https://github.com/justanuragmaurya/ashLM && cd ashLM
uv sync
curl -LO https://huggingface.co/justanurag/ashLM-chess/resolve/main/chess_move.py
uv run --with chess python chess_move.py "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
```

Add `--legal` to allow only legal moves (use this when playing games). It uses a GPU if there is one, otherwise a Mac GPU or the CPU.
The architecture is ashLM's own, so `transformers` cannot load it.

**Prompt format.** `chess_move.py` handles this. The model expects exactly 72 tokens: the first four FEN fields (board, side to move,
castling, en passant), then `<|assistant_start|>`, padded **on the left** with the bos token. It answers with the move in UCI form,
then `<|assistant_end|>`. It was not trained on any other format.

## Training

| | |
|---|---|
| Supervised 1 | 5M positions with Stockfish's best move, from the [Lichess evaluations](https://database.lichess.org/#evals) |
| Supervised 2 | 4.4M positions: 2.2M from [Lichess puzzles](https://database.lichess.org/#puzzles), 2.2M ordinary |
| RL | Simplified GRPO, 1,100 steps of 256 positions. 8 tried moves per position, each rewarded by its Stockfish score against the model's own average; illegal moves get -0.5 |
| Hardware | One H100, about 3 hours in total |
| Optimizer | Muon for matrices, AdamW for embeddings (supervised). RL changes only the transformer blocks |

Benchmark positions, their mirror images, and later positions from the same games were removed from the training data.

## Limitations

- **About 1 answer in 50 is an illegal move** (98.2% legal on 2,000 validation positions), and about 1 in 9 when in check.
- It still makes big mistakes: it lost 20 or more points of win probability in 35 of the 200 benchmark positions.
- It sees only the current position, so it cannot avoid draws by repetition.
- This version was tested on single positions, not whole games.
- Chess only: it was trained only on this prompt format, and was not tested on ordinary text.

## License

Apache 2.0. The Lichess data is CC0.
