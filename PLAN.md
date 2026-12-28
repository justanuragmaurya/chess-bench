# Training plan: small chess LLM

**Goal:** match frontier models at choosing chess moves. Most of the skill comes from supervised training; RL finishes it.

**Model:** ashLM-base (justanurag/ashLM-base), Anurag's own model trained from scratch. Switched from Qwen3-0.6B on 28 Dec 2026.
The result is a chess-only model, separate from the ashLM chat model.

## Decided
- One skill: pick a good move in any position. Mixed openings, middlegames, tactics and endgames, not only puzzles.
- Output is the move only, no reasoning.
- No legal-move list and no forced legality in training. Forced legality (the harness) is on only when people play it.
- The headline score is without the harness. A with-harness score is reported separately (not built yet).
- RL reward: legal moves 0 to 1 by quality; illegal moves negative (see defaults).
- The benchmark positions stay private for now (`data/` is not in git). They will be released later as a separate chess benchmark.

## Targets (skill, mini set, medium effort, 28 Dec 2026)
| Milestone | Skill |
|---|---|
| **ashLM-base before chess training, no examples** | **-85 (0% legal)** |
| ashLM-base, four solved examples in the prompt | -76 (10% legal, by luck) |
| Untrained Qwen3-0.6B, direct answer | -85 (0% legal) |
| Beat random moves | above ~10 |
| Claude Opus 5.6 | 82 |
| GPT-6.3 Astra | 91 |

Confirm any claimed match on the full 200 positions, with the frontier models run on the same 200.

## Steps
1. **Baseline: done.** ashLM-base, mini set, run on the Mac: 0/40 legal with no examples (31 of 40 answers copy the
   `<uci>` placeholder). With four solved examples: 4/40 legal, but all 40 answers are `f7f5`, copied from an example.
   (Qwen3-0.6B before the switch: 0/40 direct, 0/40 thinking, 31/40 with legal moves listed but no better than random.)
2. **Data: done for the small runs.** First 134 MB of the Lichess evaluations (CC0): 1,372,840 training and 13,901 validation
   positions, all with legal moves. No benchmark position, mirror image, or later position from a benchmark game is in
   either set. Mix: 29% with 29+ pieces, 31% with 21-28, 19% with 11-20, 21% with 10 or fewer.
   Stored moves give away 0.35% win probability on average against a fresh Stockfish search (160 checked).
   *Still needed:* about 400 MB more for the 5M run (step 4). Only 37% of positions have other moves scored, so RL (step 5)
   needs its own Stockfish scores for every legal move.
3. **Small supervised runs.** First adapt ashLM's code: chess data loader, one GPU instead of 8. Then 100k, then 1M positions. Plot benchmark skill and legal-move rate against data size.
   *Decision: scale up only if the curve is still climbing.*
4. **Large supervised run.** About 5M positions on Modal (more if the speed test allows). Continue until at least 90% legal on unseen positions
   and the score flattens.
5. **RL (GRPO).** Start from step 4. Track legal-move rate and legal-move quality separately.
   Keep the step 4 model as the comparison, so RL's contribution is measured.
   ashLM's math RL collapsed twice (about steps 75 and 197): keep its fixes, i.e. embeddings frozen, low learning rate,
   save the best checkpoint, stop automatically if reward halves.
6. **Final test.** Full 200 positions, then full games.

## Settled defaults
- **Model:** ashLM-base: 918M working parameters (1.68B with embedding tables), 2,048-token context. The final chat/RL
  version is not the starting point: chat and math training does not help chess.
- **Tokens:** ashLM splits every normal move into 4 tokens and a one-symbol-per-square board into exactly 64;
  plain FEN averages 47 but is cut unevenly.
- **Board format:** train plain FEN and one-symbol-per-square on the same 100k positions; keep the better one.
  Frontier models keep their current prompt, and results say so.
- **Illegal-move penalty:** start at -0.5, then try -0.25 and -1 in short runs at the RL stage.

## Compute: Modal, $25 total cap
Prices from modal.com/pricing, 28 Dec 2026. "All-in" adds 4 CPU cores and 16 GiB memory.

| GPU | GPU per hour | All-in per hour | Hours for $25 |
|---|---|---|---|
| H100 | $4.29 | $4.61 | 5 |
| A100 80 GB | $2.69 | $3.01 | 8 |
| A100 40 GB | $2.19 | $2.51 | 10 |
| L40S 48 GB | $1.99 | $2.31 | 11 |
| A10 24 GB | $0.99 | $1.31 | 19 |
| L4 24 GB | $0.74 | $1.06 | 24 |

| Spend | Budget |
|---|---|
| Speed test on 2-3 GPUs, a few minutes each | $1 |
| Small runs: 100k x 2 formats, then 1M | $3 |
| Large supervised run, about 5M positions | $9 |
| RL, including penalty tests | $6 |
| Reserve for failed runs | $6 |

- ashLM's pretraining ran at about 85,000 tokens/s per H200. If one H100 gets close and a position takes ~75 tokens,
  1M positions costs about $1.20 and 5M about $6. **Not measured for chess training**; the speed test replaces it.
- Expected total: about $15-19. Modal credit on 29 Dec 2026: $27.48.
- Baseline and data preparation run on the Mac for free.
- Modal can interrupt GPU jobs, and one call runs at most 24 hours: save checkpoints often and resume from them.
- Do not pin a region (1.15-1.75x price). Give every job a time limit so a stuck run cannot spend the budget.

## Open
- Train a smaller ashLM from scratch on the same 1M chess positions, to see whether English pretraining helps? Not decided.
