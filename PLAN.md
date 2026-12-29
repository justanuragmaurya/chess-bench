# Training plan: small chess LLM

**Goal:** match frontier models at choosing chess moves. Most of the skill comes from supervised training; RL finishes it.

**Model:** ashLM-base (justanurag/ashLM-base), Anurag's own model trained from scratch. Switched from Qwen3-0.6B on 28 Dec 2026.
The result is a chess-only model, separate from the ashLM chat model.

## Decided
- One skill: pick a good move in any position. Mixed openings, middlegames, tactics and endgames, not only puzzles.
- Output is the move only, no reasoning.
- No legal-move list and no forced legality in training. Forced legality (the harness) is on only when people play it.
- The headline score is without the harness. A with-harness score is reported separately (full games only: `local:legal` in `tools/chess_server.py`).
- RL reward: legal moves 0 to 1 by quality; illegal moves negative (see defaults).
- The benchmark positions stay private for now (`data/` is not in git). They will be released later as a separate chess benchmark.

## Targets (skill, mini set, medium effort, 28 Dec 2026)
| Milestone | Skill |
|---|---|
| **ashLM-base before chess training, no examples** | **-85 (0% legal)** |
| ashLM-base, four solved examples in the prompt | -76 (10% legal, by luck) |
| Untrained Qwen3-0.6B, direct answer | -85 (0% legal) |
| ashLM after 1M positions (step 3) | 20 (22 on the full 200; 92% legal there) |
| ashLM after 5M positions (step 4) | 62 (55 on the full 200; 98% legal there) |
| **ashLM after RL (step 5)** | **62 on the full 200, 100% legal there** |
| **ashLM after tactics + RL (step 7, published)** | **68 on the full 200, 100% legal there** |
| Beat random moves | above ~10: **done**, clear on the full 200 |
| Claude Opus 5.6 | 82 (87 on the full 200) |
| GPT-6.3 Astra | 91 (87 on the full 200) |

Confirm any claimed match on the full 200 positions, with the frontier models run on the same 200.

## Steps
1. **Baseline: done.** ashLM-base, mini set, run on the Mac: 0/40 legal with no examples (31 of 40 answers copy the
   `<uci>` placeholder). With four solved examples: 4/40 legal, but all 40 answers are `f7f5`, copied from an example.
   (Qwen3-0.6B before the switch: 0/40 direct, 0/40 thinking, 31/40 with legal moves listed but no better than random.)
2. **Data: done.** First 537 MB of the Lichess evaluations (CC0): 6,134,545 training positions (1,372,840 of them from the
   first 134 MB, used in step 3) and 13,901 validation positions, unchanged since step 2. Sampled moves are
   all legal. No benchmark position, mirror image, or later position from a benchmark game is in either set. Mix in step 3: 29% with 29+ pieces, 31% with 21-28, 19% with 11-20,
   21% with 10 or fewer. The larger set has fewer nearly full boards (22% against 28% in validation).
   Stored moves give away 0.35% win probability on average against a fresh Stockfish search (160 checked).
   Only 37% of positions have other moves scored, so RL (step 5)
   needs its own Stockfish scores for every legal move.
3. **Small supervised runs: done** (29 Dec 2026, one H100, about $3.60 including a lost run).

   | Run | Legal, validation | Stockfish's move, validation | Skill, full 200 | Legal, full 200 |
   |---|---|---|---|---|
   | 100k x 2 passes, squares | 61.7% | 8.9% | -33 | 62% |
   | 100k x 2 passes, FEN | 65.4% | 9.2% | -18 | 74% |
   | **1M x 1 pass, FEN** | **90.2%** | **21.9%** | **22 (12 to 32)** | **92%** |

   Validation = 2,000 positions. FEN beat squares by 2.9 standard errors on legal moves, so FEN is the format from here on.
   *Decision: the curve is still climbing, so step 4 is worth running.*
   Weak spots of the 1M model: 50% legal when in check (94% otherwise); 63% of its illegal moves leave the king in
   check; endgame skill 3, against 56 in openings.
4. **Large supervised run: done** (29 Dec 2026, one H100, about $7.30 including a deliberate stop and resume).

   | Run | Legal, validation | Stockfish's move, validation | Validation loss | Skill, full 200 | Legal, full 200 |
   |---|---|---|---|---|---|
   | 1M x 1 pass | 90.2% | 21.9% | 0.528 | 22 (12 to 32) | 92% |
   | **5M x 1 pass** | **97.1%** | **33.0%** | **0.422** | **55 (47 to 64)** | **98%** |

   The gain over 1M is clear: +33 (+23 to +45) on the same 200 positions. By category: opening 79, endgame 62 (was 3),
   tactical 50, middlegame 44. Legal when in check: 85% (was 50%).
   *What is left is move quality, not rules:* illegal moves cause 9% of the lost points; without them skill would be 58.
   51 of the 200 answers give away 20+ points of win probability, and they cause 85% of the loss.
   Still below stockfish:elo1320 (78 on the same 200, a clear difference). On the 40 mini positions GPT-6.3
   Astra is ahead by 29 (+8 to +46), a clear gap, and Claude by 20 (-2 to +40): too few positions to call, but not a match.
   *The 90% legal target is met; the score has not flattened,* so more supervised data would probably still help.
5. **RL (GRPO): done** (29 Dec 2026, one H100, about $5.10: $1.90 of tests, $3.17 for the main run).
   The model tries 8 moves per position; each is pushed up or down by its Stockfish score against the model's own average.
   Main run: 1,900 steps of 256 positions, from 234,700 positions the model had not seen; best model at step 1,500.

   | Model | Validation skill (2,950) | Skill, full 200 | Legal, full 200 | 20+ point mistakes, full 200 |
   |---|---|---|---|---|
   | Step 4 | 57.9 | 55 (47 to 64) | 98% | 51 |
   | **After RL** | **62.8** | **62 (55 to 69)** | **100%** | **44** |

   *RL helped:* +4.9 on validation (+2.4 to +7.3), a clear gain, though slightly flattered because validation also picked
   the best step. On the benchmark +6.5 (-1 to +14): same direction, too few positions to prove alone.
   It picks Stockfish's exact move less often (30.6%, was 33.0%): it learned to avoid bad moves, not to copy the best one.
   Legal moves on validation barely changed (97.5%, was 97.1%), so it still breaks the rules about once in 40 moves.
   Test results (120 steps, validation skill from 57.9): learning rate 0.02 / 0.06 / 0.2 gave 59.0 / 59.8 / 58.4;
   penalty -0.25 / -0.5 / -1 gave 59.0 / 60.2 / 60.2; variety bonus 60.2, no difference. No collapse.
6. **Final test: done** (29 Dec 2026). All on the same 200 positions, medium effort:

   | Model | Skill | Opening | Middlegame | Tactical | Endgame |
   |---|---|---|---|---|---|
   | GPT-6.3 Astra | 87 (81 to 92) | 85 | 69 | 97 | 86 |
   | Claude Opus 5.6 | 87 (81 to 92) | 91 | 70 | 91 | 91 |
   | stockfish:elo1320 | 78 (73 to 83) | 81 | 79 | 73 | 88 |
   | **ashLM after RL** | **62 (55 to 69)** | 79 | 76 | 45 | 74 |

   **The goal is not met:** both frontier models are ahead by 25 (about +15 to +35). In middlegames ashLM is level with them
   (+6 to +7, too close to call); the gap is mostly tactics (about 50 points), where they can calculate and ashLM cannot.

   Full games from the starting position, after RL ("legal only" = the harness; otherwise an illegal move loses):

   | Opponent | Mode | Games | Won | Drawn | Lost |
   |---|---|---|---|---|---|
   | random moves | own answer | 10 | 6 | 4 | 0 |
   | stockfish:elo1320 | own answer | 10 | 0 | 3 | 7 (1 by illegal move) |
   | stockfish:elo1320 | legal only | 20 | 1 | 10 | 9 |
   | GPT-6.3 Astra | legal only | 4 | 0 | 0 | 4 |
   | Claude Opus 5.6 | legal only | 4 | 3 | 0 | 1 |

   *Read these with care.* All 3 wins over Claude are illegal moves by Claude (2 of them the same game move for move) in
   positions that were level (49%) or that Claude was winning (90%); the one game played out was lost by checkmate.
   Every draw is by repetition, and players see only the current position, so neither side can avoid one: in 6 of
   the 10 harness draws with stockfish:elo1320 ashLM was losing badly, and it let 2 won games against random moves slip.
   4 games per frontier model is far too few to rank anyone; the 200 positions are the fair comparison.
7. **Tactics, then RL again: done** (29 Dec 2026, one H100, $9.20 of a $9.50 limit). Published as
   [justanurag/ashLM-chess](https://huggingface.co/justanurag/ashLM-chess).
   Started from the step 4 model, not the step 5 one: 4.4M positions (2.2M Lichess puzzles, 1.13M new ordinary, 1.07M seen before),
   then 1,350 RL steps on a mix of ordinary and tactical positions (best at step 1,100).
   The best model is chosen by 0.75 x ordinary + 0.25 x tactical validation skill, decided before the run.

   | Model | Ordinary (2,950) | Tactical (1,992) | Combined | Skill, full 200 | Legal, validation |
   |---|---|---|---|---|---|
   | Step 5 (RL) | 62.8 | 38.5 | 56.7 | 62 (55 to 69) | 97.5% |
   | Tactics, supervised | 60.5 | 69.8 | 62.9 | 66 (58 to 74) | 97.5% |
   | **Tactics + RL: `ashlm-tactics-rl`** | **65.5** | **69.5** | **66.5** | **68 (60 to 75)** | **98.2%** |

   *Clearly better than step 5 on validation:* ordinary +2.7 (+0.4 to +5.0), tactical +31 (+28 to +34); slightly flattered,
   because validation also picked the step. On the benchmark +5.8 (-3 to +15): same direction, too few positions to prove alone.
   There tactics rose 45 to 66, but middlegames fell 76 to 58 (-18, range -37 to -1). Ordinary validation does not show
   a loss, so this may be the luck of 50 positions, but it is not ruled out.
   Supervised puzzles alone cost ordinary skill; RL won it back (+5.0) and kept the tactics (-0.3, no real change).
   A second RL round (540 steps, $0.92) never beat its starting point: 64.7 to 66.1, against 66.5. RL has flattened here.
   **Still not a match:** GPT-6.3 Astra is ahead by 19.5 (11 to 28) and Claude Opus 5.6 by 19.1 (11 to 27); it was 25.
   stockfish:elo1320 is ahead by 11 (1 to 20). Weakest on rules: 88% legal when in check, 99% otherwise.
   Full games were not replayed with this model.

## Settled defaults
- **Model:** ashLM-base: 918M working parameters (1.68B with embedding tables), 2,048-token context. The final chat/RL
  version is not the starting point: chat and math training does not help chess.
- **Tokens:** ashLM splits every normal move into 4 tokens and a one-symbol-per-square board into exactly 64;
  plain FEN averages 47 but is cut unevenly.
- **Board format:** plain FEN, chosen in step 3 over one symbol per square.
  Frontier models keep their current prompt, and results say so.
- **Illegal-move penalty:** -0.5, confirmed in step 5 (-0.25 was worse, -1 no better).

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

- **Measured:** one H100 trains 980 positions/s, so 1M costs about $1.30 plus $0.20 of startup; 5M about $6.50 and
  90 minutes. A100 40 GB and L40S ran out of memory at 512 positions per pass and were not retested: they cost about
  half as much per hour but have about a third of the computing power.
- Spent: about $25: $16 for steps 3 to 5 (estimated from run times) and $9.20 for step 7 (Modal's bill).
- Saving progress takes about 96 s each time (12 GB), so save every 1,000 steps or less often.
- Modal credit on 29 Dec 2026: $27.48.
- Baseline and data preparation run on the Mac for free.
- Modal can interrupt GPU jobs, and one call runs at most 24 hours: save checkpoints often and resume from them.
- Do not pin a region (1.15-1.75x price). Give every job a time limit so a stuck run cannot spend the budget.

## Open
- Train a smaller ashLM from scratch on the same 1M chess positions, to see whether English pretraining helps? Not decided.
