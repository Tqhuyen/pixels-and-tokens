# 22 · Connect Four: a 157k-parameter network against GPT-6, Claude and Gemini

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

The network is `selfplay` from [video 14](../14-connect4-practice-partner) (PPO against itself, 40 minutes on one L4 GPU), copied to plain numpy (`c4_core.py`; `check.py` compares it with the JAX original). The language models get the rules, the board as text and the move list, with no code or tools. 10 openings of 4 random moves, each played as first and as second player. Run as a Kaggle Benchmarks task (`c4_task.py`), 29 to 31 December 2026.

| model | games | wins | draws | losses | blocks missed | $ total | s per move |
|---|---|---|---|---|---|---|---|
| GPT-6 Luna | 20 | 3 | 0 | 17 | 4 of 28 | 0.17 | 19 |
| GPT-6.2 Sol | 20 | 8 | 1 | 11 | 0 of 38 | 2.52 | 15 |
| GPT-6.3 Astra | 20 | 8 | 0 | 12 | 1 of 35 | 5.72 | 22 |
| Claude Sonnet 5.5 | 17 | 7 | 1 | 9 | 0 of 24 | 5.18 | 23 |
| Gemini 3.6 Flash | 8 | 2 | 1 | 5 | 0 of 24 | 2.61 | 28 |

- A depth-4 alpha-beta searcher scores 10 wins, 1 draw, 9 losses against the same network on the same 20 games.
- The network picks a move in about 1.4 ms in numpy on a laptop.
- The network misses blocks too: 5 of 30 against Astra.
- 7 of Astra's 12 losses end the same way: its forced block opens the square above, which completes four.
- Claude Sonnet and Gemini Flash have fewer than 20 games because the daily budget ran out. One Claude loss is a forfeit: it used the whole 16,000-token answer limit three times on one move.

`games/` has every game (moves, the network's value per turn, the end of each model answer). `python analyze.py` recomputes the table.
