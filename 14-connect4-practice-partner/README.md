# 14 · Connect Four: the practice partner decides what you learn

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

Two copies of the same network (157,264 parameters, PPO in plain JAX, one L4 GPU). `selfplay` practices against itself for 40 minutes; `pushover` practices only against a random player for 12 minutes. Both are tested on a ladder: 100 games against each opponent (50 seeded openings, each played as first and as second player), greedy play.

Win rate (draws not counted as wins):

| opponent | pushover, 12 min | selfplay, 11 min | selfplay, 40 min |
|---|---|---|---|
| random | 99% | 99% | 100% |
| search depth 1 | 66% | 76% | 81% |
| depth 2 | 10% | 55% | 65% |
| depth 3 | 15% | 54% | 54% |
| depth 4 | 5% | 47% | 57% |
| depth 5 | 3% | 38% | 51% |
| depth 6 | 1% | 38% | 40% |

- Untrained, the network drops every piece into the rightmost column until it is full; that already beats the random player 76% of the time.
- 20 seeded games against the depth-4 searcher: `pushover` wins 2, `selfplay` (40 min) wins 13 and draws 1.
- Self-play practice games: the first player won 52% of the first 200 updates and 19% of the last 400; draws went from 2% to 54%.
- `logs/cross.json`: 12 snapshots, 100 games per pair; every newer snapshot scores at least 50% against every older one except 40 min vs 35 min (46.5%).

| file | what it is |
|---|---|
| `connect4.py` | rules, JAX game and alpha-beta searchers, network, PPO, ladder |
| `logs/*.json` | every ladder exam, seeded games with the network's move probabilities, practice curve |
| `nets/*.pkl` | final weights |

```bash
pip install -U "jax[cuda12]"
python connect4.py '{"name": "selfplay", "minutes": 40}'
python connect4.py '{"name": "pushover", "opponent": "random", "minutes": 12}'
```
