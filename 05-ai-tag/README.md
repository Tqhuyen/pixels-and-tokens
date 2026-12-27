# 05 · Two AIs play tag

Video: *I Trained Two AIs to Play Tag. Math Predicted the Winner.* on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

Red chases, blue runs, in an 11×11 room with a 3×3 block in the middle. Red moves first, then blue; anyone can step or stay; red wins by stepping onto blue, blue wins by lasting 100 moves. Both players are small convolutional networks (154,286 parameters each) that see the room as an 11×11 picture and learn by self-play with PPO.

| file | what it does |
|---|---|
| `tag.py` | the rules (a reference Python game and a JAX version that are checked against each other), the network, PPO for both sides, the runs |
| `solve.py` | perfect play by brute force: ticks to catch from every position, for one and two chasers |
| `export.py` | seeded games and the 256-room swarms used in the film |
| `nets/` | the final networks of every run (`pickle` of numpy arrays: `{"c": chaser, "r": runner}`) |
| `runs/<run>.json` | the training log of every run: catch rate and moves to catch at every moment, and 20 seeded games |

## Runs

| run | chasers | who learns | starts from |
|---|---|---|---|
| `duel` | 1 | both | random |
| `school` | 1 | runner only | `duel` |
| `rematch` | 1 | both | `school` |
| `team` | 2 | both | `duel` |
| `school_team` | 2 | runner only | `team` |

```bash
pip install -U "jax[cuda12]"
python tag.py '{"name": "duel", "chasers": 1, "minutes": 20}'
python solve.py pillar 1 perfect_1.npz   # a few seconds
python solve.py pillar 2 perfect_2.npz   # about half a minute
```

## Perfect play

| | starting positions | caught with perfect play | moves needed |
|---|---|---|---|
| one chaser | 8,436 | none | never |
| two chasers | 632,184 | all | 21 at most, 15.0 on average |

Starting positions are the ones the game uses: every chaser at least 6 steps from the runner.
