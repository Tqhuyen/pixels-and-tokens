# 07 · My AI broke the #1 rule of 2048

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A small convolutional network (151,253 parameters) learns 2048 from scratch with PPO in plain JAX: 8,192 boards at once, reward = log2 of every merged tile, one L4 GPU. `g2048.py` holds the reference rules (`Game`, seeded tiles so every player gets the same tiles for the same seed and moves), the JAX version (checked move by move by `selftest()`), the network, training and exams.

| practice | greedy exam mean score | biggest tile in a corner at the end | first tile |
|---|---|---|---|
| 0 s | 1,408 | 8% | |
| 5 s | 2,295 | 78% | |
| 15 s | 6,609 | 11% | 1024 at 10 s |
| 20 s | 8,595 | 9% | 2048 |
| 90 s | 16,161 | 5% | 4096 |
| 17 min | 42,843 | 2% | 8192 |
| 52 min (2,048 games) | 57,967 | 2% | 2048 in 91%, 4096 in 52%, 8192 in 3% |

Where the biggest tile sits, over the 57,587 moves of the 20 seeded games at the end: top row 98% of the time; when it is a 4096, a corner 5%, the two middle cells of the top row 94%. DOWN is 0.1% of the moves.

Baselines on seeds 1000-1299 with the same rules: a strict corner bot (UP, else LEFT, else RIGHT, else DOWN) averages 2,514 (best 7,436, no 1024); random legal moves average 1,092.

`nomask`: the network may press moves that change nothing (8 in a row end the game). All 512 games at 0 s end stuck; after 8 minutes the mean is 9,556, while `main` passed 30,000 by 7 minutes.

| file | what it is |
|---|---|
| `g2048.py` | rules, JAX game, network, PPO, exams |
| `logs/*.json` | every exam and the practice curve |
| `nets/*.pkl` | final weights |
| `games/official_final.npz` | the 20 seeded games at the end, every board |
| `games/best_147656.npz` | best exam game (sampled play, stopped at the 6,000-move cap), every board |

```bash
pip install -U "jax[cuda12]"
python g2048.py '{"name": "main", "minutes": 52}'
```
