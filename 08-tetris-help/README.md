# 08 · I tried to help my AI learn Tetris

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A small convolutional network (130,797 parameters, PPO in plain JAX, one L4 GPU, 4,096 games at once) learns Tetris on a 10×20 well. One decision per piece: a rotation and a column (40 actions). Reward: lines `[0, 1, 3, 5, 8]` for 1-4 rows, times 0.1; the "help" is `holes` (minus that much per new hole) and `death` (minus that much for topping out).

| run | holes penalty | death penalty | training minutes | lines per game (greedy, 1,024 games) | best game | holes when the game ends |
|---|---|---|---|---|---|---|
| `main` | 0.3 | 10.0 | 64 | 3.9 | 9 | 11.2 |
| `lines_only` | 0.0 | 0.0 | 10 | 7.4 | 11 | 46.2 |
| `lines_long` | 0.0 | 0.0 | 50 | 13.8 | 28 | 38.0 |
| `no_holes` | 0.0 | 10.0 | 10 | 3.7 | 10 | 48.5 |
| `no_death` | 0.3 | 0.0 | 10 | 0.0 | 0 | 7.6 |

`main` clears 0.2 lines per game after 23 minutes. `lines_only` reaches 5.3 after 2 minutes. `no_death` (the hole penalty alone) never clears a line in 10 minutes.

| file | what it is |
|---|---|
| `tetris.py` | rules (`Game`), JAX game, self test, network, PPO, exams |
| `logs/*.json` | every exam and the 20 seeded games of each mark |
| `nets/*.pkl` | final weights |

```bash
pip install -U "jax[cuda12]"
python tetris.py '{"name": "lines_only", "holes": 0, "death": 0, "minutes": 10}'
```
