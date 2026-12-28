# 13 · One line of code beat my Breakout AI

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A convolutional network (357,516 parameters, PPO in plain JAX, one L4 GPU) learns Breakout on a 16×20 court from a picture plus one "trail" pixel that shows where the ball just was. Reward: +1 per brick, −1 per dropped ball. `tracker.py` is the one-line baseline: move the paddle's centre toward the ball's column.

| player | bricks per game (of 64) | whole wall cleared | games ending with a ball stuck in a loop |
|---|---|---|---|
| `main`, 29 min | 51.0 | 1.7% | 3.1% (4,096 games) |
| `main_more`, `main` + 30 min | 58.5 | 10.8% | 33% (4,096 games) |
| `lose5`: dropping a ball costs 5, 20 min | 24.7 | 0 | 0 |
| `blind`: no trail pixel, 12 min | 17.1 | 0 | 0 |
| `blind_lose5`, 15 min | 11.7 | 0 | 0 |
| `tracker.py` | 61.3 | 20% | 80%, never drops a ball (300 games, seeds 1000-1299) |

`main` learns nothing for its first ~46 s (0.7 bricks), then 11.7 at 63 s and 26.3 at 3 min; at the end the ball spends 18-19% of the ticks above the bricks and 58% of the bricks are broken from behind.

| file | what it is |
|---|---|
| `breakout.py` | rules (`Game`), JAX game, network, PPO, exams |
| `tracker.py` | the one-line player on the reference rules |
| `logs/*.json` | every exam and the 20 seeded games move by move |
| `nets/*.pkl` | final weights |

```bash
python tracker.py 1000 1300
pip install -U "jax[cuda12]"
python breakout.py '{"name": "main", "minutes": 29}'
```
