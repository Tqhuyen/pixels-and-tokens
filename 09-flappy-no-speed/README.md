# 09 · Flappy Bird without a sense of speed

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A small convolutional network learns Flappy Bird from a 32×24 picture with PPO in plain JAX (8,192 games at once, one L4 GPU). `flappy.py` holds the reference rules (`Game`), the JAX version of the same game (checked tick by tick by `selftest()`), the network, training and the exams.

| run | sees | parameters | practice until 98% of games won (greedy exam) | final exam: 50 pipes |
|---|---|---|---|---|
| `main` | now + one tick ago | 226,027 | 120 s | 4,095 / 4,096 |
| `blind` | now only (no speed) | 225,739 | 91 s (94%), 180 s (98%) | 4,081 / 4,096 |
| `tiny` | now + one tick ago | 50,163 | 45 s (99%) | 4,086 / 4,096 |

`tiny` plays about three times more ticks per second than `main` (256k vs 84k); counted in games, both needed about 230-260 thousand games.

A hand-written thermostat rule, "flap when the bird is more than 4.75 rows below the top of the next gap", wins 674 of 1,000 games (seeds 1000-1999); it is the best of the line heights tried. Inside a pipe, at 4 rows below the gap top, the blind network flaps in 50% of the ticks when the gap after the pipe is at least 3 rows higher and in 1% when it is at least 3 rows lower (training games at the end of practice).

| file | what it is |
|---|---|
| `flappy.py` | rules, JAX game, network, PPO, exams |
| `logs/*.json` | every exam (512 games; 4,096 at the end), the 20 seeded games move by move, and the practice curve |
| `nets/*.pkl` | final weights |

```bash
pip install -U "jax[cuda12]"
python flappy.py '{"name": "blind", "frames": 1, "minutes": 12}'
```
