# 16 · Federated Snake: eight phones that never share a game

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

The Snake network of video 4 (132,077 parameters, PPO in plain JAX) as eight clients on one L4 GPU. Client *i* only ever sees apples in its own slice of the 10×10 board (eight pizza slices cut along the axes and diagonals). Every run trains for 12 minutes from the same random network; the shared model is the average of the eight clients' weights and is tested on the whole board (512 greedy games).

| run | what is sent | uploads | shared model, whole board | clients in their own slice |
|---|---|---|---|---|
| `alone` | nothing | 0 | 0.1 apples | 29-59 (on the whole board: 0.2-0.3) |
| `pooled` | every client's update at every step | 35,164 MB | 36.9 | 40-52 |
| `fedavg_4` | weights, averaged every 4 iterations (130 rounds) | 549 MB | 20.9 | 18-35 |
| `fedavg_128` | weights, averaged every 128 iterations (4 rounds) | 16.9 MB | 0.3 | up to 38 before a round, ≤ 0.9 right after it |
| `fedprox_128` | as `fedavg_128`, plus a pull of 0.1 × (w − w_global) | 16.9 MB | 0.1 | under 2 all the way |

The `prox` strength was not tuned; 0.1 was the only value tried.

| file | what it is |
|---|---|
| `fed.py` | rules (`Game(seed, region)`), slices, JAX game, network, PPO, the five modes, exams |
| `logs/*.json` | every exam of every client and of the shared model, rounds, traffic, practice curve |
| `games/*_final.json` | the seeded test games at the end, moves only |
| `nets/*_global.pkl` | the final shared model of each run; `nets/alone_client*.pkl` the eight lonely experts |

```bash
pip install -U "jax[cuda12]"
python fed.py '{"name": "fedavg_4", "mode": "fedavg", "local": 4, "probe": 32}'
```
