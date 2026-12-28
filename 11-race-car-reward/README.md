# 11 · Paid for speed, it drove slower laps

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A small convolutional network (168,910 parameters, PPO in plain JAX, one L4 GPU) drives a top-down car from a 17×17 picture that turns with the car. It practices on 1,024 random tracks and is tested greedily on 256 tracks it never saw (3 laps each). `drive.py` holds the integer rules (reference `Game` and JAX version, checked tick by tick), the track builder, the network, training and the exams.

| run | reward | finished new tracks | fastest lap on new tracks |
|---|---|---|---|
| `racer` | 0.1 per checkpoint of progress, −1 for a crash | 0% at 10 s, 15% at 17 s, 75% at 21 s, 95% at 2 min, 100% at 45 min | 125 ticks at 21 s → 113 at 45 min |
| `speed` | 0.05 × speed/8 every tick, −1 for a crash | 99% at 12 min | 121 ticks |

On the 23 official tracks at the end, both cars average speed 7.7 of 8, but `speed` drives 6.8% farther (4,251 vs 3,979 cells) and is slower on all 23. `racer` drives flat out 98% of the ticks on the oval and 80% on the hairpins track; there, the heading changes by 8.0 units over the next 8 ticks when it is at speed ≤ 6, against 3.6 when it is at full speed.

| file | what it is |
|---|---|
| `drive.py` | rules, tracks, network, PPO, exams |
| `logs/racer.json`, `logs/speed.json` | every exam and the official runs (one action digit per tick) |
| `logs/tracks.json` | constants and the 23 official tracks |
| `runs/*_final.npz` | full states of the official runs at the end |
| `nets/*.pkl` | final weights |

```bash
pip install -U "jax[cuda12]"
python drive.py '{"name": "racer", "minutes": 45}'
```
