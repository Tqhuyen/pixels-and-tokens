# 15 · Two AIs, one drawing: diffusion models and the noise

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

`diffusion.py` trains a small class-conditional DDPM (U-Net, no attention, T = 1000, linear betas 1e-4 to 0.02, classifier-free guidance 2) on MNIST in plain JAX on one L4 GPU, and grades the drawings with a separately trained digit reader (98.87% on real test digits).

| run | parameters | training | 500 requested digits read correctly |
|---|---|---|---|
| `tiny` | 66,905 | 14 min | 99.8% |
| `small` | 383,617 | 14 min | 99.6% |
| `draw` | 1,523,969 | 40 min | 100% |

Each run draws the same 64 slots from the same fixed noise at every checkpoint. `draw` reads 26 of 64 at step 500, 54 at 1,000 and 63 at 2,000; `tiny` 52 of 64 at step 2,000, after 8.1 s of training.

Same noise, different networks: the Pearson correlation between the `tiny` and `draw` drawings of the same slot (same seed, same digit) is 0.895 on average over the 64 slots, against 0.52 for the same digit from different seeds (`small` vs `draw`: 0.929). Asked for "any digit", `tiny` and `draw` pick the same digit from the same noise in 38 of 64 slots. Kadkhodaie, Guth, Simoncelli and Mallat (ICLR 2024, "Generalization in diffusion models arises from geometry-adaptive harmonic representations") report the same effect for networks trained on non-overlapping halves of a face dataset.

| file | what it is |
|---|---|
| `diffusion.py` | U-Net, DDPM training and sampling, the judge, exams |
| `logs/*.json` | loss curve per noise level, the judge's reading of the 64 slots at every mark, final scores and confusion |
| `nets/*.pkl` | final EMA weights; `nets/judge.pkl` the digit reader |

```bash
pip install -U "jax[cuda12]"
python diffusion.py '{"name": "tiny", "ch": 8, "blocks": 1, "minutes": 14}'
```
