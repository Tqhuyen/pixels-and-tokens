# 19 · My AI was cheating: shortcut learning on CIFAR-10

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A small CNN (5 conv layers, plain JAX, 8,000 steps of 256 photos, no augmentation) on CIFAR-10. The shortcut: a 3×3 magenta square in rows 1-3, at column 1 + 3 × class. `patch100` has it on every training photo, `patch50` on a random half. Tests use all 10,000 test photos.

| model | normal test photos | square in the right place | follows a square in the wrong place |
|---|---|---|---|
| `clean` | 75.5% | 73.0% | 2.8% |
| `patch100` | 11.4% | 100.0% | 100.0% |
| `patch50` | 71.8% | 100.0% | 96.5% |

Saliency (absolute input gradient of the predicted logit, 20 example photos): the top 4 rows hold 8% of it for `clean` and 37% for `patch100` on patched photos.

`results/cifar.json` also holds the adversarial attacks of video 20.

```bash
pip install -U "jax[cuda12]"
python lab.py '{"exp": "cifar"}'
```
