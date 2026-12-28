# 20 · Same photo, different answer: adversarial attacks on CIFAR-10

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

The `clean` network of [video 19](../19-shortcut-square) (CIFAR-10, 75.5% on the test set) under attack. PGD: 10 steps of size limit/4 from a random start inside the limit; FGSM: one step. The limit is in shades of 256 per pixel and colour. Numbers are on the first 2,000 test photos; the frog rate leaves out photos that are already frogs.

| limit (shades) | 0.5 | 1 | 2 | 4 | 8 |
|---|---|---|---|---|---|
| FGSM, right answers | 62.2% | 49.1% | 32.9% | 20.2% | 7.4% |
| PGD, right answers | 61.45% | 46.60% | 22.00% | 4.00% | 0.25% |
| PGD toward frog: photos that become frogs | 5.3% | 12.2% | 29.8% | 64.6% | 95.2% |
| robust network, PGD right answers | 64.2% | 61.0% | 53.6% | 41.0% | 19.2% |
| robust network, frog rate | 4.8% | 5.8% | 7.8% | 13.3% | 30.7% |

The robust network practiced 4,000 steps on photos attacked with PGD-5 at 4 shades (the clean one: 8,000 steps on normal photos). On normal photos: 67.3% (clean network on the same 2,000 photos: 75.1%).

Code and full results: [`19-shortcut-square/lab.py`](../19-shortcut-square/lab.py), [`19-shortcut-square/results/cifar.json`](../19-shortcut-square/results/cifar.json).
