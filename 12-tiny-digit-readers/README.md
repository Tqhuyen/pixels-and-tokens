# 12 · How small can an AI be and still read handwriting?

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

Sixteen networks, from 20 to 105,866 numbers, trained on MNIST (60,000 training digits, 10,000 test digits) in plain JAX on one L4 GPU. The layers of every network are in `ARCHS` in `digits.py`.

| network | numbers inside | right on the 10,000 test digits | wrong |
|---|---|---|---|
| `ink` | 20 | 21.57% | 7,843 |
| `thumb2` | 50 | 45.69% | 5,431 |
| `thumb4` | 170 | 75.07% | 2,493 |
| `thumb7` | 500 | 89.59% | 1,041 |
| `cnn_gap` | 1,674 | 95.43% | 457 |
| `thumb14` | 1,970 | 92.41% | 759 |
| `squeeze2` | 1,996 | 71.28% | 2,872 |
| `mlp4` | 3,190 | 77.88% | 2,212 |
| `cnn_4k` | 4,266 | 98.43% | 157 |
| `mlp8` | 6,370 | 92.49% | 751 |
| `linear` | 7,850 | 92.70% | 730 |
| `cnn_9k` | 9,098 | 98.78% | 122 |
| `mlp16` | 12,730 | 95.47% | 453 |
| `mlp32` | 25,450 | 96.78% | 322 |
| `mlp128` | 101,770 | 98.06% | 194 |
| `cnn_100k` | 105,866 | 99.31% | 69 |

- `ink` and `thumbN` shrink the picture to N×N averages first (`ink` = 1×1, the amount of ink) and then use one dense layer.
- `mlpN` has one hidden layer of N, `squeeze2` squeezes the picture through 2 numbers first.
- `cnn_*` use 3×3 convolutions and 2×2 max pooling.

| file | what it is |
|---|---|
| `digits.py` | data, networks, training, self test, export |
| `logs/*.json` | test accuracy over training, confusion matrix, the 20 hardest test digits |
| `models/*.json` | final weights as plain JSON; `forward_np` in `digits.py` runs them |

```bash
pip install -U "jax[cuda12]"
python digits.py '{"name": "cnn_4k", "arch": "cnn_4k", "epochs": 30}'
```
