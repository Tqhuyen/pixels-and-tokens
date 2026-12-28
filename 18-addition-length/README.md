# 18 · My AI adds 5-digit numbers perfectly. 6 digits: zero.

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A tiny decoder-only transformer (800,512 parameters: 4 layers, width 128, 4 heads, learned absolute position embeddings for 64 positions) learns addition in plain JAX. Practice: 1,000,000 sums with numbers of 1-5 digits, 40,000 steps of 512 sums, loss only on the answer. Test: 300 new sums per length (both numbers n digits), greedy decoding, exact match.

- `plain`: `12345+678=13023` (answer zero-padded to one digit more than the longer number).
- `rev`: every number written smallest digit first.
- `randpos` (`fmt: rev_randpos`): reversed, and each sum gets random sorted positions out of 0-63 instead of 0, 1, 2, ... (randomized positional encodings, Ruoss et al. 2023), in practice and in the test.

| format | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 digits |
|---|---|---|---|---|---|---|---|---|---|---|
| `plain` | 100% | 100% | 100% | 100% | 100% | 0% | 0% | 0% | 0% | 0% |
| `rev` | 100% | 100% | 100% | 100% | 100% | 0% | 0% | 0% | 0% | 0% |
| `randpos` | 100% | 100% | 100% | 100% | 100% | 91% | 12% | 0% | 0% | 0% |

Five-digit sums first reach 99% at step 7,998 for `plain` and 3,999 for `rev` (tested every 1,333 steps).

```bash
pip install -U "jax[cuda12]"
python lab.py '{"exp": "add", "name": "add_rev", "fmt": "rev", "steps": 40000}'
```
