# 10 · It memorized the answers, then it understood (grokking)

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

A one-layer transformer (222,592 parameters, width 128, 4 heads) learns `a + b mod 97` from 30% of the 9,409 questions, with AdamW (lr 1e-3, weight decay 1.0), full batch, plain JAX.

| run | practice share | weight decay | practice questions all right | unseen questions ≥ 99% | unseen at the end |
|---|---|---|---|---|---|
| `main` | 30% | 1.0 | step 200 | step 6,300 | 100% |
| `main_s1` (other seed) | 30% | 1.0 | step 200 | step 9,500 | 99.9% |
| `deep` (2 layers) | 30% | 1.0 | step 100 | step 4,500 | 99.9% |
| `more` | 50% | 1.0 | step 200 | step 600 | 100% |
| `less` | 20% | 1.0 | step 200 | never (100k steps) | 2% |
| `nowd` | 30% | 0 | step 200 | never (40k steps) | 12% |

After grokking, the number embeddings of `main` are dominated by a few Fourier frequencies (28, 6 and 30): the top five hold 95% of the power, against 12% at initialization, and projected on frequency 28 the 97 numbers lie on a circle. Nanda et al. (2023), *Progress measures for grokking via mechanistic interpretability*, describe how such networks add with these circles.

| file | what it is |
|---|---|
| `grok.py` | data, model, training, and the footage saved at log-spaced steps |
| `logs/*.json` | accuracy, loss, weight norm and Fourier concentration every 100 steps |
| `nets/*.pkl` | final weights of every run |
| `film_data.json` | what the film draws: answer tables, circles and frequency spectra |

```bash
pip install -U "jax[cuda12]"
python grok.py '{"name": "main"}'
```
