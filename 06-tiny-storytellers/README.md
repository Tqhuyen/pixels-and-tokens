# 06 · How small can an AI be and still tell a story?

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

Six GPT-style language models, from 56 thousand to 30 million parameters, trained from random numbers on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (Eldan and Li, 2023) with a byte-level BPE of 2,048 pieces and a context of 256. Plain JAX, one L4 GPU.

| model | parameters | layers × width | pieces read | training time | validation loss |
|---|---|---|---|---|---|
| p50k | 56,240 | 2 × 20 | 300 M | 1.6 min | 3.17 |
| p200k | 195,504 | 3 × 48 | 400 M | 3.3 min | 2.30 |
| p1m | 1,088,256 | 4 × 128 | 600 M | 13 min | 1.63 |
| p4m | 3,749,376 | 4 × 256 | 800 M | 30 min | 1.37 |
| p12m | 11,532,288 | 6 × 384 | 688 M | 70 min | 1.22 |
| p30m | 29,552,128 | 9 × 512 | 519 M | 110 min | 1.14 |

The test sentence: *Once upon a time, there was a little girl named Lily. She loved to play outside with her dog, Max. One day, Max ran away, and …* Probability of the right next word:

| next word | p50k | p200k | p1m | p4m | p12m | p30m |
|---|---|---|---|---|---|---|
| "her" (… play outside with *her*) | 51% | 98% | 99% | 99% | 100% | 100% |
| "Lily" (… ran away, and *Lily*) | 0% | 2% | 67% | 63% | 90% | 95% |
| "sad" (… Lily was very *sad*) | 6% | 44% | 65% | 67% | 89% | 90% |

## Files

| file | what it is |
|---|---|
| `talk.py` | tokenizer, model, training, the footage (samples and next-piece guesses at every checkpoint) |
| `tokenizer.json`, `vocab.json` | the 2,048 pieces |
| `models/*.pkl` | final weights of the four smallest models (float16 numpy arrays); the two biggest are release assets |
| `logs/*.json` | validation loss and a sample story at every checkpoint |
| `stories_and_tests.json` | every final story, the next-piece guesses for the test sentence, and how the 1M model's writing changed step by step |

```bash
pip install -U "jax[cuda12]"
python talk.py '{"prep": 1}'                      # download and tokenize TinyStories
python talk.py '{"name": "p1m", "d": 128, "layers": 4, "heads": 4, "batch": 64, "lr": 0.002, "tokens": 6e8, "minutes": 20}'
```
