# 17 · My AI learned five new things and forgot the other five

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

Catastrophic forgetting on Fashion-MNIST with a small CNN (421,642 parameters, plain JAX). Lesson 1: 2,000 steps on classes 0-4 (T-shirt, trouser, pullover, dress, coat). Lesson 2: 1,500 steps on classes 5-9 (sandal, shirt, sneaker, bag, ankle boot), with a memory of M old training pictures mixed into every batch (128 new + 32 from memory). Accuracy is 10-way, on the 5,000 old-class and 5,000 new-class test pictures.

After lesson 1: 92.7% on the old classes. With no memory the old classes drop to 38.0% at step 7, 20.7% at step 10 and 0.0% at step 20; at the end almost every old test picture is called "shirt".

| memory M | old classes at the end | best on the way | new classes at the end |
|---|---|---|---|
| 0 | 0.0% | 92.4% | 97.8% |
| 10 | 3.0% | 92.8% | 97.9% |
| 100 | 38.7% | 92.7% | 97.5% |
| 1000 | 64.4% | 92.6% | 96.7% |

Training on all ten classes at once (3,500 steps): 90.9% old, 91.2% new.

```bash
pip install -U "jax[cuda12]"
python lab.py '{"exp": "forget"}'
```

`lab.py` also holds the experiments of other videos (`exp`: `cifar`, `add`).
