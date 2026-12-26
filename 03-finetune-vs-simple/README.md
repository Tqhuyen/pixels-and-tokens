# I fine-tuned an LLM. A tiny model tied it.

Sort bank customer messages into 77 labels with word counts, embeddings, an LLM prompt and a fine-tuned LLM, on the same 3,080 test messages.

## Results

Right answers, in percent:

| Method | 5 per label | 10 per label | 30 per label | All 10,003 |
|---|---|---|---|---|
| Word counts + linear SVM | 61.4 | 72.5 | 85.0 | 91.2 |
| bge-small embeddings + logistic regression | 83.1 | 87.1 | 91.0 | 93.0 |
| Qwen3-0.6B, fine-tuned with LoRA | 71.5 | 81.3 | 89.2 | 93.1 |
| Qwen3-4B, fine-tuned with LoRA | 77.9 | 85.3 | 91.7 | 94.4 |

| Qwen3, no training | 0.6B | 4B |
|---|---|---|
| Label list only | 14.1 | 61.1 |
| Label list and the 20 most similar training messages | 82.8 | 92.9 |

| All the training data | Training | Answering the test |
|---|---|---|
| Word counts | 35 s | 0.3 s |
| Embeddings | 2.4 min | 1.3 s |
| Qwen3-0.6B, fine-tuned (T4) | 29 min | 70 s |
| Qwen3-4B, fine-tuned (L4) | 45 min | 47 s |
| Qwen3-4B, 20 examples in the prompt (T4) | none | 25 min |

Trained results are averages of 3 runs. On all the data, Qwen3-4B has 2 runs, because the Colab session ended before the third, and word counts and embeddings have 1. Prompt results are 1 run.

On all the data, embeddings and the fine-tuned 0.6B model are tied: McNemar p is 0.82, 0.48, 1.00 for the three runs.

In 44 test messages, word counts, embeddings, fine-tuned 0.6B and the 4B prompt with examples all give the same answer and the label says something else. They are listed in [`results.json`](results.json). Some are label errors and some have two fair answers. 9 test messages also appear in the training data.

This is one English dataset. Epochs and learning rate were fixed in advance and not tuned.

## Run it

1. `1_compare.py`: Kaggle script with internet and two T4 GPUs.
2. `2_finetune_4b_colab.ipynb`: Colab with an L4 GPU. It disconnects the GPU when it is done.

The data downloads by itself. Banking77 is by Casanueva et al. 2020, PolyAI, [CC BY 4.0](https://github.com/PolyAI-LDN/task-specific-datasets). Qwen3 is Apache 2.0 and bge-small-en-v1.5 is MIT.
