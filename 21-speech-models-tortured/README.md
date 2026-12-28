# 21 · Cohere Transcribe 2 vs Whisper, tortured

Video on [Pixels and Tokens](https://www.youtube.com/@PixelsAndTokens).

`asr.py` runs four speech recognition models through Hugging Face Transformers (5.27+) on one Nvidia T4 (Colab), fp16, batches of 16, greedy decoding:
[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B), [Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (0.46B), [Whisper large-v3](https://huggingface.co/openai/whisper-large-v3) (1.54B) and [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (0.81B).

Audio: 300 clips (one per sentence, 49.7 minutes) from the [FLEURS](https://huggingface.co/datasets/google/fleurs) en_us test set and 300 from vi_vn (CC BY 4.0). Conditions are made in the script: white noise and babble (3 other FLEURS speakers) at a speech-to-noise ratio of 10, 5, 0 and -5 dB, synthetic reverb with RT60 0.5, 1 and 2 s, and a phone line (8 kHz, 300-3400 Hz, mu-law). Word error rate after Whisper's English normalizer (basic normalizer for Vietnamese), with `jiwer`.

| condition | Transcribe 2 | Transcribe 2 Nano | Whisper large-v3 | Whisper turbo |
|---|---|---|---|---|
| `clean` | 3.32% | 4.02% | 3.98% | 4.51% |
| `white10` | 3.72% | 5.58% | 6.49% | 7.55% |
| `babble10` | 3.68% | 5.54% | 5.24% | 6.58% |
| `white5` | 4.60% | 8.03% | 11.39% | 12.30% |
| `babble5` | 8.50% | 14.04% | 15.86% | 29.78% |
| `white0` | 9.58% | 23.86% | 23.80% | 25.41% |
| `babble0` | 44.90% | 60.63% | 77.20% | 131.06% |
| `white-5` | 28.65% | 40.70% | 56.52% | 74.39% |
| `babble-5` | 106.05% | 112.29% | 120.94% | 196.05% |
| `reverb0.5` | 3.57% | 4.51% | 5.20% | 6.17% |
| `reverb1.0` | 3.86% | 5.38% | 10.48% | 11.12% |
| `reverb2.0` | 5.81% | 12.49% | 35.82% | 35.61% |
| `phone` | 3.44% | 4.68% | 4.53% | 5.44% |
| `vi` | 4.36% | 6.07% | 8.81% | 9.17% |

Speech-free clips (8 s each), clips where the model wrote at least one word:

| clip | Transcribe 2 | Transcribe 2 Nano | Whisper large-v3 | Whisper turbo |
|---|---|---|---|---|
| silence | 0 of 40 | 0 of 40 | 40 of 40 | 4 of 40 |
| noise | 0 of 40 | 0 of 40 | 40 of 40 | 40 of 40 |
| hum | 0 of 40 | 0 of 40 | 39 of 40 | 40 of 40 |

Whisper large-v3 wrote "you" on the silent clips and "so" on the hiss. Speed on clean English (seconds of audio per second, T4, Transformers, not vLLM): 50× | 102× | 28× | 44×.

```bash
pip install -U "transformers>=5.27" jiwer
python asr.py '{"n": 300}'
```
