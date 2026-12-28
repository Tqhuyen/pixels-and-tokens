"""Cohere Transcribe 2 (2B), Transcribe 2 Nano (450M), Whisper large-v3 and large-v3-turbo on FLEURS, clean and tortured.

python asr.py '{"n": 300}'   writes OUT/result.json and OUT/clips/*.wav (a few example clips for the video)
Audio: FLEURS test sets (CC BY 4.0), en_us and vi_vn. Conditions are made here: white noise, babble (3 other FLEURS speakers),
reverb (synthetic room, exponential decay), phone (8 kHz band + mu-law), and speech-free clips for the hallucination test.
"""
import io, json, os, sys, tarfile, time, urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

cfg = dict(n=300, n_vi=300, n_empty=40, batch=16, seed=0, models=["cohere-2", "cohere-2-nano", "whisper-large-v3", "whisper-large-v3-turbo"]) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
OUT = Path(os.environ.get("OUT", "/content/out_asr")); (OUT / "clips").mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("DATA", "/content/data")); DATA.mkdir(parents=True, exist_ok=True)
SR, T0 = 16000, time.time()
say = lambda *a: print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)
rng = np.random.default_rng(cfg["seed"])
print(cfg, torch.__version__, torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)


def fetch(url, path):
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def fleurs(lang, n):
    base = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}"
    rows = [l.rstrip("\n").split("\t") for l in fetch(f"{base}/test.tsv", DATA / f"{lang}_test.tsv").read_text(encoding="utf8").splitlines()]
    want = {r[1]: r for r in rows}
    clips = {}
    with tarfile.open(fetch(f"{base}/audio/test.tar.gz", DATA / f"{lang}_test.tar.gz")) as tf:
        for m in tf.getmembers():
            name = m.name.split("/")[-1]
            if name in want:
                a, sr = sf.read(io.BytesIO(tf.extractfile(m).read()), dtype="float32")
                assert sr == SR, sr
                clips[name] = a if a.ndim == 1 else a.mean(1)
    seen, pick = set(), []
    for r in rows:  # one recording per sentence, so every clip is a different sentence
        if r[1] in clips and r[0] not in seen:
            seen.add(r[0]); pick.append(r)
    pick = [pick[i] for i in sorted(rng.choice(len(pick), min(n, len(pick)), replace=False))]
    say(lang, len(rows), "rows,", len(pick), "picked")
    return [dict(id=r[1], raw=r[2], ref=r[3], gender=r[6] if len(r) > 6 else "", audio=clips[r[1]]) for r in pick], clips


# ---------------- tortures ----------------
def rms(a):
    return float(np.sqrt(np.mean(a ** 2)) + 1e-9)


def at_snr(clean, noise, snr):
    noise = np.resize(noise, clean.shape)
    out = clean + noise * (rms(clean) / rms(noise)) / (10 ** (snr / 20))
    return (out / max(1.0, np.abs(out).max())).astype(np.float32)


def babble(pool, n, k=3):
    keys = list(pool)
    mix = np.zeros(n, np.float32)
    for j in rng.choice(len(keys), k, replace=False):
        a = np.resize(pool[keys[j]], n)
        mix += a / rms(a)
    return mix


def reverb(a, rt60):
    t = np.arange(int(SR * rt60 * 1.2)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    ir[0] = 1.0
    wet = np.convolve(a, ir)[: len(a)]
    return (wet * rms(a) / rms(wet)).astype(np.float32)


def phone(a):
    import scipy.signal as ss
    b = ss.resample_poly(a, 1, 2)
    b = ss.sosfilt(ss.butter(6, [300, 3400], btype="band", fs=8000, output="sos"), b)
    mu = 255.0
    q = np.sign(b) * np.log1p(mu * np.abs(np.clip(b / max(1e-6, np.abs(b).max()), -1, 1))) / np.log1p(mu)
    q = np.round(q * 127) / 127
    b = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu * np.abs(b).max()
    return ss.resample_poly(b, 2, 1)[: len(a)].astype(np.float32)


# ---------------- models ----------------
def load(name):
    dt = torch.float16 if torch.cuda.is_available() else torch.float32
    mid = {"cohere-2": "CohereLabs/cohere-transcribe-2.0", "cohere-2-nano": "CohereLabs/cohere-transcribe-2.0-nano",
           "whisper-large-v3": "openai/whisper-large-v3", "whisper-large-v3-turbo": "openai/whisper-large-v3-turbo"}[name]
    proc = AutoProcessor.from_pretrained(mid)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=dt).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    say("loaded", name, sum(p.numel() for p in model.parameters()) / 1e6, "M params", dt)
    return proc, model


def transcribe(name, proc, model, audios, lang):
    out = []
    for i in range(0, len(audios), cfg["batch"]):
        chunk = [a for a in audios[i:i + cfg["batch"]]]
        with torch.inference_mode():
            if name.startswith("cohere"):
                inp = proc.apply_transcription_request(chunk, language=lang).to(model.device, dtype=model.dtype)
                ids = model.generate(**inp)
                out += proc.decode(ids, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])
            else:
                inp = proc(chunk, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
                feats = inp.input_features.to(model.device, dtype=model.dtype)
                ids = model.generate(feats, attention_mask=inp.attention_mask.to(model.device), language=lang, task="transcribe")
                out += proc.batch_decode(ids, skip_special_tokens=True)
    return [o.strip() for o in out]


import jiwer
from transformers import WhisperTokenizer
WT = WhisperTokenizer.from_pretrained("openai/whisper-large-v3")
norm = {"en": WT.normalize, "vi": WT.basic_normalize}


def wer(refs, hyps, lang):
    r = [norm[lang](x) for x in refs]
    h = [norm[lang](x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x.strip()]
    return float(jiwer.wer([r[i] for i in keep], [h[i] if h[i].strip() else "<empty>" for i in keep]))


# ---------------- run ----------------
en, en_pool = fleurs("en_us", cfg["n"])
vi, _ = fleurs("vi_vn", cfg["n_vi"])
clean = [c["audio"] for c in en]
seconds = sum(len(a) for a in clean) / SR
others = {k: v for k, v in en_pool.items() if k not in {c["id"] for c in en}}
conds = {"clean": clean}
for snr in (10, 5, 0, -5):
    conds[f"white{snr}"] = [at_snr(a, rng.standard_normal(len(a)).astype(np.float32), snr) for a in clean]
    conds[f"babble{snr}"] = [at_snr(a, babble(others, len(a)), snr) for a in clean]
for rt in (0.5, 1.0, 2.0):
    conds[f"reverb{rt}"] = [reverb(a, rt) for a in clean]
conds["phone"] = [phone(a) for a in clean]
E = cfg["n_empty"]
empty = {"silence": [(rng.standard_normal(SR * 8) * 1e-4).astype(np.float32) for _ in range(E)],
         "noise": [(rng.standard_normal(SR * 8) * 0.05).astype(np.float32) for _ in range(E)],
         "hum": [(0.05 * np.sin(2 * np.pi * 50 * np.arange(SR * 8) / SR) + rng.standard_normal(SR * 8) * 0.005).astype(np.float32) for _ in range(E)]}
say("conditions ready:", list(conds), f"{seconds / 60:.1f} min of English speech per condition")

ex = list(range(6))  # example clips for the video
for k in ("clean", "white0", "babble0", "reverb2.0", "phone"):
    for j in ex:
        sf.write(OUT / "clips" / f"{k}_{j}.wav", conds[k][j], SR)

res = dict(cfg=cfg, seconds=seconds, en=[dict(id=c["id"], raw=c["raw"], ref=c["ref"]) for c in en[:20]], vi=[dict(id=c["id"], raw=c["raw"], ref=c["ref"]) for c in vi[:20]], models={})
for name in cfg["models"]:
    proc, model = load(name)
    R = res["models"][name] = dict(params=sum(p.numel() for p in model.parameters()), cond={}, empty={}, ex={})
    for k, audios in conds.items():
        torch.cuda.synchronize(); t = time.time()
        hyp = transcribe(name, proc, model, audios, "en")
        torch.cuda.synchronize(); dt = time.time() - t
        R["cond"][k] = dict(wer=wer([c["ref"] for c in en], hyp, "en"), rtfx=seconds / dt, sec=dt)
        R["ex"][k] = hyp[:20]
        say(name, k, f"WER {R['cond'][k]['wer'] * 100:.2f}%  RTFx {seconds / dt:.0f}")
        if k == "clean" and R["cond"][k]["wer"] > 0.5:
            say("WARNING: clean WER above 50%, check dtype or decoding", hyp[:3])
    hyp = transcribe(name, proc, model, [c["audio"] for c in vi], "vi")
    R["cond"]["vi"] = dict(wer=wer([c["ref"] for c in vi], hyp, "vi"))
    R["ex"]["vi"] = hyp[:20]
    say(name, "vi", f"WER {R['cond']['vi']['wer'] * 100:.2f}%")
    for k, audios in empty.items():
        hyp = transcribe(name, proc, model, audios, "en")
        words = [len(norm["en"](h).split()) for h in hyp]
        R["empty"][k] = dict(words=words, any=float(np.mean([w > 0 for w in words])), texts=sorted({h for h in hyp if h})[:20])
        say(name, k, "clips with words:", R["empty"][k]["any"], R["empty"][k]["texts"][:3])
    if name.startswith("cohere"):
        try:
            inp = proc.apply_transcription_request([clean[j] for j in ex], language="en").to(model.device, dtype=model.dtype)
            o = model.generate(**inp, return_alignment_logits=True)
            tr = proc.decode(o.sequences, skip_special_tokens=True)
            ts = proc.align_word_timestamps(tr, o.alignment_logits, inp["attention_mask"], language="en", audio_chunk_index=inp["audio_chunk_index"])
            R["timestamps"] = [[(w["text"], float(w["timestamp"][0]), float(w["timestamp"][1])) for w in x["chunks"]] for x in ts]
        except Exception as e:  # timestamps are a bonus for the video
            say("timestamps failed", repr(e)[:300])
    (OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False))
    del model; torch.cuda.empty_cache()
say("done")
