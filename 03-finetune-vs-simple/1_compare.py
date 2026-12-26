"""Is fine-tuning a small LLM worth it? Banking77 (CC BY 4.0): 77 intents, 3,080 test messages.

Compares, on the same test set:
  svm     TF-IDF + linear SVM (CPU)
  embed   bge-small embeddings + logistic regression
  prompt  Qwen3 0.6B / 4B, no training, with the label list, with and without 20 similar labelled examples
  lora    Qwen3-0.6B fine-tuned with LoRA
Trained methods run on 5, 10, 30 and all examples per class, with 3 seeds each.
The LLM may only answer with one of the 77 labels, so no method loses points for formatting.
"""
import os, subprocess, sys
os.environ["TOKENIZERS_PARALLELISM"] = "false"
if len(sys.argv) == 1:  # one part per GPU
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "peft", "sentence-transformers"], check=True)
    jobs = [subprocess.Popen([sys.executable, __file__, part], env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}) for part, gpu in (("train", "0"), ("prompt", "1"))]
    codes = [j.wait() for j in jobs]
    sys.exit(1 if any(codes) else 0)
PART = sys.argv[1]

import gc, json, math, random, re, time
import numpy as np, pandas as pd, torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline, make_union
from sklearn.svm import LinearSVC

OUT = "/kaggle/working"
BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
SMALL, BIG = "Qwen/Qwen3-0.6B", "Qwen/Qwen3-4B"
SIZES, SEEDS = [5, 10, 30, None], [0, 1, 2]
EPOCHS = {5: 12, 10: 10, 30: 5, None: 3}  # fixed in advance, not tuned on the test set

train, test = pd.read_csv(BASE + "train.csv"), pd.read_csv(BASE + "test.csv")
cats = sorted(train.category.unique())
assert len(cats) == 77 and set(test.category) == set(cats)
names = [c.replace("_", " ").rstrip("?").lower() for c in cats]
assert len(set(names)) == 77
ytr, yte = train.category.map(cats.index).to_numpy(), test.category.map(cats.index).to_numpy()
xtr, xte = train.text.str.strip().tolist(), test.text.str.strip().tolist()

results = {"gpu": torch.cuda.get_device_name(0), "n_train": len(xtr), "n_test": len(xte), "runs": []}
preds = {}


def record(method, size, seed, pred, fit_s, infer_s):
    key = f"{method}|{size or 'all'}|{seed}"
    acc = float((pred == yte).mean())
    preds[key] = pred.astype(np.int16)
    results["runs"].append(dict(method=method, per_class=size or "all", seed=seed, acc=acc, fit_s=round(fit_s, 2), infer_s=round(infer_s, 2)))
    print(f"{key:28s} acc {acc:.4f}  fit {fit_s:.1f}s  infer {infer_s:.1f}s", flush=True)
    json.dump(results, open(f"{OUT}/results_{PART}.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/preds_{PART}.npz", y=yte, **preds)


def subset(size, seed):
    if size is None:
        return np.arange(len(xtr))
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(ytr == c), size, replace=False) for c in range(77)])


# ---------------------------------------------------------------- overlap between train and test
norm = lambda t: re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()
seen = {}
for t, y in zip(xtr, ytr):
    seen.setdefault(norm(t), set()).add(int(y))
dup = [i for i, t in enumerate(xte) if norm(t) in seen]
results["test_exact_in_train"] = len(dup)
results["test_exact_in_train_other_label"] = sum(int(yte[i]) not in seen[norm(xte[i])] for i in dup)
print("test messages also in train:", len(dup), "with another label:", results["test_exact_in_train_other_label"], flush=True)

# ---------------------------------------------------------------- classic baselines
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cuda")
t0 = time.time(); etr = enc.encode(xtr, batch_size=256, normalize_embeddings=True); enc_tr = time.time() - t0
t0 = time.time(); ete = enc.encode(xte, batch_size=256, normalize_embeddings=True); enc_te = time.time() - t0
near = (ete @ etr.T).max(1)
results["test_nearest_train_cosine"] = {str(q): float(np.quantile(near, q)) for q in (0.1, 0.5, 0.9)}
del enc; gc.collect(); torch.cuda.empty_cache()

for size in SIZES if PART == "train" else []:
    for seed in SEEDS if size else [0]:  # deterministic on the full set
        idx = subset(size, seed); xs = [xtr[i] for i in idx]
        t0 = time.time()
        feats = make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True))
        svm = GridSearchCV(make_pipeline(feats, LinearSVC()), {"linearsvc__C": [0.1, 1, 10]}, cv=3).fit(xs, ytr[idx])
        t1 = time.time(); p = svm.predict(xte)
        record("svm", size, seed, p, t1 - t0, time.time() - t1)
        t0 = time.time()
        lr = GridSearchCV(LogisticRegression(max_iter=2000), {"C": [1, 10, 100]}, cv=3).fit(etr[idx], ytr[idx])
        t1 = time.time(); p = lr.predict(ete)
        record("embed", size, seed, p, t1 - t0 + enc_tr * len(idx) / len(xtr), time.time() - t1 + enc_te)

# ---------------------------------------------------------------- LLM helpers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(SMALL)
tok.padding_side = "left"
END, PAD = tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id
label_ids = [tok(n, add_special_tokens=False).input_ids + [END] for n in names]
trie, leaf = {}, {}
for c, ids in enumerate(label_ids):
    leaf[tuple(ids[:-1])] = c
    for k in range(len(ids)):
        trie.setdefault(tuple(ids[:k]), set()).add(ids[k])
trie = {k: sorted(v) for k, v in trie.items()}
MAXNEW = max(map(len, label_ids))


def chat(user):
    return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=False)


def short_prompt(t):
    return chat(f"Give the intent of this bank customer message.\n\nMessage: {t}")


LIST = "\n".join(names)


def list_prompt(t, shots=()):
    ex = "".join(f"Message: {xtr[i]}\nIntent: {names[ytr[i]]}\n\n" for i in shots)
    ex = f"Here are labelled examples:\n\n{ex}" if ex else ""
    return chat(f"Classify the bank customer message into exactly one of these intents:\n{LIST}\n\n{ex}Reply with only the intent.\n\nMessage: {t}")


@torch.inference_mode()
def classify(model, prompts, bs):
    """Greedy decoding restricted to the 77 labels."""
    model.eval()
    order = np.argsort([len(p) for p in prompts])[::-1]
    pred = np.empty(len(prompts), int)
    for s in range(0, len(order), bs):
        ids = order[s:s + bs]
        enc = tok([prompts[i] for i in ids], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        L = enc.input_ids.shape[1]
        allowed = lambda _, seq: trie.get(tuple(seq[L:].tolist()), [PAD])
        gen = model.generate(**enc, max_new_tokens=MAXNEW, do_sample=False, temperature=None, top_p=None, top_k=None,
                             prefix_allowed_tokens_fn=allowed, eos_token_id=END, pad_token_id=PAD)
        for i, g in zip(ids, gen[:, L:].tolist()):
            pred[i] = leaf[tuple(g[:g.index(END)])]
    return pred


def finetune(idx, epochs, seed, bs=16, micro=8, lr=2e-4):
    # Full float32: with float16 one of the full-data runs overflowed to NaN.
    random.seed(seed); torch.manual_seed(seed)
    model = AutoModelForCausalLM.from_pretrained(SMALL, torch_dtype=torch.float32).to("cuda")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    params = [p for p in model.parameters() if p.requires_grad]
    results["lora_trainable"] = sum(p.numel() for p in params)
    results["base_params"] = sum(p.numel() for p in model.parameters()) - results["lora_trainable"]
    rows = [(tok(short_prompt(xtr[i]), add_special_tokens=False).input_ids, label_ids[ytr[i]]) for i in idx]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(rows) / bs); warm = max(1, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, s / total)))))
    model.train(); model.config.use_cache = False
    for ep in range(epochs):
        random.shuffle(rows); tot = 0.0; n = 0
        for s in range(0, len(rows), bs):
            batch = rows[s:s + bs]; n_lab = sum(len(a) for _, a in batch)
            for k in range(0, len(batch), micro):  # smaller pieces for big models, same gradient
                b = batch[k:k + micro]; L = max(len(p) + len(a) for p, a in b)
                ids = torch.tensor([[PAD] * (L - len(p) - len(a)) + p + a for p, a in b], device="cuda")
                att = torch.tensor([[0] * (L - len(p) - len(a)) + [1] * (len(p) + len(a)) for p, a in b], device="cuda")
                lab = torch.tensor([[-100] * (L - len(a)) + a for p, a in b], device="cuda")
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss * (sum(len(a) for _, a in b) / n_lab)
                loss.backward(); tot += loss.item()
            assert math.isfinite(tot), "loss is not finite"
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()
            n += 1
        print(f"  epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    model.config.use_cache = True
    return model.merge_and_unload()


# ---------------------------------------------------------------- fine-tuning, smallest runs first
for size in SIZES if PART == "train" else []:
    for seed in SEEDS:
        t0 = time.time(); m = finetune(subset(size, seed), EPOCHS[size], seed)
        t1 = time.time(); p = classify(m, [short_prompt(t) for t in xte], 64)
        record("lora-0.6b", size, seed, p, t1 - t0, time.time() - t1)
        del m; gc.collect(); torch.cuda.empty_cache()

# ---------------------------------------------------------------- prompting without training
shots = np.argsort(-(ete @ etr.T), axis=1)[:, :20][:, ::-1]  # most similar example last
for name, repo, bs in (("0.6b", SMALL, 16), ("4b", BIG, 4)) if PART == "prompt" else []:
    m = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.float16).to("cuda")
    for kind, prompts in (("zeroshot", [list_prompt(t) for t in xte]), ("examples", [list_prompt(t, s) for t, s in zip(xte, shots)])):
        t0 = time.time(); p = classify(m, prompts, bs)
        record(f"{kind}-{name}", None, 0, p, 0, time.time() - t0)
    del m; gc.collect(); torch.cuda.empty_cache()
print("done", flush=True)
