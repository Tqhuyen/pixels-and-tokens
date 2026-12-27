"""How small can a language model be and still tell a story? GPT-style decoders of six sizes learn TinyStories from scratch, in plain JAX.

`python talk.py '{"name": "p1m", "d": 128, "layers": 4, ...}'` trains one model on the visible device(s). Without arguments it prepares the data once, then starts the runs in PLAN, one lane per GPU.
`python talk.py '{"prep": 1}'` only downloads and tokenizes (cached in CACHE, default /content/cache).
"""
import functools, json, math, multiprocessing, os, pickle, random, re, shutil, subprocess, sys, time, urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("OUT", "/content/out"))
CACHE = Path(os.environ.get("CACHE", "/content/cache"))
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-{}.txt"
CTX, EOT = 256, "<|endoftext|>"  # token id 0 ends a story; every prompt starts with it, so the model knows a story begins
PROMPTS = ["Once upon a time", "Lily wanted to", "The dog was sad because", "One day, Tom found a", "The little girl looked at the sky and"]
SENTENCE = "Once upon a time, there was a little girl named Lily. She loved to play outside with her dog, Max. One day, Max ran away, and Lily was very sad."
MARKS = sorted({0} | {m * 10 ** e for e in range(1, 7) for m in (1, 2, 5)})  # by training step; the end is always a mark too
cfg = dict(name="run", data="tinystories", vocab=2048, d=128, layers=4, heads=4, batch=64, minutes=10, tokens=0, steps=0, lr=2e-3, warmup=300, wd=0.1, clip=1.0,
           seed=0, dtype=None, gen=200, temp=0.8, val=128, snaps=1.5e6, bench=0, prep=0) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")


# ---------- the tokenizer: text <-> numbers ----------
SPLIT = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")


class BPE:
    """Byte-level BPE in pure Python, so it is the same everywhere (the `tokenizers` package dropped training in 1.0). Id 0 ends a story, ids 1-256 are the bytes, then one id per learned merge.
    Text is first cut into words with SPLIT (a word keeps its leading space); merges never cross a word boundary."""

    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: 257 + i for i, m in enumerate(self.merges)}
        self.bytes = [b""] + [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self.bytes.append(self.bytes[a] + self.bytes[b])
        self.cache = {}

    @staticmethod
    def _merge(w, pair, new):
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and (w[i], w[i + 1]) == pair:
                out.append(new)
                i += 2
            else:
                out.append(w[i])
                i += 1
        return tuple(out)

    @classmethod
    def train(cls, texts, vocab):
        """Again and again, the most frequent pair of neighbouring tokens becomes one new token, until there are `vocab` tokens (or no pair occurs twice)."""
        counts = Counter()
        for t in texts:
            counts.update(SPLIT.findall(t))
        words, freq = [tuple(b + 1 for b in w.encode()) for w in counts], list(counts.values())
        pairs, where = Counter(), {}
        for i, w in enumerate(words):
            for p in zip(w, w[1:]):
                pairs[p] += freq[i]
                where.setdefault(p, set()).add(i)
        merges = []
        while 257 + len(merges) < vocab and pairs:
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break
            merges.append(best)
            for i in sorted(where.pop(best)):
                old = list(zip(words[i], words[i][1:]))
                words[i] = cls._merge(words[i], best, 256 + len(merges))
                new = list(zip(words[i], words[i][1:]))
                for p in old:
                    pairs[p] -= freq[i]
                for p in new:
                    pairs[p] += freq[i]
                    where.setdefault(p, set()).add(i)
                for p in set(old) - set(new) - {best}:
                    where[p].discard(i)
            for p in [p for p, c in pairs.items() if c <= 0] if len(merges) % 64 == 0 else [best]:
                del pairs[p]
                where.pop(p, None)
        return cls(merges)

    def word(self, w):
        if w not in self.cache:
            ids = tuple(b + 1 for b in w.encode())
            while len(ids) > 1:
                pair = min(zip(ids, ids[1:]), key=lambda p: self.rank.get(p, 1 << 30))
                if pair not in self.rank:
                    break
                ids = self._merge(ids, pair, self.rank[pair])
            self.cache[w] = ids
        return self.cache[w]

    def encode(self, text):
        return [i for w in SPLIT.findall(text) for i in self.word(w)]

    def stream(self, stories):
        """Token ids of many stories, each followed by id 0, as one uint16 array; and their size in UTF-8 bytes."""
        return np.array([i for s in stories for i in (*self.encode(s), 0)], np.uint16), sum(len(s.encode()) for s in stories)

    def decode(self, ids):
        return b"".join(self.bytes[i] for i in ids if 0 < i < len(self.bytes)).decode("utf-8", "replace")

    def piece(self, i):
        return EOT if i == 0 else self.decode([i])

    def save(self, path):
        Path(path).write_text(json.dumps(dict(type="bpe", eot=0, bytes="id = byte + 1", split=SPLIT.pattern, merges=self.merges)))

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text())["merges"])


TOK = None  # the tokenizer the forked encoding workers inherit


def encode_part(stories):
    return TOK.stream(stories)


# ---------- the data: download once, tokenize once, keep as uint16 files ----------
def stories(path, chunk=1 << 26):
    """Lists of stories, read one block at a time so the 2.2 GB file never sits in memory."""
    rest = ""
    with open(path, encoding="utf-8", errors="replace") as f:
        while True:
            block = f.read(chunk)
            parts = (rest + block).split(EOT)
            rest = parts.pop() if block else ""
            yield [s.strip() for s in parts if s.strip()]
            if not block:
                return


def fetch(split, folder):
    path = folder / f"TinyStoriesV2-GPT4-{split}.txt"
    if not path.exists():
        print("downloading", URL.format(split), flush=True)
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(URL.format(split)) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 24)
        tmp.rename(path)
    return path


def synthetic(folder):
    """A tiny stand-in for TinyStories, for the local smoke test: no download."""
    rng = random.Random(0)
    names, animals, things = ["Lily", "Tom", "Ben", "Mia", "Sam", "Anna"], ["dog", "cat", "bird", "bunny", "frog"], ["ball", "kite", "box", "flower", "toy", "hat"]
    feel, places = ["happy", "sad", "scared", "excited"], ["park", "garden", "forest", "house", "beach"]
    paths = {}
    for split, n in (("train", 1500), ("valid", 100)):
        out = []
        for _ in range(n):
            a, b, t, f, pl = rng.choice(names), rng.choice(animals), rng.choice(things), rng.choice(feel), rng.choice(places)
            out.append(rng.choice([
                f"Once upon a time, there was a little {b} named {a}. {a} loved to play with a {t} in the {pl}. One day, the {t} was lost. {a} was {f}. Then a friend found the {t}, and they played all day.",
                f"{a} wanted to go to the {pl}. The {b} was {f} because it could not find its {t}. {a} helped the {b} look for the {t}. They found it under a tree. The end.",
                f"One day, {a} found a {t} in the {pl}. {a} showed it to the {b}. The {b} was {f}. They shared the {t} and became best friends."]))
        paths[split] = folder / f"synthetic-{split}.txt"
        paths[split].write_text(f"\n{EOT}\n".join(out), encoding="utf-8")
    return paths


def cache_dir():
    return CACHE / f"{cfg['data']}_{cfg['vocab']}"


def build():
    """Download, learn the tokenizer on the first 20 MB of stories, tokenize both splits into uint16 files. Runs in its own process before JAX is imported, so it can fork workers."""
    global TOK
    folder = cache_dir()
    if (folder / "meta.json").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    t = time.time()
    files = synthetic(folder) if cfg["data"] == "synthetic" else {s: fetch(s, CACHE) for s in ("train", "valid")}
    sample = []
    for batch in stories(files["train"], 1 << 22):
        sample += batch
        if sum(map(len, sample)) > 2e7:
            break
    TOK = BPE.train(sample, cfg["vocab"])
    TOK.save(folder / "tokenizer.json")
    print(f"tokenizer: {257 + len(TOK.merges)} tokens learned in {time.time() - t:.0f}s", flush=True)
    meta = dict(vocab=cfg["vocab"], tokens_learned=257 + len(TOK.merges))
    for split, path in files.items():
        parts = ([b[i:i + 1000] for i in range(0, len(b), 1000)] for b in stories(path))
        parts = (p for ps in parts for p in ps)
        big = path.stat().st_size > 1e8 and "fork" in multiprocessing.get_all_start_methods()
        pool = multiprocessing.get_context("fork").Pool(os.cpu_count()) if big else None
        n = nbytes = 0
        with open(folder / f"{split}.part", "wb") as f:
            for arr, b in (pool.imap(encode_part, parts, 4) if pool else map(encode_part, parts)):
                arr.tofile(f)
                n, nbytes = n + arr.size, nbytes + b
        if pool:
            pool.close()
        (folder / f"{split}.part").rename(folder / f"{split}.bin")
        meta[split] = dict(tokens=n, bytes=nbytes)
        print(f"tokenized {split}: {nbytes / 1e6:.0f} MB -> {n / 1e6:.1f}M tokens ({nbytes / n:.2f} bytes/token), {time.time() - t:.0f}s", flush=True)
    (folder / "meta.json").write_text(json.dumps(meta))  # written last: its presence means the cache is complete


def prepare():
    """The tokenizer and the token ids of both splits (numpy uint16), built by a fresh `prep` process on first use."""
    folder = cache_dir()
    if not (folder / "meta.json").exists():
        subprocess.run([sys.executable, __file__, json.dumps(cfg | dict(prep=1))], check=True)
    meta = json.loads((folder / "meta.json").read_text())
    return folder, BPE.load(folder / "tokenizer.json"), np.fromfile(folder / "train.bin", np.uint16), np.fromfile(folder / "valid.bin", np.uint16), meta


# The ladder. Parameters counted with the tied 2048-token embedding; each entry stops at its token budget or its minutes, whichever comes first.
# One A100 runs the single lane in about 2 h 15 min at most (117 training minutes + compile, exams and the one-time data prep).
PLAN = [[
    dict(name="p50k", d=20, layers=2, heads=2, batch=32, lr=3e-3, tokens=3e8, minutes=6),
    dict(name="p200k", d=48, layers=3, heads=3, batch=32, lr=3e-3, tokens=4e8, minutes=8),
    dict(name="p1m", d=128, layers=4, heads=4, batch=64, lr=2e-3, tokens=6e8, minutes=12),
    dict(name="p4m", d=256, layers=4, heads=4, batch=64, lr=1.5e-3, tokens=8e8, minutes=18),
    dict(name="p12m", d=384, layers=6, heads=6, batch=128, lr=1e-3, tokens=1e9, minutes=28),
    dict(name="p30m", d=512, layers=9, heads=8, batch=128, lr=8e-4, tokens=1e9, minutes=45),
]]

if __name__ == "__main__" and (len(sys.argv) == 1 or cfg["prep"]):
    if cfg["prep"]:
        build()
        sys.exit()
    n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()) if shutil.which("nvidia-smi") else 0
    print("GPUs", n, flush=True)
    if n and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    subprocess.run([sys.executable, __file__, json.dumps(dict(prep=1))], check=True)
    lanes = PLAN if n >= 2 else [[c for lane in PLAN for c in lane]]
    procs = [subprocess.Popen(["bash", "-c", " ; ".join(f"python {__file__} '{json.dumps(c)}'" for c in lane)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, lane in enumerate(lanes)]
    codes = [p.wait() for p in procs]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp

ND, V, D, L, H = jax.local_device_count(), cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"]
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers


# ---------- the network: a GPT-style decoder (pre-LayerNorm, learned positions, tied input/output embedding) ----------
def init(key):
    ks = iter(jax.random.split(key, 4 * L + 2))
    s, z, o = 0.5 / math.sqrt(D), lambda n: jnp.zeros(n), lambda n: jnp.ones(n)
    w = lambda shape, std: jax.random.normal(next(ks), shape) * std
    p = {"tok": w((V, D), s), "pos": w((CTX, D), s / 2), "lnf": (o(D), z(D))}
    for i in range(L):
        p[f"b{i}"] = {"ln1": (o(D), z(D)), "qkv": (w((D, 3 * D), s), z(3 * D)), "o": (w((D, D), s / math.sqrt(2 * L)), z(D)),
                      "ln2": (o(D), z(D)), "up": (w((D, 4 * D), s), z(4 * D)), "down": (w((4 * D, D), s / math.sqrt(2 * L)), z(D))}
    return p


def ln(x, gb, dt):
    x = x.astype(jnp.float32)
    m = x.mean(-1, keepdims=True)
    return ((x - m) * jax.lax.rsqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5) * gb[0] + gb[1]).astype(dt)


def dense(x, wb, dt):
    return x.astype(dt) @ wb[0].astype(dt) + wb[1].astype(dt)


def net(p, x, dt=None):
    """x: (B, T) token ids -> logits (B, T, V) in float32. The residual stream stays float32; matrix products run in dt."""
    dt = dt or DTYPE
    B, T = x.shape
    h = p["tok"][x] + p["pos"][:T]
    causal = jnp.tril(jnp.ones((T, T), bool))
    for i in range(L):
        b = p[f"b{i}"]
        q, k, v = jnp.moveaxis(dense(ln(h, b["ln1"], dt), b["qkv"], dt).reshape(B, T, 3, H, D // H), 2, 0)
        a = jnp.einsum("bthd,bshd->bhts", q, k, preferred_element_type=jnp.float32) / math.sqrt(D // H)
        a = jax.nn.softmax(jnp.where(causal, a, -1e9), -1).astype(dt)
        h = h + dense(jnp.einsum("bhts,bshd->bthd", a, v).reshape(B, T, D), b["o"], dt)
        h = h + dense(jax.nn.gelu(dense(ln(h, b["ln2"], dt), b["up"], dt)), b["down"], dt)
    return (ln(h, p["lnf"], dt) @ p["tok"].astype(dt).T).astype(jnp.float32)


def net_np(p, x):
    """The same network in plain numpy float32: the reference a JS port can be checked against."""
    p = jax.tree.map(lambda a: np.asarray(a, np.float32), p)
    B, T = x.shape
    norm = lambda x, gb: (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * gb[0] + gb[1]
    gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
    h = p["tok"][x] + p["pos"][:T]
    for i in range(L):
        b = p[f"b{i}"]
        qkv = (norm(h, b["ln1"]) @ b["qkv"][0] + b["qkv"][1]).reshape(B, T, 3, H, D // H)
        a = np.einsum("bthd,bshd->bhts", qkv[:, :, 0], qkv[:, :, 1]) / np.sqrt(D // H)
        a = np.where(np.tril(np.ones((T, T), bool)), a, -np.inf)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        h = h + np.einsum("bhts,bshd->bthd", a, qkv[:, :, 2]).reshape(B, T, D) @ b["o"][0] + b["o"][1]
        h = h + gelu(norm(h, b["ln2"]) @ b["up"][0] + b["up"][1]) @ b["down"][0] + b["down"][1]
    return norm(h, p["lnf"]) @ p["tok"].T


def xent(logits, y):
    return jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(logits, y[..., None], -1)[..., 0]


# ---------- learning: random 257-token windows of the story stream, next-token cross entropy, AdamW ----------
def chunk(p, opt, key, data, lr, n):
    """n optimizer steps. data: every training token, on this device."""
    B = cfg["batch"]

    def one(c, k):
        p, (m, v, t) = c
        start = jax.random.randint(k, (B,), 0, data.shape[0] - CTX - 1)
        w = jax.vmap(lambda s: jax.lax.dynamic_slice(data, (s,), (CTX + 1,)))(start).astype(jnp.int32)
        l, g = jax.value_and_grad(lambda p: UP * xent(net(p, w[:, :-1]), w[:, 1:]).mean())(p)
        g, l = jax.lax.pmean((jax.tree.map(lambda x: x / UP, g), l / UP), "d")
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        ok = jnp.isfinite(norm)  # a float16 overflow skips the step
        g = jax.tree.map(lambda x: jnp.where(ok, x * jnp.minimum(1.0, cfg["clip"] / (norm + 1e-8)), 0.0), g)
        t = t + ok
        m = jax.tree.map(lambda m, g: jnp.where(ok, 0.9 * m + 0.1 * g, m), m, g)
        v = jax.tree.map(lambda v, g: jnp.where(ok, 0.95 * v + 0.05 * g * g, v), v, g)
        step = lambda p, m, v: p - ok * lr * ((m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.95 ** t)) + 1e-8) + cfg["wd"] * p * (p.ndim > 1))
        return (jax.tree.map(step, p, m, v), (m, v, t)), (l, norm)

    key, k = jax.random.split(key)
    (p, opt), (ls, ns) = jax.lax.scan(one, (p, opt), jax.random.split(jax.random.fold_in(k, jax.lax.axis_index("d")), n))
    return p, opt, key, ls.mean(), ns.mean()


@jax.jit
def val_loss(p, w):
    """Loss at every position of every validation window: (windows, CTX)."""
    return jax.lax.map(lambda x: xent(net(p, x[:, :-1]), x[:, 1:]), w.reshape(-1, 16, CTX + 1)).reshape(-1, CTX)


@functools.partial(jax.jit, static_argnums=(5, 6))
def generate(p, buf, cur, keys, temps, n, dt=None):
    """Writes n tokens into each row of buf (R, CTX) after position cur-1. temps 0 = greedy. Returns buf, tokens (R, n) and their probabilities at temperature 1."""
    R = buf.shape[0]

    def f(c, t):
        buf, cur = c
        logits = net(p, buf, dt)[jnp.arange(R), cur - 1]
        samp = jax.vmap(lambda k, l, tp: jax.random.categorical(jax.random.fold_in(k, t), l / tp))(keys, logits, jnp.where(temps > 0, temps, 1.0))
        tok = jnp.where(temps > 0, samp, logits.argmax(-1))
        return (buf.at[jnp.arange(R), cur].set(tok), cur + 1), (tok, jax.nn.softmax(logits)[jnp.arange(R), tok])

    (buf, _), (toks, probs) = jax.lax.scan(f, (buf, cur), jnp.arange(n))
    return buf, toks.T, probs.T


@jax.jit
def lookahead(p, x):
    """What it thinks comes next at every position of one sentence: top 10 and the entropy."""
    pr = jax.nn.softmax(net(p, x[None])[0])
    top_p, top_i = jax.lax.top_k(pr, 10)
    return top_i, top_p, pr, -(pr * jnp.log(pr + 1e-12)).sum(-1)


def prompt_ids(tok, text):
    return [0] + tok.encode(text)


def stories_at(p, tok):
    """The five prompts, each sampled at temperature cfg['temp'] with a fixed seed and played greedily. Same seeds at every mark."""
    rows = [(t, temp) for t in PROMPTS for temp in (cfg["temp"], 0.0)]
    ids = [prompt_ids(tok, t) for t, _ in rows]
    n = min(cfg["gen"], CTX - max(map(len, ids)))
    buf = np.zeros((len(rows), CTX), np.int32)
    for r, x in enumerate(ids):
        buf[r, :len(x)] = x
    keys = jnp.stack([jax.random.PRNGKey(1000 + PROMPTS.index(t)) for t, _ in rows])
    _, toks, probs = map(np.asarray, generate(p, jnp.asarray(buf), jnp.array([len(x) for x in ids]), keys, jnp.array([tp for _, tp in rows], jnp.float32), n))
    out = []
    for (text, temp), x, tk, pr in zip(rows, ids, toks.tolist(), probs.tolist()):
        end = tk.index(0) if 0 in tk else len(tk)
        out.append(dict(prompt=text, temperature=temp, prompt_ids=x, ids=tk[:end], p=[round(q, 4) for q in pr[:end]], ended=end < len(tk), text=tok.decode(tk[:end])))
    return out


def next_token_view(p, tok):
    x = prompt_ids(tok, SENTENCE)
    ti, tp, pr, ent = (np.asarray(a, np.float64 if a.dtype.kind == "f" else None) for a in lookahead(p, jnp.array(x)))
    return dict(sentence=SENTENCE, ids=x, pieces=[tok.piece(i) for i in x], top_ids=ti.tolist(), top_p=np.round(tp, 4).tolist(),
                p_next=[round(float(pr[i, x[i + 1]]), 4) for i in range(len(x) - 1)], entropy=np.round(ent, 3).tolist())


def selftest(tok, valid):
    """The tokenizer must give back the text it read; the JAX network must match the numpy reference; greedy generation must match the full forward pass."""
    v = valid[:600].tolist()
    story = tok.decode(v[:v.index(0)] if 0 in v else v)
    for s in PROMPTS + [SENTENCE, story]:
        assert tok.decode(tok.encode(s)) == s, s
    p = init(jax.random.PRNGKey(5))
    x = np.asarray(valid[:2 * 40], np.int32).reshape(2, 40)
    f32 = jax.jit(functools.partial(net, dt=jnp.float32))
    a, b = np.asarray(f32(p, x)), net_np(p, x)
    gap = np.abs(a - b).max()
    assert gap < 1e-3 * (1 + np.abs(b).max()), gap
    buf = np.zeros((2, CTX), np.int32)
    buf[:, :5] = x[:, :5]
    full, toks, _ = generate(p, jnp.asarray(buf), jnp.array([5, 5]), jnp.stack([jax.random.PRNGKey(0)] * 2), jnp.zeros(2), 20, jnp.float32)
    again = np.asarray(f32(p, full[:, :25]).argmax(-1))[:, 4:24]
    assert (again == np.asarray(toks)).all(), (again, toks)
    print("self test passed", f"max logit gap {gap:.2e}", flush=True)


def half(p):
    return jax.tree.map(lambda x: np.asarray(x, np.float16), p)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, flush=True)
    folder, tok, train, valid, meta = prepare()
    selftest(tok, valid)
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(folder / "tokenizer.json", out / "tokenizer.json")
    (out / "vocab.json").write_text(json.dumps([tok.piece(i) for i in range(V)]))
    p = init(jax.random.PRNGKey(cfg["seed"]))
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, "of which embedding", V * D + CTX * D, "| train tokens", train.size, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    put = jax.pmap(lambda x: x, axis_name="d")  # lay out once the way the training step returns them, so it compiles only once
    PP, OPT, KEY = put((rep(p), rep((zeros, zeros, jnp.float32(0))), jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)))
    DATA = put(np.broadcast_to(train, (ND,) + train.shape))  # every training token lives on every device, copied once
    starts = np.linspace(0, valid.size - CTX - 2, cfg["val"]).astype(np.int64)
    VAL = jnp.asarray(np.stack([valid[s:s + CTX + 1] for s in starts]).astype(np.int32))
    bpt = meta["valid"]["bytes"] / meta["valid"]["tokens"]  # bytes per token, for bits per byte
    go = jax.pmap(chunk, axis_name="d", static_broadcasted_argnums=(5,))
    per = cfg["batch"] * CTX * ND  # tokens per step
    if cfg["bench"]:
        for i in range(cfg["bench"]):
            t = time.time()
            PP, OPT, KEY, l, _ = go(PP, OPT, KEY, DATA, rep(jnp.float32(1e-4)), 50)
            l.block_until_ready()
            print("bench", cfg["name"], DTYPE.__name__, f"{time.time() - t:.2f}s", f"{50 * per / (time.time() - t) / 1e3:.0f}k tokens/s", flush=True)
        sys.exit()
    for n in (10, 50):  # compile outside the clock; results thrown away
        go(PP, OPT, KEY, DATA, rep(jnp.float32(0)), n)[3].block_until_ready()
    limit_s, limit_t = cfg["minutes"] * 60, cfg["tokens"] or float("inf")
    marks, log, curve, clock, step, last = list(MARKS), [], [], 0.0, 0, None
    while True:
        tokens = step * per
        end = clock >= limit_s or tokens >= limit_t or (cfg["steps"] and step >= cfg["steps"])
        if step == marks[0] or end:
            while marks[0] <= step:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], PP)
            t = time.time()
            vl = np.asarray(val_loss(q, VAL))
            row = dict(step=step, tokens=tokens, seconds=round(clock, 1), val_loss=float(vl.mean()), val_bpb=float(vl.mean() / math.log(2) / bpt), train_loss=last)
            foot = dict(row, samples=stories_at(q, tok), next=next_token_view(q, tok), val_by_pos=np.round(vl.mean(0).astype(np.float64), 4).tolist())
            row["story"] = foot["samples"][1]["text"][:300]  # "Once upon a time", greedy
            (out / f"footage_{step:07d}.json").write_text(json.dumps(foot))
            if size <= cfg["snaps"]:
                pickle.dump(half(q), open(out / f"net_{step:07d}.pkl", "wb"))
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, embedding=V * D + CTX * D, data=meta, log=log, curve=curve)))
            print(cfg["name"], f"step {step:7d} {tokens / 1e6:8.1f}M tokens {clock:6.0f}s | val {row['val_loss']:.3f} ({row['val_bpb']:.3f} bpb) train {last or 0:.3f} |",
                  f"{tokens / max(clock, 1e-9) / 1e3:.0f}k tok/s | exam {time.time() - t:.1f}s |", repr(PROMPTS[0] + row["story"][:70]), flush=True)
            if end:
                pickle.dump(half(q), open(out / "net_final.pkl", "wb"))
                break
        f = max(clock / limit_s, tokens / limit_t, step / cfg["steps"] if cfg["steps"] else 0.0)
        lr = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup"]) * (0.1 + 0.45 * (1 + math.cos(math.pi * min(f, 1.0))))
        n = 50 if step >= 1000 else 10
        t = time.time()
        PP, OPT, KEY, l, gn = go(PP, OPT, KEY, DATA, rep(jnp.float32(lr)), n)
        last = float(l[0])
        clock += time.time() - t
        step += n
        curve.append([round(clock, 2), step, step * per, round(last, 4), float(f"{lr:.3g}"), round(float(gn[0]), 3)])
    print("done", cfg["name"], f"{step * per / clock / 1e3:.0f}k tokens/s", flush=True)
