"""Grokking: a one-layer transformer learns a + b mod 97 from 30% of all pairs. It memorizes fast, then (with weight decay) suddenly understands, long after. Plain JAX.

`python grok.py '{"name": "main", "frac": 0.3, "wd": 1.0}'` trains one run on the visible device(s). Without arguments it starts the runs in PLAN, one lane per GPU.
"""
import functools, json, math, os, pickle, random, subprocess, sys, time
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("OUT", "/content/out"))
cfg = dict(name="run", p=97, frac=0.3, split=0, wd=1.0, lr=1e-3, betas=(0.9, 0.98), warmup=10, steps=40000, minutes=5, every=100,
           d=128, heads=4, mlp=512, layers=1, seed=0, dtype="float32") | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
P = cfg["p"]


class Task:
    """The reference problem, also used for the language models: what is a + b mod p? Every ordered pair (a, b) is one question.
    A seeded shuffle of all p*p pairs decides which ones the network may study: the first `frac` of them. The rest are the exam it never sees."""

    def __init__(self, split=0, frac=0.3, p=P):
        pairs = [(a, b) for a in range(p) for b in range(p)]
        random.Random(f"grok/{split}").shuffle(pairs)
        n = round(frac * len(pairs))
        self.p, self.train, self.test = p, pairs[:n], pairs[n:]

    def answer(self, a, b):
        return (a + b) % self.p

    def question(self, a, b):
        return f"{a} + {b} mod {self.p} ="


# Each list runs one entry after the other on the same GPU. All runs share the same split (split=0): `less` studies a subset of what `main` studies.
PLAN = [[
    dict(name="main", frac=0.3, wd=1.0, steps=40000, minutes=5),
    dict(name="nowd", frac=0.3, wd=0.0, steps=40000, minutes=5),
    dict(name="less", frac=0.2, wd=1.0, steps=100000, minutes=8),
    dict(name="more", frac=0.5, wd=1.0, steps=20000, minutes=3),
    dict(name="deep", frac=0.3, wd=1.0, layers=2, steps=40000, minutes=6),
    dict(name="main_s1", frac=0.3, wd=1.0, seed=1, steps=40000, minutes=5),
]]

if __name__ == "__main__" and len(sys.argv) == 1:
    import shutil
    n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()) if shutil.which("nvidia-smi") else 0
    print("GPUs", n, flush=True)
    if n and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    lanes = PLAN if n >= 2 else [[c for lane in PLAN for c in lane]]
    procs = [subprocess.Popen(["bash", "-c", " ; ".join(f"python {__file__} '{json.dumps(c)}'" for c in lane)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, lane in enumerate(lanes)]
    codes = [p.wait() for p in procs]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp

ND, Dm, H, L = jax.local_device_count(), cfg["d"], cfg["heads"], cfg["layers"]
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
if DTYPE == jnp.float32:
    jax.config.update("jax_default_matmul_precision", "highest")  # true float32 (no TF32): grokking runs on losses near 1e-7
TASK = Task(cfg["split"], cfg["frac"])
XALL = np.array([[a, b, P] for a in range(P) for b in range(P)], np.int32)  # token P is '='; row a * P + b asks a + b
YALL = XALL[:, :2].sum(1) % P
TRAIN = np.zeros(P * P, bool)
TRAIN[[a * P + b for a, b in TASK.train]] = True
OFFICIAL = TASK.test[:20]  # the seeded exam questions everyone gets, at every mark
EXAMPLES = np.array([(3, 5), (10, 90), (50, 50), (96, 1), (0, 0), (42, 17), (70, 80), (13, 13)], np.int32)


# ---------- the network: embeddings, attention, a ReLU MLP, no LayerNorm; the answer is read at the '=' token ----------
def init(key):
    ks = iter(jax.random.split(key, 3 + 6 * L))
    w = lambda shape, fan: jax.random.normal(next(ks), shape) / math.sqrt(fan)
    p = {"embed": w((P + 1, Dm), Dm), "pos": w((3, Dm), Dm), "unembed": w((Dm, P), Dm)}
    for i in range(L):
        p[f"l{i}"] = {"q": w((Dm, Dm), Dm), "k": w((Dm, Dm), Dm), "v": w((Dm, Dm), Dm), "o": w((Dm, Dm), Dm),
                      "in": (w((Dm, cfg["mlp"]), Dm), jnp.zeros(cfg["mlp"])), "out": (w((cfg["mlp"], Dm), cfg["mlp"]), jnp.zeros(Dm))}
    return p


def net(p, x, dt=None):
    """x: (N, 3) tokens a, b, '=' -> logits (N, P) float32 at '=', attention (N, L, H, 3, 3)."""
    dt = dt or DTYPE
    N, c = x.shape[0], lambda a: a.astype(dt)
    h = c(p["embed"][x] + p["pos"])
    causal, atts = jnp.tril(jnp.ones((3, 3), bool)), []
    for i in range(L):
        b = p[f"l{i}"]
        q, k, v = ((h @ c(b[n])).reshape(N, 3, H, Dm // H) for n in "qkv")
        a = jax.nn.softmax(jnp.where(causal, jnp.einsum("nthd,nshd->nhts", q, k, preferred_element_type=jnp.float32) / math.sqrt(Dm // H), -1e9), -1)
        atts.append(a)
        h = h + jnp.einsum("nhts,nshd->nthd", c(a), v).reshape(N, 3, Dm) @ c(b["o"])
        h = h + jax.nn.relu(h @ c(b["in"][0]) + c(b["in"][1])) @ c(b["out"][0]) + c(b["out"][1])
    return (h[:, -1] @ c(p["unembed"])).astype(jnp.float32), jnp.stack(atts, 1)


def net_np(p, x):
    """The same network in plain numpy float32, the reference for checking (and for a JS port)."""
    p = jax.tree.map(lambda a: np.asarray(a, np.float32), p)
    N = x.shape[0]
    h = p["embed"][x] + p["pos"]
    for i in range(L):
        b = p[f"l{i}"]
        q, k, v = ((h @ b[n]).reshape(N, 3, H, Dm // H) for n in "qkv")
        a = np.einsum("nthd,nshd->nhts", q, k) / np.sqrt(Dm // H)
        a = np.where(np.tril(np.ones((3, 3), bool)), a, -np.inf)
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        h = h + np.einsum("nhts,nshd->nthd", a, v).reshape(N, 3, Dm) @ b["o"]
        h = h + np.maximum(h @ b["in"][0] + b["in"][1], 0) @ b["out"][0] + b["out"][1]
    return h[:, -1] @ p["unembed"]


def xent(logits, y):
    return jax.nn.logsumexp(logits, -1) - jnp.take_along_axis(logits, y[:, None], 1)[:, 0]


# ---------- learning: the whole training set every step, AdamW ----------
def chunk(p, opt, x, y, w, n):
    """n full-batch steps. x, y, w: this device's share of the training pairs (w = 0 marks padding)."""
    b1, b2 = cfg["betas"]

    def one(c, _):
        p, (m, v, t) = c
        g = jax.grad(lambda p: UP * (xent(net(p, x)[0], y) * w).sum() / TRAIN.sum())(p)
        g = jax.tree.map(lambda g: g / UP, jax.lax.psum(g, "d"))
        t = t + 1
        lr = cfg["lr"] * jnp.minimum(1.0, t / cfg["warmup"])
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, m, g)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g * g, v, g)
        p = jax.tree.map(lambda p, m, v: p - lr * ((m / (1 - b1 ** t)) / (jnp.sqrt(v / (1 - b2 ** t)) + 1e-8) + cfg["wd"] * p), p, m, v)
        return (p, (m, v, t)), None

    return jax.lax.scan(one, (p, opt), None, n)[0]


def spectrum(E):
    """Share of the number embeddings' energy at each frequency k = 0..P//2 (k and P-k counted together)."""
    pw = (jnp.abs(jnp.fft.rfft(E, axis=0)) ** 2).sum(-1)
    pw = pw.at[1:].multiply(2.0)
    return pw / pw.sum()


@jax.jit
def measure(p):
    """Every 100 steps: train / test loss and accuracy over all p*p questions, the size of the weights, and how much of the embedding lives in its 5 strongest frequencies."""
    logits, _ = net(p, XALL)
    l, right = xent(logits, YALL), logits.argmax(-1) == YALL
    mean = lambda a, m: (a * m).sum() / m.sum()
    pw = spectrum(p["embed"][:P])[1:]
    top5 = jax.lax.top_k(pw, 5)[0].sum() / pw.sum()
    norm = jnp.sqrt(sum((a.astype(jnp.float32) ** 2).sum() for a in jax.tree.leaves(p)))
    return jnp.stack([mean(l, TRAIN), mean(right, TRAIN), mean(l, ~TRAIN), mean(right, ~TRAIN), norm, top5])


@jax.jit
def examine(p):
    logits, att = net(p, XALL)
    pr = jax.nn.softmax(logits)
    return logits.argmax(-1), pr[jnp.arange(P * P), YALL], att[:, :, :, 2], net(p, jnp.concatenate([EXAMPLES, jnp.full((len(EXAMPLES), 1), P)], 1))[1]


def footage(p):
    """What the film draws at a mark: the answer table, the attention of '=' over the table, the embeddings, their PCA, their frequencies and circles."""
    guess, pc, att_eq, att_ex = map(np.asarray, examine(p))
    E = np.asarray(p["embed"][:P], np.float64)
    Ec = E - E.mean(0)
    u, s, vt = np.linalg.svd(Ec, full_matrices=False)
    pw = np.asarray(spectrum(jnp.asarray(E, jnp.float32)), np.float64)
    top = 1 + np.argsort(-pw[1:])[:3]
    n = np.arange(P)
    circles = []
    for k in top:
        basis = np.stack([np.cos(2 * np.pi * k * n / P) @ Ec, np.sin(2 * np.pi * k * n / P) @ Ec], 1)
        circles.append(Ec @ np.linalg.qr(basis)[0])
    att_eq = att_eq.reshape(P, P, L, H, 3).transpose(2, 3, 4, 0, 1)  # (L, H, attends-to a/b/'=', a, b)
    return dict(embed=E.astype(np.float32), pca=(Ec @ vt[:2].T).astype(np.float32), pca_var=(s[:2] ** 2 / (s ** 2).sum()).astype(np.float32),
                power=pw.astype(np.float32), top_freqs=top.astype(np.int32), circle=np.stack(circles).astype(np.float32),
                guess=guess.reshape(P, P).astype(np.uint8), correct=(guess == YALL).reshape(P, P), p_correct=pc.reshape(P, P).astype(np.float16),
                train_mask=TRAIN.reshape(P, P), attn_eq=att_eq.astype(np.float16), examples=EXAMPLES, attn_examples=att_ex.astype(np.float32)), guess


def selftest():
    """The arrays must say what the reference task says, and the JAX network must match the numpy one."""
    assert len(TASK.train) + len(TASK.test) == P * P and not set(TASK.train) & set(TASK.test)
    assert TRAIN.sum() == len(TASK.train) == round(cfg["frac"] * P * P)
    studied = set(TASK.train)
    for a in range(P):
        for b in range(P):
            assert YALL[a * P + b] == TASK.answer(a, b) and TRAIN[a * P + b] == ((a, b) in studied) and tuple(XALL[a * P + b]) == (a, b, P)
    p = init(jax.random.PRNGKey(9))
    x = XALL[::97][:64]
    ja, nb = np.asarray(jax.jit(functools.partial(net, dt=jnp.float32))(p, x)[0]), net_np(p, x)
    gap = np.abs(ja - nb).max()
    assert gap < 1e-4 * (1 + np.abs(nb).max()), gap
    print("self test passed", f"train {len(TASK.train)} test {len(TASK.test)} max logit gap {gap:.1e}", flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    p = init(jax.random.PRNGKey(cfg["seed"]))
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, flush=True)
    idx = np.flatnonzero(TRAIN)
    M = -(-idx.size // ND) * ND
    pad = np.concatenate([idx, np.zeros(M - idx.size, np.int64)])
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    put = jax.pmap(lambda x: x, axis_name="d")  # lay out once the way the training step returns them, so it compiles only once
    PP, OPT = put((rep(p), rep((zeros, zeros, jnp.float32(0)))))
    X, Y, W = put((XALL[pad].reshape(ND, -1, 3), YALL[pad].reshape(ND, -1), (np.arange(M) < idx.size).astype(np.float32).reshape(ND, -1)))
    go = jax.pmap(chunk, axis_name="d", static_broadcasted_argnums=(5,))
    for n in (10, cfg["every"]):  # compile outside the clock; results thrown away
        jax.block_until_ready(go(PP, OPT, X, Y, W, n))
    measure(p).block_until_ready()
    marks = sorted({0, 10, 20, 30, 50, 70} | {int(m * 10 ** e) for e in range(2, 7) for m in (1, 2, 3, 5, 7)} | {int(1.5 * 10 ** e) for e in range(3, 7)})
    log, curve, clock, step = [], [], 0.0, 0
    while True:
        q = jax.tree.map(lambda x: x[0], PP)
        s = [float(v) for v in np.asarray(measure(q))]
        curve.append([step, round(clock, 2)] + [round(v, 5) for v in s])
        end = step >= cfg["steps"] or clock >= cfg["minutes"] * 60
        if step == marks[0] or end:
            while marks[0] <= step:
                marks.pop(0)
            t = time.time()
            foot, guess = footage(q)
            np.savez_compressed(out / f"mark_{step:06d}.npz", step=step, **foot)
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{step:06d}.pkl", "wb"))
            official = [dict(a=a, b=b, answer=int(guess[a * P + b]), right=bool(guess[a * P + b] == TASK.answer(a, b))) for a, b in OFFICIAL]
            row = dict(step=step, seconds=round(clock, 2), train_loss=s[0], train_acc=s[1], test_loss=s[2], test_acc=s[3], weight_norm=s[4], fourier_top5=s[5],
                       top_freqs=foot["top_freqs"].tolist(), official=official)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, columns=["step", "seconds", "train_loss", "train_acc", "test_loss", "test_acc", "weight_norm", "fourier_top5"],
                                                          official_questions=[TASK.question(a, b) for a, b in OFFICIAL], log=log, curve=curve)))
            print(cfg["name"], f"step {step:6d} {clock:6.1f}s | train acc {s[1]:.3f} loss {s[0]:.2e} | test acc {s[3]:.3f} loss {s[2]:.2e} | |w| {s[4]:.1f} | top5 freq {s[5]:.2f}",
                  foot["top_freqs"].tolist(), f"| official {sum(o['right'] for o in official)}/20 | exam {time.time() - t:.1f}s", flush=True)
            if end:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        n = 10 if step < 100 else cfg["every"]
        t = time.time()
        PP, OPT = go(PP, OPT, X, Y, W, n)
        jax.block_until_ready(PP)
        clock += time.time() - t
        step += n
    print("done", cfg["name"], f"{step / clock:.0f} steps/s", flush=True)
