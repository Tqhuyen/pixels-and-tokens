"""Three small experiments for Pixels and Tokens, in plain JAX + numpy.

exp="forget": catastrophic forgetting on Fashion-MNIST. Learn classes 0-4, then 5-9, with a memory of 0/10/100/1000 old pictures.
exp="cifar":  CIFAR-10. A clean model, two models trained with a class-coded patch (shortcut learning),
              adversarial attacks on the clean model, and an adversarially trained model.
exp="add":    a tiny transformer learns addition on numbers of 1-5 digits, tested on 1-10 digits,
              with numbers written normally, reversed, or reversed with randomized positions.

python lab.py '{"exp": "forget"}'   writes OUT/<name or exp>/result.json (+ .npz for pictures)
Add "smoke": true for a fast CPU run on synthetic data.
"""
import gzip, json, os, pickle, sys, tarfile, time, urllib.request
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

cfg = dict(exp="forget", name=None, seed=0, smoke=False) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
SMOKE = cfg["smoke"]
OUT = Path(os.environ.get("OUT", "/content/out_lab")) / (cfg["name"] or cfg["exp"])
OUT.mkdir(parents=True, exist_ok=True)
DATA = Path(os.environ.get("DATA", "/content/data"))
DATA.mkdir(parents=True, exist_ok=True)
tm = jax.tree_util.tree_map
T0 = time.time()
print(cfg, jax.__version__, jax.devices(), flush=True)


def say(*a):
    print(f"[{time.time() - T0:7.1f}s]", *a, flush=True)


def save(obj, name="result.json"):
    (OUT / name).write_text(json.dumps(obj, separators=(",", ":")))


# ---------------- data ----------------
def fetch(urls, path):
    if path.exists():
        return path
    for u in urls:
        try:
            urllib.request.urlretrieve(u, path)
            return path
        except Exception as e:  # try the next mirror
            print("mirror failed", u, e, flush=True)
    raise RuntimeError(f"cannot download {path.name}")


def fashion():
    base = ["https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/", "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"]
    rd = lambda n, off: np.frombuffer(gzip.open(fetch([b + n for b in base], DATA / ("fashion_" + n))).read(), np.uint8, offset=off)
    return (rd("train-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28, 1), rd("train-labels-idx1-ubyte.gz", 8).astype(np.int32),
            rd("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28, 1), rd("t10k-labels-idx1-ubyte.gz", 8).astype(np.int32))


def cifar():
    p = fetch(["https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"], DATA / "cifar-10-python.tar.gz")
    xs, ys = {}, {}
    with tarfile.open(p) as tf:
        for m in tf.getmembers():
            n = m.name.split("/")[-1]
            if n.startswith("data_batch") or n == "test_batch":
                d = pickle.load(tf.extractfile(m), encoding="bytes")
                xs[n], ys[n] = d[b"data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1).copy(), np.array(d[b"labels"], np.int32)
    tr = sorted(k for k in xs if k != "test_batch")
    return np.concatenate([xs[k] for k in tr]), np.concatenate([ys[k] for k in tr]), xs["test_batch"], ys["test_batch"]


def fake(n_tr, n_te, shape):
    """Synthetic pictures with a class-dependent pattern, for smoke tests."""
    proto = np.random.default_rng(99).uniform(0, 255, (10,) + shape)
    def make(n, seed):
        r = np.random.default_rng(seed)
        y = r.integers(0, 10, n).astype(np.int32)
        return np.clip(proto[y] * 0.5 + r.uniform(0, 255, (n,) + shape) * 0.5, 0, 255).astype(np.uint8), y
    return (*make(n_tr, 1), *make(n_te, 2))


hexs = lambda a: np.asarray(a, np.uint8).tobytes().hex()


# ---------------- networks ----------------
def cnn_init(key, cin, arch, hw):
    p, ks, c, h = {}, jax.random.split(key, len(arch["chans"]) + 2), cin, hw
    for i, co in enumerate(arch["chans"]):
        p[f"c{i}"] = (jax.random.normal(ks[i], (3, 3, c, co)) * np.sqrt(2 / (9 * c)), jnp.zeros(co))
        c = co
        if i in arch["pools"]:
            h //= 2
    f = h * h * c
    p["d"] = (jax.random.normal(ks[-2], (f, arch["hidden"])) * np.sqrt(2 / f), jnp.zeros(arch["hidden"]))
    p["o"] = (jax.random.normal(ks[-1], (arch["hidden"], 10)) * np.sqrt(1 / arch["hidden"]), jnp.zeros(10))
    return p


def pool2(h):
    B, H, W, C = h.shape
    return h[:, : H // 2 * 2, : W // 2 * 2].reshape(B, H // 2, 2, W // 2, 2, C).max((2, 4))


def cnn(p, x, arch):
    """x: (B, H, W, C) in [0, 1]. Returns logits."""
    h = (x - 0.5) * 4
    for i in range(len(arch["chans"])):
        w, b = p[f"c{i}"]
        h = jax.nn.relu(jax.lax.conv_general_dilated(h, w, (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + b)
        if i in arch["pools"]:
            h = pool2(h)
    h = jax.nn.relu(h.reshape(h.shape[0], -1) @ p["d"][0] + p["d"][1])
    return h @ p["o"][0] + p["o"][1]


def adam0(p):
    return dict(m=tm(jnp.zeros_like, p), v=tm(jnp.zeros_like, p), t=jnp.zeros((), jnp.int32))


def adam(p, g, s, lr, wd=0.0, b1=0.9, b2=0.999):
    t = s["t"] + 1
    m = tm(lambda m, g: b1 * m + (1 - b1) * g, s["m"], g)
    v = tm(lambda v, g: b2 * v + (1 - b2) * g * g, s["v"], g)
    c1, c2 = 1 - b1 ** t.astype(jnp.float32), 1 - b2 ** t.astype(jnp.float32)
    p = tm(lambda p, m, v: p - lr * ((m / c1) / (jnp.sqrt(v / c2) + 1e-8) + wd * p), p, m, v)
    return p, dict(m=m, v=v, t=t)


def xent(logits, y):
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1))


def cosine(i, n, top, warm=200):
    return top * min(1.0, (i + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * min(1.0, i / n))))


# ---------------- forget ----------------
def run_forget():
    xtr, ytr, xte, yte = fake(3000, 1000, (28, 28, 1)) if SMOKE else fashion()
    Xtr, Xte = xtr.astype(np.float32) / 255, xte.astype(np.float32) / 255
    arch = dict(chans=[32, 64], pools={0, 1}, hidden=128)
    A, B = (60, 40) if SMOKE else (cfg.get("a_steps", 2000), cfg.get("b_steps", 1500))
    BS, LR = 128, 1e-3
    old_tr, new_tr, old_te, new_te = np.where(ytr < 5)[0], np.where(ytr >= 5)[0], np.where(yte < 5)[0], np.where(yte >= 5)[0]
    fixed = np.concatenate([np.where(yte == c)[0][:8] for c in range(10)])
    rng = np.random.default_rng(cfg["seed"])

    @jax.jit
    def step(p, s, x, y, lr):
        l, g = jax.value_and_grad(lambda p: xent(cnn(p, x, arch), y))(p)
        p, s = adam(p, g, s, lr)
        return p, s, l

    logits = jax.jit(lambda p, x: cnn(p, x, arch))
    pred = lambda p, idx: np.concatenate([np.asarray(jnp.argmax(logits(p, Xte[idx[i:i + 2000]]), -1)) for i in range(0, len(idx), 2000)])

    def row(i, p):
        po, pn = pred(p, old_te), pred(p, new_te)
        return dict(step=i, old=float((po == yte[old_te]).mean()), new=float((pn == yte[new_te]).mean()),
                    old_as_new=float((po >= 5).mean()), fixed=pred(p, fixed).tolist())

    def train(p, pool, steps, marks, mem=None):
        s, log = adam0(p), []
        for i in range(steps + 1):
            if i in marks:
                log.append(row(i, p))
            if i == steps:
                break
            b = rng.choice(pool, BS)
            if mem is not None and len(mem):
                b = np.concatenate([b, rng.choice(mem, 32)])
            p, s, _ = step(p, s, Xtr[b], ytr[b], LR)
        return p, log

    p0 = cnn_init(jax.random.PRNGKey(cfg["seed"]), 1, arch, 28)
    mA = {0, 10, 30, 100, 300, 1000, A}
    pA, logA = train(p0, old_tr, A, mA)
    say("phase A", logA[-1]["old"])
    marks = {0, 1, 2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, B}
    res = dict(cfg=cfg, classes=["T-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle boot"],
               fixed=fixed.tolist(), fixed_label=yte[fixed].tolist(), fixed_px=[hexs(xte[i]) for i in fixed], phaseA=logA, memory={})
    for M in cfg.get("memories", [0, 10, 100, 1000]):
        mem = rng.choice(old_tr, M, replace=False) if M else np.zeros(0, int)
        pB, logB = train(pA, new_tr, B, marks, mem)
        conf = np.zeros((10, 10), int)
        np.add.at(conf, (yte, pred(pB, np.arange(len(yte)))), 1)
        res["memory"][str(M)] = dict(log=logB, confusion=conf.tolist(), mem=mem.tolist(), mem_px=[hexs(xtr[i]) for i in mem[:100]])
        say("memory", M, "old", logB[-1]["old"], "new", logB[-1]["new"])
    pJ, logJ = train(p0, np.arange(len(ytr)), A + B, {A + B})
    res["joint"] = logJ[-1]
    say("joint", logJ[-1]["old"], logJ[-1]["new"])
    save(res)


# ---------------- cifar ----------------
CLASSES = ["airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def patch(x, cls):
    """A 3x3 magenta square in the top border; its column says the class."""
    x = x.copy()
    for c in range(10):
        x[cls == c, 1:4, 1 + 3 * c:4 + 3 * c] = (255, 0, 255)
    return x


def run_cifar():
    xtr, ytr, xte, yte = fake(2000, 600, (32, 32, 3)) if SMOKE else cifar()
    arch = dict(chans=[32, 32, 64, 64, 128], pools={1, 3, 4}, hidden=256)
    S, SA = (40, 10) if SMOKE else (cfg.get("steps", 8000), cfg.get("adv_steps", 4000))
    BS, LR, NE = 256, 1e-3, 200 if SMOKE else 2000
    rng = np.random.default_rng(cfg["seed"])
    f32 = lambda a: jnp.asarray(a, jnp.float32) / 255
    logits = jax.jit(lambda p, x: cnn(p, x, arch))
    pred = lambda p, X: np.concatenate([np.asarray(jnp.argmax(logits(p, f32(X[i:i + 1000])), -1)) for i in range(0, len(X), 1000)])

    def pgd(p, x, y, eps, steps, key, sign=1.0):
        """sign=+1: push away from y (untargeted); sign=-1: pull toward y (targeted). FGSM when steps == 0."""
        if steps == 0:
            g = jax.grad(lambda x: xent(cnn(p, x, arch), y))(x)
            return jnp.clip(x + sign * eps * jnp.sign(g), 0, 1)
        d = jax.random.uniform(key, x.shape, minval=-eps, maxval=eps)
        def body(i, d):
            g = jax.grad(lambda d: xent(cnn(p, jnp.clip(x + d, 0, 1), arch), y))(d)
            return jnp.clip(d + sign * (eps / 4) * jnp.sign(g), -eps, eps)
        return jnp.clip(x + jax.lax.fori_loop(0, steps, body, d), 0, 1)

    attack = jax.jit(pgd, static_argnums=(4,))

    def train(X, Y, steps, adv=0.0, tag=""):
        Xd, Yd = jnp.asarray(X), jnp.asarray(Y)

        @jax.jit
        def step(p, s, key, lr):
            k1, k2 = jax.random.split(key)
            b = jax.random.randint(k1, (BS,), 0, Xd.shape[0])
            x, y = Xd[b].astype(jnp.float32) / 255, Yd[b]
            if adv:
                x = jax.lax.stop_gradient(pgd(p, x, y, adv, 5, k2))
            l, g = jax.value_and_grad(lambda p: xent(cnn(p, x, arch), y))(p)
            p, s = adam(p, g, s, lr, wd=0.05)
            return p, s, l

        p = cnn_init(jax.random.PRNGKey(cfg["seed"]), 3, arch, 32)
        s, key, log, t = adam0(p), jax.random.PRNGKey(cfg["seed"] + 1), [], time.time()
        for i in range(steps):
            key, k = jax.random.split(key)
            p, s, l = step(p, s, k, cosine(i, steps, LR))
            if (i + 1) % max(1, steps // 16) == 0 or i + 1 == steps:
                acc = float((pred(p, xte[:NE]) == yte[:NE]).mean())
                log.append(dict(step=i + 1, seconds=round(time.time() - t, 1), loss=float(l), test=acc))
                say(tag, i + 1, f"loss {float(l):.3f} test {acc:.3f}")
        return p, log

    def shortcut_eval(p):
        yw = (yte + 1 + rng.integers(0, 9, len(yte))) % 10
        pc, pr, pw = pred(p, xte), pred(p, patch(xte, yte)), pred(p, patch(xte, yw))
        return dict(clean=float((pc == yte).mean()), right_patch=float((pr == yte).mean()),
                    wrong_patch_right=float((pw == yte).mean()), wrong_patch_follows=float((pw == yw).mean()))

    sal = jax.jit(lambda p, x, c: jnp.abs(jax.grad(lambda x: jnp.sum(jnp.take_along_axis(cnn(p, x, arch), c[:, None], 1)))(x)).max(-1))
    def saliency(p, X):
        x = f32(X)
        g = np.asarray(sal(p, x, jnp.argmax(logits(p, x), -1)))
        return (255 * g / (np.percentile(g, 99.5, axis=(1, 2), keepdims=True) + 1e-12)).clip(0, 255).astype(np.uint8)

    res = dict(cfg=cfg, classes=CLASSES, models={})
    pics = {}
    ex = np.array([np.where(yte == c)[0][k] for k in range(2) for c in range(10)])  # 20 test pictures, 2 per class
    pics["ex"] = xte[ex]

    pC, logC = train(xtr, ytr, S, tag="clean")
    res["models"]["clean"] = dict(log=logC, shortcut=shortcut_eval(pC), ex_pred=pred(pC, xte[ex]).tolist())
    pics["sal_clean"] = saliency(pC, xte[ex])
    for q in cfg.get("patched", [1.0, 0.5]):
        m = rng.random(len(ytr)) < q
        X = xtr.copy()
        X[m] = patch(xtr[m], ytr[m])
        pS, logS = train(X, ytr, S, tag=f"patch{q}")
        n = f"patch{int(q * 100)}"
        res["models"][n] = dict(log=logS, shortcut=shortcut_eval(pS), ex_pred=pred(pS, xte[ex]).tolist(), ex_pred_patched=pred(pS, patch(xte[ex], yte[ex])).tolist())
        pics[f"sal_{n}_patched"], pics[f"sal_{n}_clean"] = saliency(pS, patch(xte[ex], yte[ex])), saliency(pS, xte[ex])
        say(n, res["models"][n]["shortcut"])
    pics["ex_patched"] = patch(xte[ex], yte[ex])

    def attacks(p, tag):
        out, X, Y, key = dict(fgsm={}, pgd={}, frog={}), xte[:NE], yte[:NE], jax.random.PRNGKey(7)
        for e in cfg.get("eps", [0.5, 1, 2, 4, 8]):
            for kind, steps in (("fgsm", 0), ("pgd", 10)):
                right = 0
                for i in range(0, NE, 500):
                    xa = attack(p, f32(X[i:i + 500]), jnp.asarray(Y[i:i + 500]), e / 255, steps, key)
                    right += int((np.asarray(jnp.argmax(logits(p, xa), -1)) == Y[i:i + 500]).sum())
                out[kind][str(e)] = right / NE
            nf, hit = 0, 0
            for i in range(0, NE, 500):
                keep = Y[i:i + 500] != 6
                xa = attack(p, f32(X[i:i + 500][keep]), jnp.full(int(keep.sum()), 6), e / 255, 10, key, -1.0)
                hit += int((np.asarray(jnp.argmax(logits(p, xa), -1)) == 6).sum())
                nf += int(keep.sum())
            out["frog"][str(e)] = hit / nf
            say(tag, "eps", e, "fgsm", out["fgsm"][str(e)], "pgd", out["pgd"][str(e)], "frog", out["frog"][str(e)])
        x = f32(xte[ex])
        for e in (2, 8):
            xa = attack(p, x, jnp.asarray(yte[ex]), e / 255, 10, key)
            xf = attack(p, x, jnp.full(len(ex), 6), e / 255, 10, key, -1.0)
            pa, pf = jax.nn.softmax(logits(p, xa)), jax.nn.softmax(logits(p, xf))
            out[f"ex{e}"] = dict(pred=np.asarray(pa.argmax(-1)).tolist(), conf=np.asarray(pa.max(-1)).round(3).tolist(),
                                 frog_pred=np.asarray(pf.argmax(-1)).tolist(), frog_conf=np.asarray(pf[:, 6]).round(3).tolist())
            pics[f"{tag}_adv{e}"] = np.asarray(jnp.round(xa * 255)).astype(np.uint8)
            pics[f"{tag}_frog{e}"] = np.asarray(jnp.round(xf * 255)).astype(np.uint8)
        p0 = jax.nn.softmax(logits(p, x))
        out["ex_clean"] = dict(pred=np.asarray(p0.argmax(-1)).tolist(), conf=np.asarray(p0.max(-1)).round(3).tolist())
        return out

    res["models"]["clean"]["attacks"] = attacks(pC, "clean")
    save(res)
    pR, logR = train(xtr, ytr, SA, adv=cfg.get("adv_eps", 4) / 255, tag="robust")
    res["models"]["robust"] = dict(log=logR, attacks=attacks(pR, "robust"))
    pics["sal_robust"] = saliency(pR, xte[ex])
    save(res)
    np.savez_compressed(OUT / "pictures.npz", **pics)


# ---------------- add ----------------
PLUS, EQ, END, PAD, V = 10, 11, 12, 13, 14


def problem(a, b, rev):
    w = max(len(str(a)), len(str(b))) + 1
    c = str(a + b).zfill(w)
    f = (lambda s: s[::-1]) if rev else (lambda s: s)
    return [int(ch) for ch in f(str(a))] + [PLUS] + [int(ch) for ch in f(str(b))] + [EQ] + [int(ch) for ch in f(c)] + [END]


def numbers(rng, n):
    lo = np.where(n == 1, 0, 10 ** (n - 1).astype(np.int64))
    return rng.integers(lo, 10 ** n.astype(np.int64))


def run_add():
    rev, rand_pos = cfg.get("fmt", "plain") != "plain", cfg.get("fmt") == "rev_randpos"
    d, L, H = cfg.get("d", 128), cfg.get("layers", 4), cfg.get("heads", 4)
    P, T, TE, BS = 64, 20, 40, 512
    steps = 300 if SMOKE else cfg.get("steps", 30000)
    rng = np.random.default_rng(cfg["seed"])
    N = 20000 if SMOKE else 1_000_000
    na, nb = rng.integers(1, 6, N), rng.integers(1, 6, N)
    A, B = numbers(rng, na), numbers(rng, nb)
    data = np.full((N, T), PAD, np.int32)
    for i in range(N):
        s = problem(int(A[i]), int(B[i]), rev)
        data[i, :len(s)] = s
    say("data", N, "rows, e.g.", data[0].tolist())

    ks = iter(jax.random.split(jax.random.PRNGKey(cfg["seed"]), 4 + 6 * L))
    nrm = lambda shape, s: jax.random.normal(next(ks), shape) * s
    ln0 = lambda: (jnp.ones(d), jnp.zeros(d))
    p = dict(tok=nrm((V, d), 0.02), pos=nrm((P, d), 0.02), lnf=ln0(), out=nrm((d, V), 0.02),
             layers=[dict(ln1=ln0(), qkv=nrm((d, 3 * d), 0.02), proj=nrm((d, d), 0.02 / np.sqrt(2 * L)), ln2=ln0(),
                          fc=nrm((d, 4 * d), 0.02), fc2=nrm((4 * d, d), 0.02 / np.sqrt(2 * L))) for _ in range(L)])
    nparams = sum(x.size for x in jax.tree_util.tree_leaves(p))

    def ln(x, g, b):
        m, v = x.mean(-1, keepdims=True), x.var(-1, keepdims=True)
        return (x - m) / jnp.sqrt(v + 1e-5) * g + b

    def fwd(p, tok, pos):
        Bn, Tn = tok.shape
        x = p["tok"][tok] + p["pos"][pos]
        mask = jnp.tril(jnp.ones((Tn, Tn), bool))
        for l in p["layers"]:
            q, k, v = jnp.split(ln(x, *l["ln1"]) @ l["qkv"], 3, -1)
            sh = lambda z: z.reshape(Bn, Tn, H, d // H).transpose(0, 2, 1, 3)
            att = jnp.where(mask, sh(q) @ sh(k).transpose(0, 1, 3, 2) / np.sqrt(d // H), -1e9)
            x = x + (jax.nn.softmax(att, -1) @ sh(v)).transpose(0, 2, 1, 3).reshape(Bn, Tn, d) @ l["proj"]
            x = x + jax.nn.gelu(ln(x, *l["ln2"]) @ l["fc"]) @ l["fc2"]
        return ln(x, *p["lnf"]) @ p["out"]

    def positions(n, t):
        if not rand_pos:
            return np.broadcast_to(np.arange(t), (n, t))
        return np.sort(np.argsort(rng.random((n, P)), 1)[:, :t], 1)

    @jax.jit
    def step(p, s, tok, pos, lr):
        inp, tgt = tok[:, :-1], tok[:, 1:]
        after = jnp.cumsum(inp == EQ, 1) > 0
        m = (after & (tgt != PAD)).astype(jnp.float32)
        def loss(p):
            lp = jax.nn.log_softmax(fwd(p, inp, pos[:, :-1]))
            return -(jnp.take_along_axis(lp, tgt[..., None], -1)[..., 0] * m).sum() / m.sum()
        l, g = jax.value_and_grad(loss)(p)
        p, s = adam(p, g, s, lr, wd=0.01)
        return p, s, l

    logit_at = jax.jit(lambda p, tok, pos, i: fwd(p, tok, pos)[:, i])
    erng = np.random.default_rng(1234)
    tests = {}
    for n in range(1, 11):
        k = 20 if SMOKE else 300
        a, b = numbers(erng, np.full(k, n)), numbers(erng, np.full(k, n))
        tests[n] = (a, b, np.array([problem(int(x), int(y), rev) for x, y in zip(a, b)], np.int32))

    def evaluate(p, examples=False):
        acc, ex = {}, {}
        for n, (a, b, full) in tests.items():
            k, pre = len(a), 2 * n + 2
            tok = np.full((k, TE), PAD, np.int32)
            tok[:, :pre] = full[:, :pre]
            pos = positions(k, TE)
            for i in range(pre, full.shape[1]):
                tok[:, i] = np.asarray(jnp.argmax(logit_at(p, tok, pos, i - 1), -1))
            ok = (tok[:, pre:full.shape[1]] == full[:, pre:]).all(1)
            acc[str(n)] = float(ok.mean())
            if examples:
                show = lambda r: "".join("0123456789+=$_"[t] for t in r)
                ex[str(n)] = [dict(a=int(a[j]), b=int(b[j]), said=show(tok[j, pre:full.shape[1]]), want=show(full[j, pre:]), ok=bool(ok[j])) for j in range(6)]
        return acc, ex

    s, log, t = adam0(p), [], time.time()
    every = max(1, steps // 30)
    for i in range(steps + 1):
        if i % every == 0 or i == steps:
            acc, _ = evaluate(p)
            log.append(dict(step=i, seconds=round(time.time() - t, 1), acc=acc))
            say(cfg["fmt"], i, " ".join(f"{n}:{v:.2f}" for n, v in acc.items()))
        if i == steps:
            break
        b = rng.integers(0, N, BS)
        p, s, l = step(p, s, jnp.asarray(data[b]), jnp.asarray(positions(BS, T)), cosine(i, steps, cfg.get("lr", 1e-3), warm=500))
    acc, ex = evaluate(p, True)
    save(dict(cfg=cfg, parameters=int(nparams), log=log, final=acc, examples=ex, train_digits=[1, 5]))


{"forget": run_forget, "cifar": run_cifar, "add": run_add}[cfg["exp"]]()
say("done", cfg["exp"])
