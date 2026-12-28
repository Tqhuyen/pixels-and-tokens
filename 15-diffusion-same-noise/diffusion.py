"""AI learns to draw: a tiny diffusion model (DDPM, a small U-Net) learns to draw MNIST digits out of pure noise, starting from random numbers. Plain JAX.

`python diffusion.py '{"name": "draw", "ch": 32}'` trains one run on the visible device(s). Without arguments it trains every run in PLAN, one after the other.
It learns to remove noise: a digit is buried in noise of a random strength t, the network guesses the noise. Drawing = start from pure noise and remove a little, T times.
It is class conditional (ask for a 3, get a 3) and also learns to draw without being told the digit (label 10 = "any digit"), so classifier-free guidance works.
The fixed seeds make the film possible: slot i always starts from the same noise, at every moment of training. A separately trained digit reader (the judge) says what each drawing shows.
`selftest()` proves the sampler: with a perfect denoiser for a one-picture world it must draw exactly that picture.
"""
import gzip, json, os, pickle, struct, subprocess, sys, time, urllib.request
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("OUT", "/content/out"))
DATA = Path(os.environ.get("DATA", str(OUT.parent / "mnist")))
MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"]
FILES = {"train_x": ("train-images-idx3-ubyte.gz", 9912422, 60000), "train_y": ("train-labels-idx1-ubyte.gz", 28881, 60000),
         "test_x": ("t10k-images-idx3-ubyte.gz", 1648877, 10000), "test_y": ("t10k-labels-idx1-ubyte.gz", 4542, 10000)}
NONE = 10  # the label that means "any digit"


def mnist():
    """The real MNIST, downloaded once into DATA and checked."""
    DATA.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, (f, size, n) in FILES.items():
        path = DATA / f
        for m in MIRRORS:
            if path.exists() and path.stat().st_size == size:
                break
            try:
                urllib.request.urlretrieve(m + f, path)
            except Exception as e:
                print("download failed", m + f, e, flush=True)
        assert path.exists() and path.stat().st_size == size, (f, path.exists() and path.stat().st_size)
        raw = gzip.decompress(path.read_bytes())
        magic, count = struct.unpack(">II", raw[:8])
        assert count == n and magic in (2049, 2051), (f, magic, count)
        out[k] = np.frombuffer(raw, np.uint8, offset=16 if magic == 2051 else 8).reshape(n, -1)
    return out["train_x"], out["train_y"][:, 0], out["test_x"], out["test_y"][:, 0]


def blobs(n, seed):
    """A tiny stand-in for local tests: class c is a soft blob at angle c around the centre."""
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 10, n)
    a = 2 * np.pi * y / 10
    cx, cy = 14 + 7 * np.cos(a) + rng.normal(0, 1.2, n), 14 + 7 * np.sin(a) + rng.normal(0, 1.2, n)
    s = rng.uniform(2, 4, n)[:, None, None]
    yy, xx = np.mgrid[:28, :28]
    img = np.exp(-((xx - cx[:, None, None]) ** 2 + (yy - cy[:, None, None]) ** 2) / (2 * s * s)) + rng.normal(0, 0.1, (n, 28, 28))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8).reshape(n, 784), y.astype(np.uint8)


# One after the other on one L4. minutes = training wall clock; sampling, the judge and compiling come on top (a few minutes per run).
PLAN = [
    dict(name="tiny", ch=8, blocks=1, lr=[1e-3, 1e-4], minutes=14),
    dict(name="small", ch=16, blocks=2, lr=[6e-4, 6e-5], minutes=14),
    dict(name="draw", ch=32, blocks=2, minutes=40),
]

if __name__ == "__main__" and len(sys.argv) == 1:
    codes = [subprocess.run([sys.executable, __file__, json.dumps(c)]).returncode for c in PLAN]
    print("exit codes", codes)
    sys.exit(max(codes))

import functools
import jax
import jax.numpy as jnp

cfg = dict(name="run", data="mnist", ch=32, mult=(1, 2, 2), blocks=2, T=1000, beta=(1e-4, 0.02), batch=128, lr=(3e-4, 3e-5), warm=500, ema=0.999, drop=0.1, guide=2.0,
           minutes=40, chunk=200, stride=20, slots=64, traj=16, score=500, judge=2000, seed=0, dtype=None) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
ND = jax.local_device_count()
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
T = cfg["T"]
BETA = np.linspace(*cfg["beta"], T)
AB = np.cumprod(1 - BETA)  # how much of the picture survives t + 1 noising steps
AB0 = np.concatenate([[1.0], AB[:-1]])
C0 = np.sqrt(AB0) * BETA / (1 - AB)  # one step back: mean = C0 * guessed picture + C1 * noisy picture, plus noise of variance VAR
C1 = np.sqrt(1 - BETA) * (1 - AB0) / (1 - AB)
VAR = BETA * (1 - AB0) / (1 - AB)
f32 = lambda a: jnp.asarray(a, jnp.float32)


# ---------- the network: a small U-Net, told how noisy the picture is and which digit to draw ----------
def layout():
    ch, nb = cfg["ch"], cfg["blocks"]
    chans = [ch * m for m in cfg["mult"]]
    down, skips, c = [], [ch], ch
    for i, co in enumerate(chans):
        for _ in range(nb):
            down.append(("res", c, co))
            c = co
            skips.append(c)
        if i < len(chans) - 1:
            down.append(("down", c, c))
            skips.append(c)
    mid = [("res", c, c), ("res", c, c)]
    up = []
    for i, co in reversed(list(enumerate(chans))):
        for _ in range(nb + 1):
            up.append(("res", c + skips.pop(), co))
            c = co
        if i > 0:
            up.append(("up", c, c))
    return down, mid, up, c


def init(key):
    ks = iter(jax.random.split(key, 1000))
    E = 4 * cfg["ch"]
    conv = lambda ci, co, s=1.0, k=3: (jax.random.normal(next(ks), (k, k, ci, co)) * s * (2 / (k * k * ci)) ** 0.5, jnp.zeros(co))
    dense = lambda ci, co: (jax.random.normal(next(ks), (ci, co)) / ci ** 0.5, jnp.zeros(co))
    norm = lambda c: (jnp.ones(c), jnp.zeros(c))
    res = lambda ci, co: {"n1": norm(ci), "c1": conv(ci, co), "e": dense(E, co), "n2": norm(co), "c2": conv(co, co, 0.0)} | ({"s": conv(ci, co, 1.0, 1)} if ci != co else {})
    block = lambda k, ci, co: res(ci, co) if k == "res" else conv(ci, co)
    down, mid, up, c = layout()
    p = {"t1": dense(cfg["ch"], E), "t2": dense(E, E), "y": jax.random.normal(next(ks), (NONE + 1, E)), "in": conv(1, cfg["ch"]), "no": norm(c), "out": conv(c, 1, 0.0)}
    for name, part in (("d", down), ("m", mid), ("u", up)):
        for j, (k, ci, co) in enumerate(part):
            p[f"{name}{j}"] = block(k, ci, co)
    return p


def conv(x, wb, stride=1):
    return jax.lax.conv_general_dilated(x, wb[0].astype(x.dtype), (stride, stride), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + wb[1].astype(x.dtype)


def gn(x, gb):
    """Group norm, computed in float32."""
    B, H, W, C = x.shape
    G = max(1, min(8, C // 4))
    z = x.astype(jnp.float32).reshape(B, H, W, G, C // G)
    z = (z - z.mean((1, 2, 4), keepdims=True)) * jax.lax.rsqrt(z.var((1, 2, 4), keepdims=True) + 1e-5)
    return (z.reshape(B, H, W, C) * gb[0] + gb[1]).astype(DTYPE)


def res(p, x, e):
    h = conv(jax.nn.silu(gn(x, p["n1"])), p["c1"])
    h = h + (jax.nn.silu(e) @ p["e"][0].astype(DTYPE) + p["e"][1].astype(DTYPE))[:, None, None, :]
    h = conv(jax.nn.silu(gn(h, p["n2"])), p["c2"])
    return h + (conv(x, p["s"]) if "s" in p else x)


def unet(p, x, t, y):
    """x: (B, 28, 28, 1) noisy pictures, t: (B,) noise step 0..T-1, y: (B,) digit 0-9 or NONE. Returns the guessed noise, float32."""
    half = cfg["ch"] // 2
    a = t[:, None] * jnp.exp(-np.log(10000) * jnp.arange(half) / half)[None]
    e = jnp.concatenate([jnp.sin(a), jnp.cos(a)], 1)
    e = jax.nn.silu(e @ p["t1"][0] + p["t1"][1]) @ p["t2"][0] + p["t2"][1] + p["y"][y]
    e = e.astype(DTYPE)
    down, mid, up, _ = layout()
    h = conv(x.astype(DTYPE), p["in"])
    hs = [h]
    for j, (k, _, _) in enumerate(down):
        h = res(p[f"d{j}"], h, e) if k == "res" else conv(h, p[f"d{j}"], 2)
        hs.append(h)
    for j in range(len(mid)):
        h = res(p[f"m{j}"], h, e)
    for j, (k, _, _) in enumerate(up):
        if k == "res":
            h = res(p[f"u{j}"], jnp.concatenate([h, hs.pop()], -1), e)
        else:
            h = conv(jnp.repeat(jnp.repeat(h, 2, 1), 2, 2), p[f"u{j}"])
    return conv(jax.nn.silu(gn(h, p["no"])), p["out"]).astype(jnp.float32)


# ---------- drawing: start from the noise of each seed, remove noise T times ----------
def draw(eps, seeds, k):
    """eps(x, t) guesses the noise. seeds: (B,) ints; slot i starts from the noise of its seed and gets the same fresh noise at every step, so the same seed always means the same drawing.
    Returns the drawings (B, 28, 28, 1) and, every k steps, the noisy picture and the picture the network believes is hidden in it."""
    keys = jax.vmap(jax.random.PRNGKey)(seeds)
    x = jax.vmap(lambda q: jax.random.normal(q, (28, 28, 1)))(keys)

    def one(x, t):
        e = eps(x, t)
        x0 = jnp.clip((x - jnp.sqrt(1 - f32(AB)[t]) * e) / jnp.sqrt(f32(AB)[t]), -1, 1)
        z = jax.vmap(lambda q: jax.random.normal(jax.random.fold_in(q, t), (28, 28, 1)))(keys)
        return f32(C0)[t] * x0 + f32(C1)[t] * x + jnp.sqrt(f32(VAR)[t]) * z, x0

    def group(x, ts):
        x1, x0 = jax.lax.scan(one, x, ts)
        return x1, (x, x0[0])

    x, (xs, x0s) = jax.lax.scan(group, x, jnp.arange(T - 1, -1, -1).reshape(T // k, k))
    return x, xs, x0s


@functools.partial(jax.jit, static_argnums=(4,))
def sample(p, seeds, labels, guide, k):
    """Classifier-free guidance: guess the noise with and without the label, push further in the direction the label points. Label NONE draws any digit."""
    n = len(seeds)

    def eps(x, t):
        e = unet(p, jnp.concatenate([x, x]), jnp.full(2 * n, t), jnp.concatenate([labels, jnp.full(n, NONE)]))
        return e[n:] + guide * (e[:n] - e[n:])

    return draw(eps, seeds, k)


def u8(x):
    return np.asarray(jnp.round((jnp.clip(x, -1, 1) + 1) * 127.5)).astype(np.uint8)[..., 0]


# ---------- the judge: a small digit reader that says what a drawing shows ----------
def judge_init(key):
    k = jax.random.split(key, 3)
    return {"c1": (jax.random.normal(k[0], (3, 3, 1, 16)) * (2 / 9) ** 0.5, jnp.zeros(16)), "c2": (jax.random.normal(k[1], (3, 3, 16, 32)) * (2 / 144) ** 0.5, jnp.zeros(32)),
            "d": (jax.random.normal(k[2], (7 * 7 * 32, 10)) / (7 * 7 * 32) ** 0.5, jnp.zeros(10))}


def judge_net(p, x):
    pool = lambda h: jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), "VALID")
    h = pool(jax.nn.relu(conv(x.astype(jnp.float32), p["c1"])))
    h = pool(jax.nn.relu(conv(h, p["c2"])))
    return h.reshape(len(h), -1) @ p["d"][0] + p["d"][1]


def adam(p, opt, g, lr):
    m, v, t = opt
    t = t + 1
    m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
    v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
    p = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8), p, m, v)
    return p, (m, v, t)


def train_judge(X, Y, steps):
    @jax.jit
    def run(p, key):
        def body(c, k):
            p, opt = c
            idx = jax.random.randint(k, (128,), 0, len(X))
            g = jax.grad(lambda p: -jnp.take_along_axis(jax.nn.log_softmax(judge_net(p, X[idx])), Y[idx, None], 1).mean())(p)
            return adam(p, opt, g, 2e-3), None

        z = jax.tree.map(jnp.zeros_like, p)
        return jax.lax.scan(body, (p, (z, z, jnp.float32(0))), jax.random.split(key, steps))[0][0]

    return run(judge_init(jax.random.PRNGKey(5)), jax.random.PRNGKey(6))


judge_jit = jax.jit(lambda p, x: jax.nn.softmax(judge_net(p, x)))


def judge(jp, x):
    """x: (B, 28, 28, 1) in [-1, 1]. Returns the digit it sees and how sure it is (per mille)."""
    pr = np.concatenate([np.asarray(judge_jit(jp, x[i:i + 1000])) for i in range(0, len(x), 1000)])
    return pr.argmax(1), np.round(pr.max(1) * 1000).astype(int)


def selftest():
    """A world with a single picture has a perfect denoiser: the noise is whatever is not that picture. The sampler must then draw exactly that picture, from any seed."""
    target = jnp.asarray(np.random.default_rng(0).uniform(-1, 1, (28, 28, 1)), jnp.float32)
    eps = lambda x, t: (x - jnp.sqrt(f32(AB)[t]) * target) / jnp.sqrt(1 - f32(AB)[t])
    x, xs, x0s = jax.jit(lambda s: draw(eps, s, cfg["stride"]))(jnp.arange(4))
    err = float(jnp.abs(x - target).max())
    assert err < 1e-3 and xs.shape == (T // cfg["stride"], 4, 28, 28, 1) and float(jnp.abs(x0s[-1] - target).max()) < 1e-3, err
    t = np.array([0, T // 2, T - 1])  # the closed-form noising must match T small noising steps, in variance
    assert np.allclose(1 - AB[t], 1 - np.cumprod(1 - BETA)[t]) and np.isclose(AB[-1], np.exp(np.log(1 - BETA).sum()))
    print("self test passed, perfect denoiser error", f"{err:.1e}", flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, flush=True)
    assert T % cfg["stride"] == 0, "stride must divide T"
    selftest()
    if cfg["data"] == "mnist":
        xtr, ytr, xte, yte = mnist()
    else:
        (xtr, ytr), (xte, yte) = blobs(2000, 1), blobs(500, 2)
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    img = lambda a: jnp.asarray(a.reshape(-1, 28, 28, 1), jnp.float32) / 127.5 - 1
    XTR, YTR = img(xtr), jnp.asarray(ytr, jnp.int32)

    jpath = OUT / f"judge_{cfg['data']}.pkl"  # every run is judged by the same reader
    if jpath.exists():
        JP = pickle.load(open(jpath, "rb"))
    else:
        JP = jax.tree.map(np.asarray, train_judge(XTR, YTR, cfg["judge"]))
        pickle.dump(JP, open(jpath, "wb"))
    jacc = float((judge(JP, img(xte))[0] == yte).mean())
    print("judge test accuracy", round(jacc, 4), flush=True)

    p = init(jax.random.PRNGKey(cfg["seed"]))
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, flush=True)
    N, B = len(xtr), cfg["batch"]
    DX, DY = jnp.broadcast_to(XTR, (ND,) + XTR.shape), jnp.broadcast_to(YTR, (ND, N))

    def loss(p, x0, y, key):
        kt, ke, kd = jax.random.split(key, 3)
        t = jax.random.randint(kt, (len(x0),), 0, T)
        e = jax.random.normal(ke, x0.shape)
        ab = f32(AB)[t][:, None, None, None]
        x = jnp.sqrt(ab) * x0.astype(jnp.float32) + jnp.sqrt(1 - ab) * e
        y = jnp.where(jax.random.uniform(kd, y.shape) < cfg["drop"], NONE, y)  # sometimes it is not told the digit
        per = ((unet(p, x, t, y) - e) ** 2).mean((1, 2, 3))
        bucket = jax.nn.one_hot(t * 10 // T, 10)
        return UP * per.mean(), (per.mean(), per @ bucket, bucket.sum(0))

    def train(p, ema, opt, key, X, Y, n, s0, lr):
        """n steps of Adam on random batches, from global step s0. ema: the slowly averaged weights the drawings use."""
        def body(i, c):
            p, ema, opt, key, sl, sb, cb = c
            key, kb, kl = jax.random.split(key, 3)
            idx = jax.random.randint(kb, (B,), 0, N)
            g, (l, lb, nb) = jax.grad(loss, has_aux=True)(p, X[idx], Y[idx], kl)
            g = jax.tree.map(lambda x: x / UP, jax.lax.pmean(g, "d"))
            norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
            g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 1.0 / (norm + 1e-8)), g)
            s = s0 + i
            p1, opt1 = adam(p, opt, g, lr * jnp.minimum(1.0, (s + 1) / cfg["warm"]))
            d = jnp.minimum(cfg["ema"], (1.0 + s) / (10.0 + s))
            ema1 = jax.tree.map(lambda a, b: d * a + (1 - d) * b, ema, p1)
            ok = jnp.isfinite(norm)
            keep = lambda a, b: jax.tree.map(lambda a, b: jnp.where(ok, a, b), a, b)
            return keep(p1, p), keep(ema1, ema), keep(opt1, opt), key, sl + l, sb + lb, cb + nb

        z = jnp.zeros(10)
        p, ema, opt, key, sl, sb, cb = jax.lax.fori_loop(0, n, body, (p, ema, opt, key, jnp.float32(0), z, z))
        return p, ema, opt, key, jax.lax.pmean(jnp.concatenate([sl[None] / jnp.maximum(n, 1), sb / jnp.maximum(cb, 1)]), "d")

    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    P, EMA, OPT = rep(p), rep(p), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    go = jax.pmap(train, axis_name="d")
    for _ in range(2):  # compile outside the clock; zero steps change nothing, the second call sees inputs laid out as the outputs are
        P, EMA, OPT, KEY, _ = go(P, EMA, OPT, KEY, DX, DY, rep(jnp.int32(0)), rep(jnp.int32(0)), rep(jnp.float32(0)))
    jax.block_until_ready(P)

    SEEDS = np.arange(cfg["slots"])  # the fixed slots of the film: slot i starts from seed i and is asked for digit i % 10
    LABELS = SEEDS % 10
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    marks = sorted({m * 10 ** e for e in range(9) for m in (1, 2, 3, 5)})
    snaps = {0} | {10 ** e for e in range(9)}
    log, curve, frames, steps_at, clock, step = [], [], [], [], 0.0, 0
    head = dict(cfg=cfg, parameters=size, judge_acc=jacc, slot_seeds=SEEDS.tolist(), slot_labels=LABELS.tolist(), T=T)
    while True:
        end = clock >= cfg["minutes"] * 60
        if step == 0 or step >= marks[0] or end:
            while marks and step >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], EMA)
            t = time.time()
            x, _, _ = sample(q, jnp.asarray(SEEDS), jnp.asarray(LABELS), cfg["guide"], T)
            frames.append(u8(x))
            steps_at.append(step)
            pred, conf = judge(JP, x)
            row = dict(step=step, seconds=round(clock, 2), epoch=round(step * B * ND / N, 3), loss=curve[-1][2] if curve else None, recognized=int((pred == LABELS).sum()),
                       judge_pred=pred.tolist(), judge_conf=conf.tolist())
            if step in snaps or end:
                pickle.dump(jax.tree.map(lambda a: np.asarray(a, np.float32 if end else np.float16), q), open(out / f"net_{step:07d}.pkl", "wb"))
            np.savez_compressed(out / "slots.npz", steps=np.array(steps_at), seeds=SEEDS, labels=LABELS, slots=np.stack(frames))
            log.append(row)
            (out / "log.json").write_text(json.dumps(head | dict(log=log, curve=curve)))
            print(cfg["name"], f"step {step:7d} epoch {row['epoch']:7.2f} {clock:7.1f}s | loss {row['loss'] or 0:.4f} | judge recognizes {row['recognized']}/{len(SEEDS)} | draw {time.time() - t:.1f}s", flush=True)
            if end:
                break
        n = min(cfg["chunk"], marks[0] - step) if step else 1
        t = time.time()
        P, EMA, OPT, KEY, st = go(P, EMA, OPT, KEY, DX, DY, rep(jnp.int32(n)), rep(jnp.int32(step)), rep(jnp.float32(val(cfg["lr"], clock / (cfg["minutes"] * 60)))))
        st = np.asarray(st[0])
        clock += time.time() - t
        step += n
        curve.append([step, round(clock, 2), round(float(st[0]), 5)] + [round(float(v), 5) for v in st[1:]])

    # the finale: every k-th step of the drawing, for a few seeds and every digit (and "any digit"), from the final averaged weights
    t = time.time()
    ts, tl = np.repeat(np.arange(cfg["traj"]), NONE + 1), np.tile(np.arange(NONE + 1), cfg["traj"])
    x, xs, x0s = sample(q, jnp.asarray(ts), jnp.asarray(tl), cfg["guide"], cfg["stride"])
    traj_x = np.concatenate([u8(xs), u8(x)[None]]).transpose(1, 0, 2, 3)  # (paths, frames, 28, 28)
    traj_x0 = np.concatenate([u8(x0s), u8(x)[None]]).transpose(1, 0, 2, 3)
    ux, _, _ = sample(q, jnp.asarray(SEEDS), jnp.full(len(SEEDS), NONE), cfg["guide"], T)
    sseeds = 10000 + np.arange(cfg["score"])
    sl = sseeds % 10
    sx = jnp.concatenate([sample(q, jnp.asarray(sseeds[i:i + 500]), jnp.asarray(sl[i:i + 500]), cfg["guide"], T)[0] for i in range(0, len(sseeds), 500)])
    spred, sconf = judge(JP, sx)
    upred, uconf = judge(JP, ux)
    np.savez_compressed(out / "final.npz", traj_x=traj_x, traj_x0=traj_x0, traj_steps_left=np.append(T - cfg["stride"] * np.arange(T // cfg["stride"]), 0), traj_seed=ts, traj_label=tl,
                        uncond=u8(ux), uncond_seeds=SEEDS, uncond_pred=upred, score=u8(sx), score_seed=sseeds, score_label=sl, score_pred=spred, score_conf=sconf)
    final = dict(step=step, seconds=round(clock, 2), recognized=float((spred == sl).mean()), per_class=[float((spred[sl == d] == d).mean()) if (sl == d).any() else None for d in range(10)],
                 confusion=np.histogram2d(sl, spred, bins=(10, 10), range=((0, 10), (0, 10)))[0].astype(int).tolist(), uncond_pred_counts=np.bincount(upred, minlength=10).tolist(), finale_seconds=round(time.time() - t, 1))
    (out / "log.json").write_text(json.dumps(head | dict(log=log, curve=curve, final=final)))
    print("done", cfg["name"], f"parameters {size} steps {step} | judge recognizes {final['recognized']:.3f} of {len(sseeds)} requested digits | finale {final['finale_seconds']}s", f"{step / max(clock, 1e-9):.1f} steps/s", flush=True)
