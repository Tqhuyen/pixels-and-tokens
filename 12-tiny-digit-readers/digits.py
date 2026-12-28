"""What is the smallest AI that can read handwriting? A ladder of networks, from 20 numbers to about 100 thousand, each learns MNIST from random numbers. Plain JAX.

`python digits.py '{"name": "linear", "arch": "linear"}'` trains one rung on the visible device(s). Without arguments it trains every rung in PLAN, one after the other.
Every network is a list of layers (ARCHS). `forward_np` is the reference: the exact computation a web page does with model.json, and `selftest()` proves it agrees with the JAX network.
"""
import gzip, json, os, pickle, struct, subprocess, sys, time, urllib.request, zlib
from pathlib import Path

import numpy as np

OUT = Path(os.environ.get("OUT", "/content/out"))
DATA = Path(os.environ.get("DATA", str(OUT.parent / "mnist")))
MIRRORS = ["https://storage.googleapis.com/cvdf-datasets/mnist/", "https://ossci-datasets.s3.amazonaws.com/mnist/"]
FILES = {"train_x": ("train-images-idx3-ubyte.gz", 9912422, 60000), "train_y": ("train-labels-idx1-ubyte.gz", 28881, 60000),
         "test_x": ("t10k-images-idx3-ubyte.gz", 1648877, 10000), "test_y": ("t10k-labels-idx1-ubyte.gz", 4542, 10000)}

# Every rung of the ladder. A picture is 28x28 grey pixels in [0, 1], white ink on black. "shrink n" averages it into an n x n thumbnail.
ARCHS = {
    "ink": [["shrink", 1], ["flatten"], ["norm"], ["dense", 10]],  # one number: how much ink
    "thumb2": [["shrink", 2], ["flatten"], ["norm"], ["dense", 10]],  # 4 pixels
    "thumb4": [["shrink", 4], ["flatten"], ["norm"], ["dense", 10]],  # 16 pixels
    "thumb7": [["shrink", 7], ["flatten"], ["norm"], ["dense", 10]],  # 49 pixels
    "thumb14": [["shrink", 14], ["flatten"], ["norm"], ["dense", 10]],  # 196 pixels
    "linear": [["flatten"], ["dense", 10]],  # all 784 pixels, one weight each per digit
    "squeeze2": [["flatten"], ["dense", 2], ["dense", 32], ["relu"], ["dense", 10]],  # every picture squeezed into 2 numbers
    "mlp4": [["flatten"], ["dense", 4], ["relu"], ["dense", 10]],
    "mlp8": [["flatten"], ["dense", 8], ["relu"], ["dense", 10]],
    "mlp16": [["flatten"], ["dense", 16], ["relu"], ["dense", 10]],
    "mlp32": [["flatten"], ["dense", 32], ["relu"], ["dense", 10]],
    "mlp128": [["flatten"], ["dense", 128], ["relu"], ["dense", 10]],
    "cnn_gap": [["conv", 4], ["relu"], ["maxpool"], ["conv", 8], ["relu"], ["maxpool"], ["conv", 16], ["relu"], ["gap"], ["dense", 10]],
    "cnn_4k": [["conv", 4], ["relu"], ["maxpool"], ["conv", 8], ["relu"], ["maxpool"], ["flatten"], ["dense", 10]],
    "cnn_9k": [["conv", 8], ["relu"], ["maxpool"], ["conv", 16], ["relu"], ["maxpool"], ["flatten"], ["dense", 10]],
    "cnn_100k": [["conv", 16], ["relu"], ["maxpool"], ["conv", 32], ["relu"], ["maxpool"], ["flatten"], ["dense", 64], ["relu"], ["dense", 10]],
}


def forward_np(model, x):
    """The reference network, the exact computation a web page does. model: the dict in model.json. x: (B, 28, 28) in [0, 1]. Returns logits (B, 10); softmax gives the probabilities."""
    h = np.asarray(x, np.float32).reshape(-1, 28, 28, 1)
    for L in model["layers"]:
        t = L["type"]
        if t == "shrink":  # average k x k blocks into an n x n thumbnail
            B, H, W, C = h.shape
            h = h.reshape(B, L["n"], H // L["n"], L["n"], W // L["n"], C).mean((2, 4))
        elif t == "flatten":  # row by row, channels innermost
            h = h.reshape(len(h), -1)
        elif t == "norm":
            h = (h - np.array(L["mean"], np.float32)) / np.array(L["std"], np.float32)
        elif t == "dense":  # w: [inputs][outputs]
            h = h @ np.array(L["w"], np.float32) + np.array(L["b"], np.float32)
        elif t == "relu":
            h = np.maximum(h, 0)
        elif t == "conv":  # 3x3, zero padding, w: [dy][dx][in][out]
            w, B, H, W, _ = np.array(L["w"], np.float32), *h.shape
            hp = np.pad(h, ((0, 0), (1, 1), (1, 1), (0, 0)))
            h = sum(hp[:, i:i + H, j:j + W] @ w[i, j] for i in range(3) for j in range(3)) + np.array(L["b"], np.float32)
        elif t == "maxpool":  # 2x2, an odd last row/column is dropped
            B, H, W, C = h.shape
            h = h[:, :H // 2 * 2, :W // 2 * 2].reshape(B, H // 2, 2, W // 2, 2, C).max((2, 4))
        elif t == "gap":  # mean over the whole picture, per channel
            h = h.mean((1, 2))
    return h


def text(pixels):
    """A digit as 28 lines of characters, for language models."""
    return "\n".join("".join(" .:-=+*#%@"[v * 10 // 256] for v in pixels[r * 28:(r + 1) * 28].tolist()) for r in range(28))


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


def png(path, rgb):
    """A minimal PNG writer, so nothing beyond numpy is needed. rgb: uint8 (H, W, 3)."""
    H, W, _ = rgb.shape
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    raw = b"".join(b"\0" + row.tobytes() for row in rgb)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


# The ladder, smallest first, one after the other on one GPU. minutes is a cap on training wall clock; most rungs reach their last step long before it.
PLAN = [dict(name=a, arch=a, epochs=20, minutes=1.5) for a in ("ink", "thumb2", "thumb4", "thumb7", "thumb14", "linear")] + \
       [dict(name=a, arch=a, epochs=30, minutes=2) for a in ("squeeze2", "mlp4", "mlp8", "mlp16", "mlp32", "mlp128", "cnn_gap", "cnn_4k", "cnn_9k")] + \
       [dict(name="cnn_100k", arch="cnn_100k", epochs=30, shift=2, lr=[2e-3, 2e-5], minutes=5)]

if __name__ == "__main__" and len(sys.argv) == 1:
    codes = [subprocess.run([sys.executable, __file__, json.dumps(c)]).returncode for c in PLAN]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp

cfg = dict(name="run", arch="linear", data="mnist", epochs=20, batch=128, lr=(3e-3, 3e-5), shift=0, seed=0, minutes=2, every=100, dtype=None, selftest="own") | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
ND = jax.local_device_count()
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
EVAL = 500  # pictures per evaluation batch


def tup(layers):
    return tuple(tuple(L) for L in layers)


# ---------- the network ----------
def init(key, layers):
    """Weights for every layer that has some. Biases start at zero."""
    p, shape, ks = {}, (28, 28, 1), iter(jax.random.split(key, len(layers)))
    last = max(i for i, L in enumerate(layers) if L[0] == "dense")
    for i, L in enumerate(layers):
        k = next(ks)
        if L[0] == "shrink":
            shape = (L[1], L[1], shape[2])
        elif L[0] == "flatten":
            shape = (int(np.prod(shape)),)
        elif L[0] == "dense":
            p[f"L{i:02d}"] = (jax.random.normal(k, (shape[-1], L[1])) * ((1 if i == last else 2) / shape[-1]) ** 0.5, jnp.zeros(L[1]))
            shape = (L[1],)
        elif L[0] == "conv":
            p[f"L{i:02d}"] = (jax.random.normal(k, (3, 3, shape[-1], L[1])) * (2 / (9 * shape[-1])) ** 0.5, jnp.zeros(L[1]))
            shape = shape[:2] + (L[1],)
        elif L[0] == "maxpool":
            shape = (shape[0] // 2, shape[1] // 2, shape[2])
        elif L[0] == "gap":
            shape = (shape[-1],)
    return p


def net(p, c, x, layers, upto=None, dt=None):
    """x: (B, 28, 28, 1). c holds the constants of the norm layers. Returns the output of layer `upto` (default: the logits, float32)."""
    dt = dt or DTYPE
    h = x.astype(dt)
    for i, L in enumerate(layers[:upto]):
        k, t = f"L{i:02d}", L[0]
        if t == "shrink":
            B, H, W, C = h.shape
            h = h.reshape(B, L[1], H // L[1], L[1], W // L[1], C).mean((2, 4))
        elif t == "flatten":
            h = h.reshape(h.shape[0], -1)
        elif t == "norm":
            h = (h - c[k][0].astype(dt)) / c[k][1].astype(dt)
        elif t == "dense":
            h = h @ p[k][0].astype(dt) + p[k][1].astype(dt)
        elif t == "relu":
            h = jax.nn.relu(h)
        elif t == "conv":
            h = jax.lax.conv_general_dilated(h, p[k][0].astype(dt), (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[k][1].astype(dt)
        elif t == "maxpool":
            B, H, W, C = h.shape  # 2x2 windows, odd edge dropped; reshape + max so that every JAX version can differentiate it
            h = h[:, : H // 2 * 2, : W // 2 * 2].reshape(B, H // 2, 2, W // 2, 2, C).max((2, 4))
        elif t == "gap":
            h = h.mean((1, 2))
    return h.astype(jnp.float32)


def consts(p, layers, x):
    """Mean and spread of what enters each norm layer, measured once on training pictures and then frozen."""
    c = {}
    for i, L in enumerate(layers):
        if L[0] == "norm":
            h = net(p, c, x, layers, upto=i, dt=jnp.float32)
            c[f"L{i:02d}"] = (h.mean(0), jnp.sqrt(h.var(0) + 0.05 ** 2))
    return c


def sig(a, s=6):
    a = np.asarray(a, np.float32)
    return np.array([float(f"{v:.{s}g}") for v in a.ravel()]).reshape(a.shape).tolist()


def export(p, c, layers, extra):
    """The network as plain JSON for the browser: forward_np(model, x) runs it."""
    out = []
    for i, L in enumerate(layers):
        k, d = f"L{i:02d}", {"type": L[0]}
        if L[0] == "shrink":
            d["n"] = L[1]
        elif L[0] == "norm":
            d["mean"], d["std"] = sig(c[k][0]), sig(c[k][1])
        elif L[0] in ("dense", "conv"):
            d["w"], d["b"] = sig(p[k][0]), sig(p[k][1])
        out.append(d)
    return dict(input="28x28 grey pixels in [0, 1], row by row, white ink on black (MNIST)", output="10 logits, softmax gives the probability of each digit 0-9", layers=out) | extra


def first_weights(p, c, layers):
    """What the first layer with weights looks at: one small picture per unit, in input-pixel units (norm folded in). Returns (units, H, W)."""
    shape = (28, 28)
    std = None
    for i, L in enumerate(layers):
        k = f"L{i:02d}"
        if L[0] == "shrink":
            shape = (L[1], L[1])
        elif L[0] == "norm":
            std = np.asarray(c[k][1])
        elif L[0] == "dense":
            w = np.asarray(p[k][0], np.float32)
            w = w / std[:, None] if std is not None else w
            return w.T.reshape(-1, *shape)
        elif L[0] == "conv":
            return np.asarray(p[k][0], np.float32)[:, :, 0].transpose(2, 0, 1)


def weight_png(path, tiles):
    """Red = this pixel's ink pushes the unit up, blue = down. Each tile scaled by its own largest weight."""
    n, h, w = tiles.shape
    z = max(1, 56 // max(h, w))
    cols = min(n, 10 if n <= 10 else 16)
    rows = -(-n // cols)
    img = np.full((rows * (h * z + 4) + 4, cols * (w * z + 4) + 4, 3), 40, np.uint8)
    for i, t in enumerate(tiles):
        t = t / (np.abs(t).max() + 1e-12)
        rgb = np.stack([1 + np.minimum(t, 0), 1 - np.abs(t), 1 - np.maximum(t, 0)], -1) * 255
        r, q = divmod(i, cols)
        img[4 + r * (h * z + 4):4 + r * (h * z + 4) + h * z, 4 + q * (w * z + 4):4 + q * (w * z + 4) + w * z] = np.kron(rgb, np.ones((z, z, 1))).astype(np.uint8)
    png(path, img)


def selftest(archs, x):
    """The JSON network, run by the reference numpy code, must give the same logits as the JAX network."""
    for a in archs:
        L = tup(ARCHS[a])
        p = init(jax.random.PRNGKey(1), L)
        c = consts(p, L, jnp.asarray(x[:512].reshape(-1, 28, 28, 1), jnp.float32) / 255)
        m = json.loads(json.dumps(export(p, c, L, {})))
        xs = x[:16].reshape(-1, 28, 28).astype(np.float32) / 255
        with jax.default_matmul_precision("highest"):  # GPUs multiply float32 in TF32 by default
            fast = np.asarray(net(p, c, jnp.asarray(xs[..., None]), L, dt=jnp.float32))
        ref = forward_np(m, xs)
        err = np.abs(ref - fast).max() / (1 + np.abs(ref).max())
        assert ref.shape == (16, 10) and err < 1e-4, (a, ref.shape, err)
    print("self test passed", ", ".join(archs), flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, flush=True)
    if cfg["data"] == "mnist":
        xtr, ytr, xte, yte = mnist()
    else:
        (xtr, ytr), (xte, yte) = blobs(2000, 1), blobs(500, 2)
    selftest(list(ARCHS) if cfg["selftest"] == "all" else [cfg["arch"]], xtr)
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    LAYERS = tup(ARCHS[cfg["arch"]])
    p = init(jax.random.PRNGKey(cfg["seed"]), LAYERS)
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, flush=True)
    img = lambda a: jnp.asarray(a.reshape(-1, 28, 28, 1), DTYPE) / 255
    XTR, YTR, XTE, YTE = img(xtr), jnp.asarray(ytr, jnp.int32), img(xte), jnp.asarray(yte, jnp.int32)
    sub = np.random.default_rng(0).permutation(len(xtr))[:len(xtr) // EVAL * EVAL][:10000]  # the training pictures it is examined on
    XSUB = XTR[sub]
    c = consts(p, LAYERS, XSUB.astype(jnp.float32))
    N, B = len(xtr), cfg["batch"]
    TOTAL = max(1, round(cfg["epochs"] * N / (B * ND)))
    S = cfg["shift"]

    # the 100 fixed test digits every model (and every language model) is shown: 10 of each, in order 0..9
    rng = np.random.default_rng(0)
    fixed = np.concatenate([np.sort(rng.choice(np.where(yte == d)[0], 10, replace=False)) for d in range(10)])
    (out / "fixed100.json").write_text(json.dumps(dict(idx=fixed.tolist(), label=yte[fixed].tolist(), pixels=[bytes(xte[i]).hex() for i in fixed], text=[text(xte[i]) for i in fixed])))

    def loss(p, x, y):
        logits = net(p, c, x, LAYERS)
        l = -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1).mean()
        return UP * l, (l, (logits.argmax(1) == y).mean())

    def train(p, opt, key, X, Y, n, s0):
        """n steps of Adam on random batches, starting at global step s0."""
        def body(i, carry):
            p, (m, v, t), key, sl, sa = carry
            key, kb, ks = jax.random.split(key, 3)
            idx = jax.random.randint(kb, (B,), 0, N)
            x, y = X[idx], Y[idx]
            if S:  # move each picture by up to S pixels
                xp = jnp.pad(x, ((0, 0), (S, S), (S, S), (0, 0)))
                o = jax.random.randint(ks, (B, 2), 0, 2 * S + 1)
                x = jax.vmap(lambda a, o: jax.lax.dynamic_slice(a, (o[0], o[1], 0), (28, 28, 1)))(xp, o)
            g, (l, acc) = jax.grad(loss, has_aux=True)(p, x, y)
            g = jax.tree.map(lambda x: x / UP, jax.lax.pmean(g, "d"))
            ok = jnp.isfinite(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
            lr = cfg["lr"][0] * (cfg["lr"][1] / cfg["lr"][0]) ** ((s0 + i) / TOTAL)
            t1 = t + 1
            m1 = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
            v1 = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
            p1 = jax.tree.map(lambda p, m, v: p - lr * (m / (1 - 0.9 ** t1)) / (jnp.sqrt(v / (1 - 0.999 ** t1)) + 1e-8), p, m1, v1)
            keep = lambda a, b: jax.tree.map(lambda a, b: jnp.where(ok, a, b), a, b)
            return keep(p1, p), keep((m1, v1, t1), (m, v, t)), key, sl + l, sa + acc

        p, opt, key, sl, sa = jax.lax.fori_loop(0, n, body, (p, opt, key, jnp.float32(0), jnp.float32(0)))
        return p, opt, key, jax.lax.pmean(jnp.stack([sl, sa]) / jnp.maximum(n, 1), "d")

    @jax.jit
    def logits_of(p, X):
        return jax.lax.map(lambda x: net(p, c, x, LAYERS), X.reshape((-1, EVAL) + X.shape[1:])).reshape(-1, 10)

    EMBED = next((i + 1 for i, L in enumerate(LAYERS) if L[0] == "dense" and L[1] == 2), None)  # squeeze2: where every picture is 2 numbers
    embed_of = jax.jit(lambda p, x: net(p, c, x, LAYERS, upto=EMBED))
    ne = min(2000, len(xte))

    def exam(p, X, y):
        l = np.asarray(logits_of(p, X))
        lp = l - l.max(1, keepdims=True)
        lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
        return l, float((l.argmax(1) == y).mean()), float(-lp[np.arange(len(y)), y].mean())

    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    P, OPT = rep(p), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    DX, DY = rep(XTR), rep(YTR)
    go = jax.pmap(train, axis_name="d")
    for _ in range(2):  # compile outside the clock; zero steps change nothing, the second call sees inputs laid out as the outputs are
        P, OPT, KEY, _ = go(P, OPT, KEY, DX, DY, rep(jnp.int32(0)), rep(jnp.int32(0)))
    jax.block_until_ready(P)
    marks = sorted({0, TOTAL} | {m * 10 ** e for e in range(9) for m in (1, 2, 3, 5) if m * 10 ** e < TOTAL})
    stops = sorted(set(marks) | set(range(0, TOTAL, cfg["every"])))
    W0 = next((f"L{i:02d}" for i, L in enumerate(LAYERS) if L[0] in ("dense", "conv")))
    small = p[W0][0].size <= 10000
    log, curve, clock, step = [], [], 0.0, 0
    head = dict(cfg=cfg, parameters=size, arch=[list(L) for L in LAYERS], steps=TOTAL, batch=B * ND, train_size=N, test_size=len(xte), fixed_idx=fixed.tolist(), fixed_label=yte[fixed].tolist())
    if EMBED:
        head["embed_labels"] = yte[:ne].tolist()
    if small:
        head["w0_shape"] = list(p[W0][0].shape)
    while True:
        q = jax.tree.map(lambda x: x[0], P)
        if step in marks or step >= TOTAL or clock >= cfg["minutes"] * 60:
            t = time.time()
            lte, acc, lo = exam(q, XTE, yte)
            _, tacc, tlo = exam(q, XSUB, ytr[sub])
            pr = np.exp(lte[fixed] - lte[fixed].max(1, keepdims=True))
            pr = pr / pr.sum(1, keepdims=True)
            row = dict(step=step, seconds=round(clock, 2), epoch=round(step * B * ND / N, 3), test_acc=acc, test_loss=lo, train_acc=tacc, train_loss=tlo,
                       fixed_pred=pr.argmax(1).tolist(), fixed_prob=np.round(pr * 1000).astype(int).tolist(), fixed_right=int((pr.argmax(1) == yte[fixed]).sum()))
            if small:
                row["w0"] = sig(q[W0][0], 4)
            if EMBED:
                row["embed"] = np.round(np.asarray(embed_of(q, XTE[:ne])), 3).tolist()
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{step:07d}.pkl", "wb"))
            log.append(row)
            (out / "log.json").write_text(json.dumps(head | dict(log=log, curve=curve)))
            print(cfg["name"], f"step {step:6d} epoch {row['epoch']:6.2f} {clock:6.1f}s | test {acc:.4f} loss {lo:.3f} | train {tacc:.4f} | fixed100 {row['fixed_right']} right | exam {time.time() - t:.1f}s", flush=True)
            if step >= TOTAL or clock >= cfg["minutes"] * 60:
                break
        n = min(s for s in stops + [TOTAL] if s > step) - step
        t = time.time()
        P, OPT, KEY, st = go(P, OPT, KEY, DX, DY, rep(jnp.int32(n)), rep(jnp.int32(step)))
        st = np.asarray(st[0])
        clock += time.time() - t
        step += n
        curve.append([step, round(clock, 3), round(float(st[0]), 4), round(float(st[1]), 4), round(exam(jax.tree.map(lambda x: x[0], P), XTE, yte)[1], 4)])

    # the final exam
    pr = np.exp(lte - lte.max(1, keepdims=True))
    pr = pr / pr.sum(1, keepdims=True)
    pred = pr.argmax(1)
    conf = np.zeros((10, 10), int)
    np.add.at(conf, (yte, pred), 1)
    ptrue = pr[np.arange(len(yte)), yte]
    wrong = np.where(pred != yte)[0]
    hard = wrong[np.argsort(ptrue[wrong])][:20]
    tiles = first_weights(q, c, LAYERS)
    final = dict(test_acc=acc, test_loss=lo, train_acc=tacc, wrong=int(len(wrong)), confusion=conf.tolist(), per_class=(np.diag(conf) / conf.sum(1).clip(1)).round(4).tolist(),
                 hardest=[dict(idx=int(i), label=int(yte[i]), pred=int(pred[i]), p_true=int(round(ptrue[i] * 1000)), p_pred=int(round(pr[i, pred[i]] * 1000)), top3=np.argsort(-pr[i])[:3].tolist(),
                               pixels=bytes(xte[i]).hex(), text=text(xte[i])) for i in hard])
    if tiles.size <= 10000:
        final["weight_images"] = dict(shape=list(tiles.shape), tiles=sig(tiles, 4))
    weight_png(out / "weights.png", tiles)
    np.savez_compressed(out / "final.npz", label=yte.astype(np.uint8), pred=pred.astype(np.uint8), prob=np.round(pr * 1000).astype(np.uint16))
    (out / "model.json").write_text(json.dumps(export(q, c, LAYERS, dict(name=cfg["name"], parameters=size, test_acc=acc))))
    (out / "log.json").write_text(json.dumps(head | dict(log=log, curve=curve, final=final)))
    print("done", cfg["name"], f"parameters {size} test accuracy {acc:.4f} wrong {len(wrong)}", f"{step / max(clock, 1e-9):.0f} steps/s", flush=True)
