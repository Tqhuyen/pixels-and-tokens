"""A tiny network learns Flappy Bird from a 32x24 picture, starting from random numbers. PPO in plain JAX.

`python flappy.py '{"name": "main", ...}'` trains one run on the visible device(s). Without arguments it runs every entry of PLAN, one after the other.
All physics are whole numbers (heights in 1/16 of a pixel), so the fast JAX game and the reference game below agree exactly, tick by tick.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

W, H, FIX = 32, 24, 16                       # picture size; heights are counted in 1/16 of a pixel
BX = 8                                       # the column the bird lives in
G, FLAP, VMAX = 2, -12, 24                   # gravity per tick, speed right after a flap, fastest fall (1/16 pixel per tick)
PW, GAP, SPACE, NP, FIRST = 3, 7, 14, 3, 20  # pipe width, gap height, columns between pipes, pipes alive at once, column of the first pipe
LO, HI, JUMP = 2, H - GAP - 2, 5             # top row of a gap lies in LO..HI and moves at most JUMP rows from one pipe to the next
START, CAP = 11 * FIX, 50                    # the bird starts at row 11; passing CAP pipes wins the game
NAMES = ["WAIT", "FLAP"]
WHY = ["playing", "ceiling", "floor", "pipe_top", "pipe_bottom", "win"]
OUT = Path(os.environ.get("OUT", "/content/out"))


class Game:
    """The reference rules, also used for the seeded games and the language models.
    Each tick the bird flaps (its speed becomes FLAP) or falls faster (speed + G, at most VMAX), moves, then every pipe moves one column left.
    The bird is one pixel wide at column BX and one pixel tall at height y, so it covers rows y // 16 to (y + 15) // 16.
    It dies above the top row, below the bottom row, or touching a pipe; a pipe counts as passed once its right edge is left of the bird."""

    def __init__(self, seed):
        self.seed, self.rng = seed, random.Random(f"flappy/{seed}")
        self.y = self.prev = START
        self.vy = self.score = self.steps = 0
        self.last, self.over = (LO + HI) // 2, None
        self.pipes = [[FIRST + i * SPACE, self._gap()] for i in range(NP)]  # [left column, top row of the gap]

    def _gap(self):
        self.last = min(max(self.last + self.rng.randint(-JUMP, JUMP), LO), HI)
        return self.last

    def step(self, move):
        self.prev, self.steps = self.y, self.steps + 1
        self.vy = FLAP if move == "FLAP" else min(self.vy + G, VMAX)
        self.y += self.vy
        top, bottom = self.y // FIX, (self.y + FIX - 1) // FIX
        for p in self.pipes:
            p[0] -= 1
        if self.y < 0:
            self.over = "ceiling"
        elif bottom >= H:
            self.over = "floor"
        else:
            for x, g in self.pipes:
                if x <= BX < x + PW and (top < g or bottom >= g + GAP):
                    self.over = "pipe_top" if top < g else "pipe_bottom"
        if self.over:
            return 0
        passed = sum(x + PW == BX for x, _ in self.pipes)
        self.score += passed
        for p in self.pipes:
            if p[0] == -PW:
                p[0], p[1] = p[0] + NP * SPACE, self._gap()
        if self.score >= CAP:
            self.over = "win"
        return passed


# Each entry runs one after the other on the same GPU. One L4: 45 minutes of training plus about 10 of compile and exams.
PLAN = [
    dict(name="main", minutes=24),
    dict(name="blind", frames=1, minutes=12),  # one frame only: it sees where the bird is, never how fast it falls
    dict(name="tiny", width=8, depth=2, hidden=32, minutes=9),  # how small can the brain be
]

if __name__ == "__main__" and len(sys.argv) == 1:
    import shutil
    if shutil.which("nvidia-smi") and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    codes = [subprocess.run([sys.executable, __file__, json.dumps(c)]).returncode for c in PLAN]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp
import numpy as np

cfg = dict(name="run", frames=2, pipe=1.0, death=1.0, alive=0.0, minutes=20, width=32, depth=4, pool=2, hidden=128, envs=8192, T=32, minibatches=8, epochs=2, gamma=0.99, lam=0.95,
           lr=(5e-4, 5e-5), ent=(0.02, 0.001), clip=0.2, scale=0.2, seed=0, load=None, dtype=None, bench=0, marks=None, exam=512, swarm=128) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
ND, POOL = jax.local_device_count(), cfg["pool"]
CH = cfg["frames"] + 1  # bird now (and a tick ago), pipes
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
ROW, COL = jnp.arange(H)[:, None], jnp.arange(W)[None, :]
LIMIT = FIRST + CAP * SPACE + 10  # no game can last longer: the CAP-th pipe is passed before this


# ---------- the game, for one bird; vmap makes thousands ----------
class State(NamedTuple):
    y: jnp.ndarray     # height of the bird's top edge, 1/16 pixel
    vy: jnp.ndarray
    prev: jnp.ndarray  # y one tick ago
    px: jnp.ndarray    # (NP,) left column of each pipe
    pg: jnp.ndarray    # (NP,) top row of each gap
    last: jnp.ndarray  # gap of the newest pipe: the next gap is drawn near it
    score: jnp.ndarray
    steps: jnp.ndarray


def reset(d):
    """d: (NP,) whole numbers in -JUMP..JUMP, the moves of the first gaps."""
    g, gaps = jnp.int32((LO + HI) // 2), []
    for i in range(NP):
        g = jnp.clip(g + d[i], LO, HI)
        gaps.append(g)
    i = lambda v: jnp.array(v, jnp.int32)
    return State(i(START), i(0), i(START), FIRST + SPACE * jnp.arange(NP, dtype=jnp.int32), jnp.stack(gaps).astype(jnp.int32), g.astype(jnp.int32), i(0), i(0))


def step(s, a, d):
    """a: 1 = flap. d: move of the gap of a pipe that comes back on the right this tick."""
    vy = jnp.where(a == 1, FLAP, jnp.minimum(s.vy + G, VMAX))
    y = s.y + vy
    top, bottom = y // FIX, (y + FIX - 1) // FIX
    px = s.px - 1
    inside = (px <= BX) & (BX < px + PW)
    ceiling = y < 0
    floor = ~ceiling & (bottom >= H)
    hit_top = ~ceiling & ~floor & (inside & (top < s.pg)).any()
    hit_bottom = ~ceiling & ~floor & ~hit_top & (inside & (bottom >= s.pg + GAP)).any()
    dead = ceiling | floor | hit_top | hit_bottom
    passed = jnp.where(dead, 0, (px + PW == BX).sum())
    score = s.score + passed
    win = ~dead & (score >= CAP)
    off = px == -PW
    new = jnp.clip(s.last + d, LO, HI)
    px, pg, last = jnp.where(off, px + NP * SPACE, px), jnp.where(off, new, s.pg), jnp.where(off.any(), new, s.last)
    reward = cfg["pipe"] * passed - cfg["death"] * dead + cfg["alive"] * ~dead
    why = jnp.select([ceiling, floor, hit_top, hit_bottom, win], [1, 2, 3, 4, 5], 0)  # 0 = still flying
    return State(y, vy, s.y, px, pg, last, score, s.steps + 1), reward, why


def bird(y):
    """The bird is drawn smoothly: a bird between two rows lights both, in proportion."""
    r, f = y // FIX, (y % FIX) / FIX
    return (COL == BX) * ((ROW == r) * (1 - f) + (ROW == r + 1) * f)


def picture(s):
    """What the network sees: 24x32 pixels. The bird now, the bird one tick ago (unless frames == 1), the pipes."""
    pipes = ((COL >= s.px[:, None, None]) & (COL < s.px[:, None, None] + PW) & ((ROW < s.pg[:, None, None]) | (ROW >= s.pg[:, None, None] + GAP))).any(0)
    return jnp.stack([bird(s.y)] + ([bird(s.prev)] if cfg["frames"] == 2 else []) + [pipes], -1).astype(DTYPE)


def picture_np(g):
    x = np.zeros((H, W, CH), np.float32)
    for k, y in enumerate([g.y, g.prev][:cfg["frames"]]):
        r, f = divmod(y, FIX)
        x[r, BX, k] += 1 - f / FIX
        if f:
            x[r + 1, BX, k] += f / FIX
    for px, gp in g.pipes:
        for c in range(max(px, 0), min(px + PW, W)):
            x[:gp, c, -1] = 1
            x[gp + GAP:, c, -1] = 1
    return x


# ---------- the network ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * CH, w), 9 * CH, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, 1.0) for i in range(1, cfg["depth"])}
    cells, h = (H // POOL) * (W // POOL), cfg["hidden"]
    return p | {"mix": layer((w, 8), w, 2 ** 0.5), "d": layer((cells * 8, h), cells * 8, 2 ** 0.5), "pi": layer((h, 2), h, 0.01), "v": layer((h, 1), h, 1.0)}


def dense(x, wb):
    return x @ wb[0].astype(DTYPE) + wb[1].astype(DTYPE)


def local(x, wb):
    return jax.lax.conv_general_dilated(x, wb[0].reshape(3, 3, x.shape[-1], -1).astype(DTYPE), (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + wb[1].astype(DTYPE)


def net(p, x):
    x = jax.nn.relu(local(x, p["c0"]))
    if POOL > 1:  # keep the strongest of each POOLxPOOL block: the later layers work on a smaller picture
        x = x.reshape(x.shape[0], H // POOL, POOL, W // POOL, POOL, -1).max((2, 4))
    for i in range(1, cfg["depth"]):
        x = x + jax.nn.relu(local(x, p[f"c{i}"]))
    x = jax.nn.relu(dense(x, p["mix"])).reshape(x.shape[0], -1)
    x = jax.nn.relu(dense(x, p["d"]))
    return dense(x, p["pi"]).astype(jnp.float32), dense(x, p["v"])[:, 0].astype(jnp.float32)


# ---------- learning: play, look at what went better or worse than expected, adjust ----------
def deltas(k, shape):
    return jax.random.randint(k, shape, -JUMP, JUMP + 1)


def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        ka, kd, kr = jax.random.split(k, 3)
        logits, v = net(p, jax.vmap(picture)(s))
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        n, r, why = jax.vmap(step)(s, a, deltas(kd, (N,)))
        done = why > 0
        fresh = jax.vmap(reset)(deltas(kr, (N, NP)))
        nxt = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), fresh, n)
        return nxt, (s, a.astype(jnp.uint8), lp, v, r * cfg["scale"], done, why.astype(jnp.uint8), n.score, n.steps)

    states, (S, A, LP, V, R, D, WHY, SC, ST) = jax.lax.scan(play, states, jax.random.split(k, T))
    last = net(p, jax.vmap(picture)(states))[1]

    def back(c, x):
        adv, nv = c
        r, d, v = x
        delta = r + cfg["gamma"] * nv * (1 - d) - v
        adv = delta + cfg["gamma"] * cfg["lam"] * (1 - d) * adv
        return (adv, v), adv

    _, ADV = jax.lax.scan(back, (jnp.zeros(N), last), (R, D.astype(jnp.float32), V), reverse=True)
    RET = ADV + V

    def loss(p, b):
        s, a, lp0, adv, ret, v0 = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        logits, v = net(p, jax.vmap(picture)(s))
        l = jax.nn.log_softmax(logits)
        lp = jnp.take_along_axis(l, a[:, None].astype(jnp.int32), 1)[:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = jnp.exp(lp - lp0)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv).mean()
        vc = v0 + jnp.clip(v - v0, -cfg["clip"], cfg["clip"])
        vl = 0.5 * jnp.maximum((v - ret) ** 2, (vc - ret) ** 2).mean()
        return UP * (pg + 0.5 * vl + ent * (jnp.exp(l) * l).sum(-1).mean())

    def update(carry, idx):
        p, (m, n, t) = carry
        g = jax.grad(loss)(p, jax.tree.map(lambda x: x[:, idx], (S, A, LP, ADV, RET, V)))
        g = jax.tree.map(lambda x: x / UP, jax.lax.pmean(g, "d"))
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 0.5 / (norm + 1e-8)), g)
        t = t + 1
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        n = jax.tree.map(lambda n, g: 0.999 * n + 0.001 * g * g, n, g)
        p = jax.tree.map(lambda p, m, n: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(n / (1 - 0.999 ** t)) + 1e-5), p, m, n)
        return (p, (m, n, t)), None

    key, k = jax.random.split(key)
    idx = jnp.concatenate([jax.random.permutation(q, N).reshape(cfg["minibatches"], -1) for q in jax.random.split(k, cfg["epochs"])])
    (p, opt), _ = jax.lax.scan(update, (p, opt), idx)
    stats = jax.lax.psum(jnp.stack([D.sum(), (SC * D).sum(), (ST * D).sum(), A.astype(jnp.int32).sum()] + [(WHY == i).sum() for i in range(1, 6)]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, key, n, greedy):
    """n fresh games, each played to its end. Returns why, pipes, ticks and flaps for every game."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(deltas(k0, (n, NP)))
    z = jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, flaps, key, t = c
        key, ka, kd = jax.random.split(key, 3)
        logits, _ = net(p, jax.vmap(picture)(s))
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w = jax.vmap(step)(s, a, deltas(kd, (n,)))
        live = why == 0
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        return s, jnp.where(live, w, why), flaps + live * a, key, t + 1

    s, why, flaps, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[4] < LIMIT), body, (s, z, z, key, 0))
    return why, s.score, s.steps, flaps


@jax.jit
def swarm(p, key):
    """cfg['swarm'] birds of the kind it trains on, 300 ticks, a fresh game whenever one ends: every state, for the crowd shots."""
    n = cfg["swarm"]
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(deltas(k0, (n, NP)))

    def f(s, k):
        ka, kd, kr = jax.random.split(k, 3)
        a = jax.random.categorical(ka, net(p, jax.vmap(picture)(s))[0])
        nx, _, why = jax.vmap(step)(s, a, deltas(kd, (n,)))
        done = why > 0
        nx = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), jax.vmap(reset)(deltas(kr, (n, NP))), nx)
        return nx, (s.y.astype(jnp.int16), s.px.astype(jnp.int8), s.pg.astype(jnp.int8), s.score.astype(jnp.int16), a.astype(jnp.uint8), why.astype(jnp.uint8))

    return jax.lax.scan(f, s, jax.random.split(key, 300))[1]


net_jit = jax.jit(net)


def official(p, seeds, greedy=True):
    """The seeded games every player gets, on the reference rules. Only the moves are stored: the seed gives the rest.
    conf: per tick, how sure the network was of the move it made, 0-9 (tenths)."""
    gs, mv, cf = [Game(s) for s in seeds], [[] for _ in seeds], [[] for _ in seeds]
    rng = np.random.default_rng(0)
    while any(g.over is None for g in gs):
        x = np.stack([picture_np(g) if g.over is None else np.zeros((H, W, CH), np.float32) for g in gs])
        l = np.asarray(net_jit(p, jnp.asarray(x, DTYPE))[0], np.float64)
        a = l.argmax(1) if greedy else (l + rng.gumbel(size=l.shape)).argmax(1)
        pr = np.exp(l - l.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        for i, g in enumerate(gs):
            if g.over is None:
                g.step(NAMES[a[i]])
                mv[i].append(NAMES[a[i]][0])
                cf[i].append(str(min(9, int(pr[i, a[i]] * 10))))
    return [dict(seed=g.seed, score=g.score, over=g.over, steps=g.steps, moves="".join(m), conf="".join(c)) for g, m, c in zip(gs, mv, cf)]


def selftest():
    """The fast game and the reference game must agree tick by tick, on 64 games at once."""
    rng, js = random.Random(1), jax.jit(jax.vmap(step))
    gs = [Game(seed) for seed in range(64)]
    stack = lambda f: jnp.array([f(g) for g in gs], jnp.int32)
    s = State(stack(lambda g: g.y), stack(lambda g: g.vy), stack(lambda g: g.prev), stack(lambda g: [p[0] for p in g.pipes]), stack(lambda g: [p[1] for p in g.pipes]),
              stack(lambda g: g.last), stack(lambda g: 0), stack(lambda g: 0))
    js_picture = jax.jit(jax.vmap(picture))
    for _ in range(LIMIT):
        if all(g.over for g in gs):
            break
        acts, d = [], []
        for i, g in enumerate(gs):
            nxt = min((p for p in g.pipes if p[0] + PW > BX), key=lambda p: p[0])
            aim = nxt[1] * FIX + (GAP * FIX) // 2 + (i % 5 - 2) * 12  # some birds aim off the middle of the gap, to hit pipes
            flap = g.y > aim and g.vy >= 0 if i % 4 else rng.random() < 0.15
            a = int(flap) if rng.random() > 0.03 else rng.randrange(2)
            before = g.last
            if g.over is None:
                g.step(NAMES[a])
            acts.append(a)
            d.append(g.last - before)
        old = [g.over for g in gs]
        s, _, why = js(s, jnp.array(acts), jnp.array(d))
        y, vy, px, pg, sc, why = map(np.asarray, (s.y, s.vy, s.px, s.pg, s.score, why))
        pic = np.asarray(js_picture(s), np.float32)
        for i, g in enumerate(gs):
            if g.steps != int(s.steps[i]):
                continue  # this game ended earlier; the fast copy keeps running on its own
            assert WHY[why[i]] == (g.over or "playing"), (g.seed, g.steps, WHY[why[i]], g.over)
            if g.over is None:
                assert (y[i], vy[i], sc[i]) == (g.y, g.vy, g.score) and px[i].tolist() == [p[0] for p in g.pipes] and pg[i].tolist() == [p[1] for p in g.pipes], (g.seed, g.steps)
                assert (pic[i] == picture_np(g)).all(), ("picture", g.seed, g.steps)
        s = s._replace(steps=jnp.array([g.steps if g.over is None else -1 for g in gs], jnp.int32))
    seen = {}
    for g in gs:
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, "longest", max(g.steps for g in gs), "ticks, best", max(g.score for g in gs), "pipes", flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    key = jax.random.PRNGKey(cfg["seed"])
    p = pickle.load(open(OUT / cfg["load"], "rb")) if cfg["load"] else init(key)
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, DTYPE.__name__, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    P, OPT = rep(p), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    ST = jax.pmap(lambda k: jax.vmap(reset)(deltas(k, (cfg["envs"], NP))))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    end = int(cfg["minutes"] * 60)
    marks = sorted(cfg["marks"] or {m for m in {0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300} | set(range(420, end, 120)) if m < end} | {end})
    log, curve, clock, ticks, games, per = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            P, OPT, ST, KEY, x = go(P, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", {k: cfg[k] for k in ("width", "depth", "pool", "envs", "T", "minibatches", "epochs")}, DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k ticks/s", flush=True)
        sys.exit()
    go(P, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], P)
            t = time.time()
            row = dict(seconds=clock, ticks=ticks, games=games)
            for g in (True, False):
                why, sc, stp, fl = map(np.asarray, exam(q, jax.random.PRNGKey(7), cfg["exam"] if marks else 8 * cfg["exam"], g))
                row["greedy" if g else "sampled"] = dict(mean=float(sc.mean()), median=float(np.median(sc)), p10=float(np.percentile(sc, 10)), best=int(sc.max()), ticks=float(stp.mean()),
                                                         flap_share=float(fl.sum() / max(stp.sum(), 1)), why={n: int((why == i).sum()) for i, n in enumerate(WHY) if (why == i).any()},
                                                         pipes=np.bincount(sc, minlength=CAP + 1).tolist())
            row["official"] = official(q, range(20))
            row["official_sampled"] = official(q, range(20), greedy=False)
            row["official_mean"] = float(np.mean([r["score"] for r in row["official"]]))
            tag = f"{int(clock):05d}"
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            if len(log) < 20 or not marks:
                y, px, pg, sc, a, why = map(np.asarray, swarm(q, jax.random.PRNGKey(3)))
                np.savez_compressed(out / f"swarm_{tag}.npz", y=y, px=px, pg=pg, score=sc, action=a, why=why)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            gr = row["greedy"]
            print(cfg["name"], f"{clock:7.0f}s {ticks / 1e6:8.1f}M ticks {games:9d} games | greedy mean {gr['mean']:.2f} best {gr['best']} flap {gr['flap_share']:.2f}", gr["why"],
                  f"| sampled mean {row['sampled']['mean']:.2f} | official {row['official_mean']:.1f}", f"| exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        P, OPT, ST, KEY, s = go(P, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        ticks += per
        games += int(s[0])
        curve.append([round(clock, 2), ticks, games, round(float(s[1] / max(s[0], 1)), 3), round(float(s[2] / max(s[0], 1)), 1), round(float(s[3] / per), 3)] + [int(x) for x in s[4:]])
    print("done", cfg["name"], f"{ticks / clock / 1e3:.0f}k ticks/s", flush=True)
