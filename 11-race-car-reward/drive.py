"""A tiny network learns to drive a top-down race track from pictures, starting from random numbers. PPO in plain JAX.
The car lives on a 32x32 grid of road and grass cells, in whole numbers only (positions in 1/256 cell, heading in 1/64 turns, speed in 1/16 cell per tick),
so the fast JAX game and the reference Python game agree exactly. Leaving the road is a crash and ends the run.
The network sees a 17x17 picture that turns with the car (road, which way the road runs ahead, speed) and picks one of 9 actions: steer left / straight / right x brake / coast / gas.
It trains on 1024 procedurally generated closed tracks; it is examined on 256 tracks it never drove and on 3 fixed showcase tracks.

`python drive.py '{"name": "racer"}'` trains one run on the visible device(s). Without arguments it runs the PLAN, one lane per GPU.
"""
import functools, json, math, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

import numpy as np

G, UNIT, DIRS, VMAX = 32, 256, 64, 8  # grid cells; position units per cell; headings per turn; top speed in 1/16 cell per tick
LAPS, LIMIT, HW = 3, 1500, 1.5  # laps to finish; ticks before the run times out; half width of the road in cells
ACC = (-2, 0, 1)  # brake, coast, gas
ACTIONS = [s + t for s in "LSR" for t in "-0+"]  # action a: steer a // 3 - 1 (L turns the heading down by one 1/64 turn), throttle ACC[a % 3]
OVER = [None, "crash", "finished", "timeout", "stalled"]
COS = [round(256 * math.cos(2 * math.pi * h / DIRS)) for h in range(DIRS)]  # heading 0 points along +x, heading 16 along +y (down the picture)
SIN = [round(256 * math.sin(2 * math.pi * h / DIRS)) for h in range(DIRS)]
VIEW, CAR_ROW, CAR_COL, PIX = 17, 13, 8, 128  # the network's picture: 17x17 pixels of half a cell, the car at row 13, column 8, facing up
OUT = Path(os.environ.get("OUT", "/content/out"))
cfg = dict(name="run", reward="progress", progress=0.1, speed=0.05, crash=1.0, stall=100, tracks=1024, test=256, minutes=20, width=32, depth=3, envs=8192, T=32,
           minibatches=8, epochs=2, gamma=0.99, lam=0.95, lr=(5e-4, 3e-5), ent=(0.02, 0.001), clip=0.2, seed=0, load=None, dtype=None, bench=0, marks=None,
           official=20, swarm=12) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")


# ---------- tracks: a closed curve through control points; road = every cell whose centre is within HW of it ----------
def spline(pts, k=32):
    """A closed Catmull-Rom curve through the control points, k samples per segment."""
    P, t = np.array(pts, float), (np.arange(k) / k)[:, None]
    n = len(P)
    return np.concatenate([0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2 + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3)
                           for p0, p1, p2, p3 in ((P[i - 1], P[i], P[(i + 1) % n], P[(i + 2) % n]) for i in range(n))])


def build(pts, name):
    """Checkpoints about one cell apart along the centre line; each road cell carries the index of its nearest checkpoint (its progress).
    None when the road would leave the grid or come close to itself."""
    loop = spline(pts)
    loop = np.vstack([loop, loop[:1]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))])
    at = lambda u: np.stack([np.interp(u, s, loop[:, 0]), np.interp(u, s, loop[:, 1])], 1)
    L = int(round(s[-1]))
    cp, fine = at(np.arange(L) * s[-1] / L), at(np.arange(0, s[-1], 0.2))
    if fine.min() < HW + 1 or fine.max() > G - HW - 1:
        return None
    i = np.arange(L)
    gap = np.minimum(np.abs(i[:, None] - i), L - np.abs(i[:, None] - i))
    if (np.linalg.norm(cp[:, None] - cp, axis=-1)[gap >= 8] < 2 * HW + 2).any():
        return None
    centre = np.stack(np.meshgrid(np.arange(G) + 0.5, np.arange(G) + 0.5), -1).reshape(-1, 2)  # (x, y) of every cell, row by row
    road = (np.linalg.norm(centre[:, None] - fine, axis=-1).min(1) <= HW).reshape(G, G)
    prog = np.where(road, np.linalg.norm(centre[:, None] - cp, axis=-1).argmin(1).reshape(G, G), -1)
    starts = []
    for k in range(L):
        d = cp[(k + 1) % L] - cp[k - 1]
        x, y = int(round(cp[k, 0] * UNIT)), int(round(cp[k, 1] * UNIT))
        assert road[y >> 8, x >> 8], name
        starts.append([x, y, round(math.atan2(d[1], d[0]) / (2 * math.pi) * DIRS) % DIRS])
    return dict(name=name, L=L, road=["".join("#" if c else "." for c in row) for row in road], prog=prog.tolist(), starts=starts,
                centre=np.round(cp, 3).tolist(), _road=road, _prog=prog)


def random_track(seed):
    """Control points at jittered angles around the middle with random distances; half the tracks run the other way round."""
    rng = random.Random(f"drive/{seed}")
    while True:
        n, pts = rng.randint(6, 12), []
        for i in range(n):
            a, r = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / n, rng.uniform(3.0, 13.5)
            pts.append((G / 2 + r * math.cos(a), G / 2 + r * math.sin(a)))
        if rng.random() < 0.5:
            pts = pts[::-1]
        t = build(pts, f"track {seed}")
        if t:
            return t


SHOWCASE = {  # the three fixed tracks of the film
    "oval": [(8, 8), (16, 6), (24, 8), (27, 16), (24, 24), (16, 26), (8, 24), (5, 16)],
    "kidney": [(6, 7), (16, 5), (26, 7), (27, 17), (23, 26), (16, 19), (9, 26), (5, 17)],
    "hairpins": [(5, 6), (11, 5), (13, 18), (18, 18), (20, 5), (26, 5), (27, 26), (16, 27), (5, 26)],
}


def tracks(cfg):
    """Showcase tracks first, then the exam tracks (test 0 .. test-1, never trained on), then the training tracks. Cached, because the next run needs the same ones."""
    import hashlib, tempfile
    cache = Path(tempfile.gettempdir()) / f"drive_tracks_{cfg['test']}_{cfg['tracks']}_{hashlib.md5(open(__file__, 'rb').read()).hexdigest()[:8]}.pkl"
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    show = [build(p, n) for n, p in SHOWCASE.items()]
    assert all(show), [n for n, t in zip(SHOWCASE, show) if t is None]
    bank = show + [random_track(f"test/{k}") for k in range(cfg["test"])] + [random_track(k) for k in range(cfg["tracks"])]
    pickle.dump(bank, open(cache, "wb"))
    return bank


class Game:
    """The reference rules, also used for the official runs and the language models. Every number is a whole number.
    Each tick: turn (heading += steer, mod 64), change speed (brake -2 / coast 0 / gas +1, kept within 0..8), move (x += speed * COS[heading] >> 4, the same for y with SIN).
    The car is in cell (x >> 8, y >> 8). Off the grid or on grass: crash, the run ends. On road: its progress moves by the change in checkpoint index
    (wrapped into -L/2 .. L/2, so driving backwards counts against it). Finished after LAPS * L checkpoints of progress; timeout after LIMIT ticks;
    stalled after `stall` ticks without beating its best progress (stall 0: never)."""

    def __init__(self, track, start=0, stall=100):
        self.track, self.stall = track, stall
        self.x, self.y, self.h = track["starts"][start]
        self.v = self.t = self.total = self.best = self.idle = 0
        self.prog = track["prog"][self.y >> 8][self.x >> 8]
        self.over, self.laps = None, []  # the tick at which each lap was completed

    def step(self, a):
        """Returns (progress made, crashed)."""
        L = self.track["L"]
        self.h = (self.h + a // 3 - 1) % DIRS
        self.v = min(max(self.v + ACC[a % 3], 0), VMAX)
        self.x += self.v * COS[self.h] >> 4
        self.y += self.v * SIN[self.h] >> 4
        self.t += 1
        cx, cy = self.x >> 8, self.y >> 8
        if not (0 <= cx < G and 0 <= cy < G and self.track["road"][cy][cx] == "#"):
            self.over = "crash"
            return 0, True
        p = self.track["prog"][cy][cx]
        d = (p - self.prog + L // 2) % L - L // 2
        self.prog, self.total = p, self.total + d
        self.idle = 0 if self.total > self.best else self.idle + 1
        self.best = max(self.best, self.total)
        while self.total >= (len(self.laps) + 1) * L and len(self.laps) < LAPS:
            self.laps.append(self.t)
        self.over = "finished" if self.total >= LAPS * L else "timeout" if self.t >= LIMIT else "stalled" if self.stall and self.idle >= self.stall else None
        return d, False

    def text(self):
        """The track as text for a language model: # road, . grass, the car as an arrow pointing where it heads."""
        rows = [list(r) for r in self.track["road"]]
        cx, cy = self.x >> 8, self.y >> 8
        if 0 <= cx < G and 0 <= cy < G:
            rows[cy][cx] = "→↘↓↙←↖↑↗"[round(self.h / 8) % 8]
        return "\n".join("".join(r) for r in rows) + f"\ntick {self.t} speed {self.v} heading {self.h}/64 progress {self.total}/{LAPS * self.track['L']}"


OFF = np.zeros((DIRS, VIEW, VIEW, 2), np.int64)  # where each pixel of the picture lies, relative to the car, for every heading
for h in range(DIRS):
    f, r = (CAR_ROW - np.arange(VIEW))[:, None] * PIX, (np.arange(VIEW) - CAR_COL)[None] * PIX
    OFF[h, ..., 0], OFF[h, ..., 1] = (f * COS[h] - r * SIN[h]) >> 8, (f * SIN[h] + r * COS[h]) >> 8


def picture_np(g):
    """The picture the network sees, from the reference game: road, how far ahead along the track each road pixel lies (-1 .. 1), speed."""
    px, py = g.x + OFF[g.h, ..., 0], g.y + OFF[g.h, ..., 1]
    cx, cy = px >> 8, py >> 8
    inb = (cx >= 0) & (cx < G) & (cy >= 0) & (cy < G)
    cx, cy = np.clip(cx, 0, G - 1), np.clip(cy, 0, G - 1)
    road, prog, L = g.track["_road"][cy, cx] & inb, g.track["_prog"][cy, cx], g.track["L"]
    ahead = np.where(road, np.clip((prog - g.prog + L // 2) % L - L // 2, -8, 8) / 8, 0)
    return np.stack([road, ahead, np.full((VIEW, VIEW), g.v / VMAX)], -1).astype(np.float32)


# Each list runs one entry after the other on the same GPU.
PLAN = [
    [dict(name="racer", minutes=45), dict(name="speed", reward="speed", stall=0, minutes=12)],
]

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

ND = jax.local_device_count()
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
t0 = time.time()
TRACKS = tracks(cfg)
NS, NT = len(SHOWCASE), cfg["test"]
TEST0, TRAIN0 = NS, NS + NT  # where the exam tracks and the training tracks start in the bank
LMAX = max(t["L"] for t in TRACKS)
ROAD = jnp.asarray(np.stack([t["_road"] for t in TRACKS]))
PROG = jnp.asarray(np.stack([t["_prog"] for t in TRACKS]).astype(np.int32))
LEN = jnp.asarray([t["L"] for t in TRACKS], jnp.int32)
START = jnp.asarray(np.stack([np.array(t["starts"] + [t["starts"][0]] * (LMAX - t["L"])) for t in TRACKS]).astype(np.int32))
JCOS, JSIN, JACC, JOFF = jnp.array(COS, jnp.int32), jnp.array(SIN, jnp.int32), jnp.array(ACC, jnp.int32), jnp.asarray(OFF.astype(np.int32))
print("tracks", len(TRACKS), "longest", LMAX, "checkpoints", f"{time.time() - t0:.0f}s", flush=True)


# ---------- the game, for one car; vmap makes thousands ----------
class State(NamedTuple):
    k: jnp.ndarray  # track index in the bank
    x: jnp.ndarray
    y: jnp.ndarray
    h: jnp.ndarray
    v: jnp.ndarray
    prog: jnp.ndarray
    total: jnp.ndarray
    best: jnp.ndarray
    idle: jnp.ndarray
    t: jnp.ndarray


def look(k, cx, cy):
    inb = (cx >= 0) & (cx < G) & (cy >= 0) & (cy < G)
    cx, cy = jnp.clip(cx, 0, G - 1), jnp.clip(cy, 0, G - 1)
    return ROAD[k, cy, cx] & inb, PROG[k, cy, cx]


def wrap(d, L):
    return (d + L // 2) % L - L // 2


def start(k, j):
    x, y, h = START[k, j]
    z = jnp.int32(0)
    return State(k, x, y, h, z, PROG[k, y >> 8, x >> 8], z, z, z, z)


def reset(key):
    """A random training track, from a random checkpoint, standing still."""
    k1, k2 = jax.random.split(key)
    k = jax.random.randint(k1, (), TRAIN0, len(TRACKS))
    return start(k, jax.random.randint(k2, (), 0, LEN[k]))


def step(s, a):
    """Returns the next state, the progress made and why the run ended (0: it goes on; else an index into OVER)."""
    L = LEN[s.k]
    h = (s.h + a // 3 - 1) % DIRS
    v = jnp.clip(s.v + JACC[a % 3], 0, VMAX)
    x, y, t = s.x + jnp.right_shift(v * JCOS[h], 4), s.y + jnp.right_shift(v * JSIN[h], 4), s.t + 1
    on, p = look(s.k, jnp.right_shift(x, 8), jnp.right_shift(y, 8))
    d = jnp.where(on, wrap(p - s.prog, L), 0)
    total = s.total + d
    idle = jnp.where(total > s.best, 0, s.idle + 1)
    over = jnp.where(~on, 1, jnp.where(total >= LAPS * L, 2, jnp.where(t >= LIMIT, 3, jnp.where((cfg["stall"] > 0) & (idle >= cfg["stall"]), 4, 0))))
    return State(s.k, x, y, h, v, jnp.where(on, p, s.prog), total, jnp.maximum(s.best, total), idle, t), d, over


def picture(s):
    off = JOFF[s.h]
    on, p = look(s.k, jnp.right_shift(s.x + off[..., 0], 8), jnp.right_shift(s.y + off[..., 1], 8))
    ahead = jnp.where(on, jnp.clip(wrap(p - s.prog, LEN[s.k]), -8, 8) / 8, 0)
    return jnp.stack([on, ahead, jnp.full((VIEW, VIEW), s.v / VMAX)], -1).astype(DTYPE)


def reward(s, d, over):
    r = cfg["progress"] * d if cfg["reward"] == "progress" else cfg["speed"] * s.v / VMAX  # "speed": paid for going fast, wherever it goes
    return r - cfg["crash"] * (over == 1)


# ---------- the network ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * 3, w), 9 * 3, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, 1.0) for i in range(1, cfg["depth"])}
    return p | {"mix": layer((w, 4), w, 2 ** 0.5), "d": layer((VIEW * VIEW * 4, 128), VIEW * VIEW * 4, 2 ** 0.5), "pi": layer((128, 9), 128, 0.01), "v": layer((128, 1), 128, 1.0)}


def dense(x, wb):
    return x @ wb[0].astype(DTYPE) + wb[1].astype(DTYPE)


def local(x, wb):
    return jax.lax.conv_general_dilated(x, wb[0].reshape(3, 3, x.shape[-1], -1).astype(DTYPE), (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + wb[1].astype(DTYPE)


def net(p, x):
    x = jax.nn.relu(local(x, p["c0"]))
    for i in range(1, cfg["depth"]):
        x = x + jax.nn.relu(local(x, p[f"c{i}"]))
    x = jax.nn.relu(dense(x, p["mix"])).reshape(x.shape[0], -1)
    x = jax.nn.relu(dense(x, p["d"]))
    return dense(x, p["pi"]).astype(jnp.float32), dense(x, p["v"])[:, 0].astype(jnp.float32)


# ---------- learning: drive, look at what went better or worse than expected, adjust ----------
def ppo(p, x, a, lp0, adv, ret, v0, ent):
    logits, v = net(p, x)
    l = jax.nn.log_softmax(logits)
    lp = jnp.take_along_axis(l, a[:, None].astype(jnp.int32), 1)[:, 0]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = jnp.exp(lp - lp0)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv).mean()
    vc = v0 + jnp.clip(v - v0, -cfg["clip"], cfg["clip"])
    vl = 0.5 * jnp.maximum((v - ret) ** 2, (vc - ret) ** 2).mean()
    return pg + 0.5 * vl + ent * (jnp.exp(l) * l).sum(-1).mean()


def gae(R, D, V, last):
    def back(c, x):
        adv, nv = c
        r, d, v = x
        delta = r + cfg["gamma"] * nv * (1 - d) - v
        adv = delta + cfg["gamma"] * cfg["lam"] * (1 - d) * adv
        return (adv, v), adv

    _, adv = jax.lax.scan(back, (jnp.zeros_like(last), last), (R, D, V), reverse=True)
    return adv, adv + V


def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        ka, kr = jax.random.split(k)
        logits, v = net(p, jax.vmap(picture)(s))
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        n, d, over = jax.vmap(step)(s, a)
        r, done = jax.vmap(reward)(n, d, over), over > 0
        fresh = jax.vmap(reset)(jax.random.split(kr, N))
        nxt = jax.tree.map(lambda f, x: jnp.where(done, f, x), fresh, n)
        return nxt, (s, a.astype(jnp.uint8), lp, v, r, done, over, n.total / LEN[n.k])

    states, (S, A, LP, V, R, D, O, PR) = jax.lax.scan(play, states, jax.random.split(k, T))
    last = net(p, jax.vmap(picture)(states))[1]
    ADV, RET = gae(R, D.astype(jnp.float32), V, last)

    def loss(p, b):
        s, a, lp, adv, ret, v = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        return UP * ppo(p, jax.vmap(picture)(s), a, lp, adv, ret, v, ent)

    def update(carry, idx):
        p, (mo, nu, t) = carry
        g = jax.grad(loss)(p, jax.tree.map(lambda x: x[:, idx], (S, A, LP, ADV, RET, V)))
        g = jax.tree.map(lambda x: x / UP, jax.lax.pmean(g, "d"))
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        g, t = jax.tree.map(lambda x: x * jnp.minimum(1.0, 0.5 / (norm + 1e-8)), g), t + 1
        mo = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mo, g)
        nu = jax.tree.map(lambda n, g: 0.999 * n + 0.001 * g * g, nu, g)
        p = jax.tree.map(lambda p, m, n: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(n / (1 - 0.999 ** t)) + 1e-5), p, mo, nu)
        return (p, (mo, nu, t)), None

    key, k = jax.random.split(key)
    idx = jnp.concatenate([jax.random.permutation(q, N).reshape(cfg["minibatches"], -1) for q in jax.random.split(k, cfg["epochs"])])
    (p, opt), _ = jax.lax.scan(update, (p, opt), idx)
    stats = jax.lax.psum(jnp.stack([D.sum(), (O == 1).sum(), (O == 2).sum(), (O == 4).sum(), (PR * D).sum(), (S.v * 1.0).mean() / ND]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, ks, greedy, record, key):
    """One run per track index in ks, from checkpoint 0, to its end. Returns why it ended, progress in laps, ticks, completed laps, best lap ticks (LIMIT if none),
    and with record the car state of every tick (LIMIT + 1, n, 4) as x, y, heading, speed."""
    n = ks.shape[0]
    s = jax.vmap(start)(ks, jnp.zeros_like(ks))
    lane = lambda s: jnp.stack([s.x, s.y, s.h, s.v], -1).astype(jnp.int16)

    def f(c, k):
        s, over, laps, last, lap = c
        logits = net(p, jax.vmap(picture)(s))[0]
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(k, logits)
        nx, _, o = jax.vmap(step)(s, a)
        live = over == 0
        s = jax.tree.map(lambda x, y: jnp.where(live, y, x), s, nx)
        crossed = live & (jnp.minimum(s.total // LEN[s.k], LAPS) > laps)
        lap = jnp.where(crossed, jnp.minimum(lap, s.t - last), lap)
        last, laps = jnp.where(crossed, s.t, last), jnp.where(crossed, laps + 1, laps)
        return (s, jnp.where(live, o, over), laps, last, lap), lane(s) if record else None

    z = jnp.zeros(n, jnp.int32)
    (s, over, laps, _, lap), path = jax.lax.scan(f, (s, z, z, z, z + LIMIT), jax.random.split(key, LIMIT))
    return over, s.total / LEN[s.k], s.t, laps, lap, jnp.concatenate([lane(jax.vmap(start)(ks, jnp.zeros_like(ks)))[None], path]) if record else None


net_jit = jax.jit(net)


def stats(over, prog, ticks, laps, lap):
    over, prog, laps, lap = map(np.asarray, (over, prog, laps, lap))
    fin = over == 2
    return dict(laps=float(laps.mean()), progress=float(prog.mean()), crash=float((over == 1).mean()), finish=float(fin.mean()),
                stalled=float((over == 4).mean()), timeout=float((over == 3).mean()), best_lap=float(lap[laps >= 1].mean()) if (laps >= 1).any() else None)


def official(q, idx):
    """Greedy runs on the reference rules: one per track in idx. Every tick keeps the car state and the value the network saw; showcase runs also keep its action chances."""
    gs = [Game(TRACKS[i], 0, cfg["stall"]) for i in idx]
    acts, n = [[] for _ in gs], len(gs)
    states, value, chance = np.zeros((n, LIMIT + 1, 4), np.int16), np.zeros((n, LIMIT + 1), np.float16), np.zeros((NS, LIMIT, 9), np.float16)
    for j, g in enumerate(gs):
        states[j, :] = g.x, g.y, g.h, g.v
    while any(g.over is None for g in gs):
        live = [j for j, g in enumerate(gs) if g.over is None]
        x = np.stack([picture_np(gs[j]) for j in live])
        logits, v = map(np.asarray, net_jit(q, jnp.asarray(np.concatenate([x, np.repeat(x[:1], n - len(x), 0)]), DTYPE)))
        for i, j in enumerate(live):
            g = gs[j]
            value[j, g.t] = v[i]
            if j < NS and idx[j] < NS:
                e = np.exp(logits[i] - logits[i].max())
                chance[j, g.t] = e / e.sum()
            a = int(np.argmax(logits[i]))
            acts[j].append(str(a))
            g.step(a)
            states[j, g.t:] = g.x, g.y, g.h, g.v
    runs = [dict(track=TRACKS[i]["name"], actions="".join(a), over=g.over, ticks=g.t, progress=round(g.total / g.track["L"], 3), laps=g.laps,
                 best_lap=min(b - a for a, b in zip([0] + g.laps, g.laps)) if g.laps else None) for i, g, a in zip(idx, gs, acts)]
    return runs, dict(states=states, ticks=np.array([g.t for g in gs], np.int16), value=value, chance=chance)


def selftest():
    """The fast game and the reference game must agree tick by tick, picture included. An autopilot steers toward the checkpoints ahead, with random slips,
    so that crashes, laps and finishes happen; the last car never sets off, so that it stalls (or times out when stall is 0)."""
    rng, js, jp = random.Random(1), jax.jit(step), jax.jit(picture)
    seen, runs = {}, list(range(NS)) * 2 + list(range(TEST0, TEST0 + 6)) + list(range(TRAIN0, TRAIN0 + 4))
    for e, i in enumerate(runs + [TEST0]):
        tr, j = TRACKS[i], 0 if e < 2 * NS else rng.randrange(TRACKS[i]["L"])
        g, s = Game(tr, j, cfg["stall"]), start(jnp.int32(i), jnp.int32(j))
        noise, top = ((0.03, 4), (0.3, 3), (0.6, 6))[e % 3] if e < len(runs) else (0, 0)
        while g.over is None:
            tx, ty = tr["centre"][(g.prog + 3) % tr["L"]]
            want = round(math.atan2(ty * UNIT - g.y, tx * UNIT - g.x) / (2 * math.pi) * DIRS)
            turn = (want - g.h + DIRS // 2) % DIRS - DIRS // 2
            a = 3 * (1 + (turn > 0) - (turn < 0)) + (2 if g.v < top else 1 if g.v == top else 0)
            if rng.random() < noise:
                a = rng.randrange(9)
            assert np.array_equal(np.asarray(jp(s)).astype(np.float32), picture_np(g)), (i, g.t)
            d, _ = g.step(a)
            s, jd, jo = js(s, jnp.int32(a))
            got = [int(z) for z in (s.x, s.y, s.h, s.v, s.prog, s.total, s.t)]
            assert got == [g.x, g.y, g.h, g.v, g.prog, g.total, g.t] and int(jd) == d and OVER[int(jo)] == g.over, (i, g.t, got, g.over, int(jo))
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    shown = list(range(NS)) + list(range(TEST0, TEST0 + min(cfg["official"], NT)))  # the official runs: showcase tracks, then exam tracks 0 .. 19
    clean = lambda t: {k: v for k, v in t.items() if not k.startswith("_")}
    (out / "tracks.json").write_text(json.dumps(dict(grid=G, unit=UNIT, dirs=DIRS, vmax=VMAX, laps=LAPS, limit=LIMIT, stall=cfg["stall"], acc=ACC, actions=ACTIONS, cos=COS, sin=SIN,
                                                     view=VIEW, car=[CAR_ROW, CAR_COL], pix=PIX, offsets=OFF.tolist(), tracks=[clean(TRACKS[i]) for i in shown])))
    key = jax.random.PRNGKey(cfg["seed"])
    P = pickle.load(open(OUT / cfg["load"], "rb")) if cfg["load"] else init(jax.random.fold_in(key, 1))
    size = sum(x.size for x in jax.tree.leaves(P))
    print("parameters", size, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, P)
    PP, OPT = rep(P), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    ST = jax.pmap(lambda k: jax.vmap(reset)(jax.random.split(k, cfg["envs"])))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    marks = cfg["marks"] or sorted({0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300} | set(range(420, int(cfg["minutes"] * 60), 120)) | {int(cfg["minutes"] * 60)})
    log, curve, clock, ticks, runs, per = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            PP, OPT, ST, KEY, x = go(PP, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k ticks/s", flush=True)
        sys.exit()
    go(PP, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    TEST, TRAIN, SHOW = jnp.arange(TEST0, TRAIN0), jnp.arange(TRAIN0, TRAIN0 + min(NT, cfg["tracks"])), jnp.repeat(jnp.arange(NS), cfg["swarm"])
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], PP)
            t = time.time()
            row = dict(seconds=clock, ticks=ticks, runs=runs)
            row["test"] = stats(*exam(q, TEST, True, False, jax.random.PRNGKey(7))[:5])  # new tracks, greedy
            row["test_sampled"] = stats(*exam(q, TEST, False, False, jax.random.PRNGKey(7))[:5])
            row["train"] = stats(*exam(q, TRAIN, True, False, jax.random.PRNGKey(7))[:5])  # tracks it trains on, greedy
            o, pr, tk, lp, bl, path = map(np.asarray, exam(q, SHOW, False, True, jax.random.PRNGKey(3)))  # the swarm: sampled cars on the showcase tracks
            row["swarm"] = {n: stats(o[m], pr[m], tk[m], lp[m], bl[m]) for k, n in enumerate(SHOWCASE) for m in [np.arange(len(o)) // cfg["swarm"] == k]}
            row["official"], footage = official(q, shown)
            tag = f"{int(clock):05d}"
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            np.savez_compressed(out / f"runs_{tag}.npz", **footage)
            np.savez_compressed(out / f"swarm_{tag}.npz", states=path.transpose(1, 0, 2).reshape(NS, cfg["swarm"], LIMIT + 1, 4), ticks=tk.reshape(NS, -1).astype(np.int16), over=o.reshape(NS, -1).astype(np.int8))
            row["exam_seconds"] = round(time.time() - t, 1)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            sh = " ".join(f"{r['track']} {r['over']} {r['progress']:.2f}L" + (f" best {r['best_lap']}" if r["best_lap"] else "") for r in row["official"][:NS])
            tg = row["test"]
            print(cfg["name"], f"{clock:7.0f}s {ticks / 1e6:8.1f}M ticks {runs:8d} runs | new tracks laps {tg['laps']:.2f} progress {tg['progress']:.2f} crash {tg['crash']:.2f} finish {tg['finish']:.2f}",
                  f"| train finish {row['train']['finish']:.2f} | {sh} | exam {row['exam_seconds']:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        PP, OPT, ST, KEY, s = go(PP, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        ticks += per
        runs += int(s[0])
        # seconds, ticks, runs ended, share crashed, share finished, share stalled, mean laps of progress at the end, mean speed
        curve.append([round(clock, 2), ticks, runs] + [round(float(x / max(s[0], 1)), 4) for x in s[1:5]] + [round(float(s[5]), 3)])
    print("done", cfg["name"], f"{ticks / clock / 1e3:.0f}k ticks/s", flush=True)
