"""A tiny network learns Breakout from a 16x20 picture, starting from random numbers. PPO in plain JAX.

`python breakout.py '{"name": "main", ...}'` trains one run on the visible device(s). Without arguments it runs every entry of PLAN, one after the other.
The court is a grid of cells and the ball moves one cell along each axis per tick, so the fast JAX game and the reference game below agree exactly, tick by tick.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

W, H = 16, 20                  # court, in cells
BR0, NR = 3, 4                 # bricks fill rows 3..6 wall to wall; rows 0..2 above them start empty
PROW, PW = H - 1, 3            # the paddle lives in the bottom row and is 3 cells wide
SERVE, LIVES = 9, 3            # each ball is served from row 9, falling
IDLE, LIMIT = 400, 5000        # a game ends after IDLE ticks without a brick or a lost ball, or after LIMIT ticks
MOVES = {"LEFT": -1, "STAY": 0, "RIGHT": 1}
NAMES = list(MOVES)
WHY = ["playing", "lost", "cleared", "stuck", "timeout"]
OUT = Path(os.environ.get("OUT", "/content/out"))


class Game:
    """The reference rules, also used for the seeded games and the language models.
    Each tick the paddle moves one cell (or stays), then the ball tries to move one cell diagonally.
    A wall, the ceiling, a brick or the paddle in the way turns the ball around instead: it stays where it is this tick.
    Bricks are tested straight ahead vertically, then sideways, then (if neither was there) diagonally; every brick touched breaks.
    The paddle sends the ball back up; its left cell sends it left, its right cell sends it right, the middle keeps the direction.
    A ball that falls out of the bottom costs a life; the next ball is served at once."""

    def __init__(self, seed, lives=LIVES):
        self.seed, self.rng = seed, random.Random(f"breakout/{seed}")
        self.bricks = [[1] * W for _ in range(NR)]
        self.paddle, self.lives = (W - PW) // 2, lives
        self.score = self.lost = self.hits = self.above = self.high = self.idle = self.steps = 0
        self.rallies, self.over = [0], None  # paddle hits of each ball
        self._serve()

    def _serve(self):
        self.ball = [self.rng.randrange(W), SERVE, self.rng.choice((-1, 1)), 1]  # x, y, dx, dy

    def _take(self, c, r):
        if BR0 <= r < BR0 + NR and 0 <= c < W and self.bricks[r - BR0][c]:
            self.bricks[r - BR0][c] = 0
            return 1
        return 0

    def step(self, move):
        self.paddle = min(max(self.paddle + MOVES[move], 0), W - PW)
        self.steps, self.idle = self.steps + 1, self.idle + 1
        x, y, dx, dy = self.ball
        bounce = False
        if not 0 <= x + dx < W:
            dx, bounce = -dx, True
        if y + dy < 0:
            dy, bounce = -dy, True
        down = dy > 0
        h1 = self._take(x, y + dy)
        h2 = self._take(x + dx, y)
        h3 = 0 if h1 or h2 else self._take(x + dx, y + dy)
        dx, dy = (-dx if h2 or h3 else dx), (-dy if h1 or h3 else dy)
        if dy > 0 and y + dy == PROW and self.paddle <= x + dx < self.paddle + PW:
            o = x + dx - self.paddle
            dx, dy, bounce = -1 if o == 0 else 1 if o == PW - 1 else dx, -1, True
            self.hits += 1
            self.rallies[-1] += 1
        hit = h1 + h2 + h3
        if not (bounce or hit):
            x, y = x + dx, y + dy
        self.ball = [x, y, dx, dy]
        self.score += hit
        self.above += hit * down  # bricks broken by a falling ball: it got in behind the wall
        self.high += y < BR0      # ticks the ball spends above the bricks
        if hit:
            self.idle = 0
        lost = y >= H
        if lost:
            self.lost, self.lives, self.idle = self.lost + 1, self.lives - 1, 0
            if self.lives == 0:
                self.over = "lost"
            else:
                self._serve()
                self.rallies.append(0)
        if self.over is None:
            self.over = "cleared" if self.score == NR * W else "stuck" if self.idle >= IDLE else "timeout" if self.steps >= LIMIT else None
        return hit, lost


# Each entry runs one after the other on the same GPU. One L4: 41 minutes of training plus about 12 of compile and exams.
PLAN = [
    dict(name="main", minutes=29),
    dict(name="blind", frames=1, minutes=12),  # no trail behind the ball: it sees where the ball is, never where it is going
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

cfg = dict(name="run", frames=2, lives=LIVES, brick=1.0, lose=1.0, minutes=20, width=32, depth=4, pool=1, hidden=128, envs=8192, T=32, minibatches=8, epochs=2, gamma=0.99, lam=0.95,
           lr=(5e-4, 5e-5), ent=(0.02, 0.002), clip=0.2, scale=0.2, seed=0, load=None, dtype=None, bench=0, marks=None, exam=512, swarm=64) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
ND, POOL = jax.local_device_count(), cfg["pool"]
CH = cfg["frames"] + 2  # bricks, paddle, ball (and the cell it came from)
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
ROW, COL = jnp.arange(H)[:, None], jnp.arange(W)[None, :]
RR = jnp.arange(NR)[:, None] + BR0


# ---------- the game, for one court; vmap makes thousands ----------
class State(NamedTuple):
    bricks: jnp.ndarray  # (NR, W) bool
    ball: jnp.ndarray    # (4,) x, y, dx, dy
    paddle: jnp.ndarray  # left cell
    lives: jnp.ndarray
    score: jnp.ndarray   # bricks broken
    lost: jnp.ndarray    # balls lost
    hits: jnp.ndarray    # paddle hits
    above: jnp.ndarray   # bricks broken by a falling ball
    high: jnp.ndarray    # ticks with the ball above the bricks
    idle: jnp.ndarray
    steps: jnp.ndarray


def serve(u):
    """u: (2,) the column and the direction (0 = left, 1 = right) of the next serve."""
    return jnp.stack([u[0], jnp.int32(SERVE), 2 * u[1] - 1, jnp.int32(1)]).astype(jnp.int32)


def reset(u):
    z = jnp.int32(0)
    return State(jnp.ones((NR, W), bool), serve(u), jnp.int32((W - PW) // 2), jnp.int32(cfg["lives"]), z, z, z, z, z, z, z)


def cell(c, r):
    return (RR == r) & (COL == c)


def step(s, a, u):
    """a: 0 left, 1 stay, 2 right. u: the serve used if this tick loses a ball."""
    paddle = jnp.clip(s.paddle + a - 1, 0, W - PW)
    x, y, dx, dy = s.ball
    wx = (x + dx < 0) | (x + dx >= W)
    dx = jnp.where(wx, -dx, dx)
    wy = y + dy < 0
    dy = jnp.where(wy, -dy, dy)
    B = s.bricks
    m1 = cell(x, y + dy)
    h1 = (B & m1).any()
    B = B & ~m1
    m2 = cell(x + dx, y)
    h2 = (B & m2).any()
    B = B & ~m2
    m3 = cell(x + dx, y + dy) & ~(h1 | h2)
    h3 = (B & m3).any()
    B = B & ~m3
    ndx, ndy = jnp.where(h2 | h3, -dx, dx), jnp.where(h1 | h3, -dy, dy)
    o = x + ndx - paddle
    ph = (ndy > 0) & (y + ndy == PROW) & (o >= 0) & (o < PW)
    ndx = jnp.where(ph, jnp.select([o == 0, o == PW - 1], [-1, 1], ndx), ndx)
    ndy = jnp.where(ph, -1, ndy)
    hit = h1.astype(jnp.int32) + h2 + h3
    still = wx | wy | ph | (hit > 0)
    nx, ny = jnp.where(still, x, x + ndx), jnp.where(still, y, y + ndy)
    lost = ny >= H
    lives = s.lives - lost
    out = lost & (lives == 0)
    ball = jnp.where(lost & ~out, serve(u), jnp.stack([nx, ny, ndx, ndy]))
    score, steps = s.score + hit, s.steps + 1
    idle = jnp.where((hit > 0) | lost, 0, s.idle + 1)
    cleared = ~out & (score == NR * W)
    stuck = ~out & ~cleared & (idle >= IDLE)
    timeout = ~out & ~cleared & ~stuck & (steps >= LIMIT)
    n = State(B, ball, paddle, lives, score, s.lost + lost, s.hits + ph, s.above + hit * (dy > 0), s.high + (ny < BR0), idle, steps)
    reward = cfg["brick"] * hit - cfg["lose"] * lost
    return n, reward, jnp.select([out, cleared, stuck, timeout], [1, 2, 3, 4], 0)  # 0 = still playing


def picture(s):
    """What the network sees: 20x16 pixels. Bricks, paddle, ball, and (unless frames == 1) the cell the ball just came from."""
    x, y, dx, dy = s.ball
    bricks = jnp.zeros((H, W), bool).at[BR0:BR0 + NR].set(s.bricks)
    paddle = (ROW == PROW) & (COL >= s.paddle) & (COL < s.paddle + PW)
    planes = [bricks, paddle, (ROW == y) & (COL == x)] + ([(ROW == y - dy) & (COL == x - dx)] if cfg["frames"] == 2 else [])
    return jnp.stack(planes, -1).astype(DTYPE)


def picture_np(g):
    p = np.zeros((H, W, CH), np.float32)
    p[BR0:BR0 + NR, :, 0] = g.bricks
    p[PROW, g.paddle:g.paddle + PW, 1] = 1
    x, y, dx, dy = g.ball
    p[y, x, 2] = 1
    if cfg["frames"] == 2 and 0 <= x - dx < W and 0 <= y - dy < H:
        p[y - dy, x - dx, 3] = 1
    return p


# ---------- the network ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * CH, w), 9 * CH, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, 1.0) for i in range(1, cfg["depth"])}
    cells, h = (H // POOL) * (W // POOL), cfg["hidden"]
    return p | {"mix": layer((w, 8), w, 2 ** 0.5), "d": layer((cells * 8, h), cells * 8, 2 ** 0.5), "pi": layer((h, 3), h, 0.01), "v": layer((h, 1), h, 1.0)}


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
def serves(k, n):
    k1, k2 = jax.random.split(k)
    return jnp.stack([jax.random.randint(k1, (n,), 0, W), jax.random.randint(k2, (n,), 0, 2)], -1)


def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        ka, ku, kr = jax.random.split(k, 3)
        logits, v = net(p, jax.vmap(picture)(s))
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        n, r, why = jax.vmap(step)(s, a, serves(ku, N))
        done = why > 0
        fresh = jax.vmap(reset)(serves(kr, N))
        nxt = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), fresh, n)
        small = (s.bricks, s.ball.astype(jnp.int8), s.paddle.astype(jnp.int8))
        return nxt, (small, a.astype(jnp.uint8), lp, v, r * cfg["scale"], done, why.astype(jnp.uint8), n.score, n.steps, n.lost, n.hits, n.above)

    states, (S, A, LP, V, R, D, WHY, SC, ST, LO, HI, AB) = jax.lax.scan(play, states, jax.random.split(k, T))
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
        (bricks, ball, paddle), a, lp0, adv, ret, v0 = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        z = jnp.zeros(paddle.shape, jnp.int32)
        s = State(bricks, ball.astype(jnp.int32), paddle.astype(jnp.int32), z, z, z, z, z, z, z, z)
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
    end = lambda x: (x * D).sum()
    stats = jax.lax.psum(jnp.stack([D.sum(), end(SC), end(ST), end(LO), end(HI), end(AB)] + [(WHY == i).sum() for i in range(1, 5)]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, key, n, greedy):
    """n fresh games, each played to its end. Returns why and the final counters of every game."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(serves(k0, n))

    def body(c):
        s, why, key, t = c
        key, ka, ku = jax.random.split(key, 3)
        logits, _ = net(p, jax.vmap(picture)(s))
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w = jax.vmap(step)(s, a, serves(ku, n))
        live = why == 0
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        return s, jnp.where(live, w, why), key, t + 1

    s, why, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[3] < LIMIT), body, (s, jnp.zeros(n, jnp.int32), key, 0))
    return why, s.score, s.lost, s.hits, s.above, s.high, s.steps


@jax.jit
def swarm(p, key):
    """cfg['swarm'] courts of the kind it trains on, 600 ticks, a fresh game whenever one ends: every state, for the crowd shots."""
    n = cfg["swarm"]
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(serves(k0, n))

    def f(s, k):
        ka, ku, kr = jax.random.split(k, 3)
        a = jax.random.categorical(ka, net(p, jax.vmap(picture)(s))[0])
        nx, _, why = jax.vmap(step)(s, a, serves(ku, n))
        done = why > 0
        nx = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), jax.vmap(reset)(serves(kr, n)), nx)
        return nx, (s.bricks, s.ball.astype(jnp.int8), s.paddle.astype(jnp.int8), s.lives.astype(jnp.int8), s.score.astype(jnp.int16), a.astype(jnp.uint8), why.astype(jnp.uint8))

    return jax.lax.scan(f, s, jax.random.split(key, 600))[1]


net_jit = jax.jit(net)


def official(p, seeds):
    """The seeded games every player gets, on the reference rules, played greedy and sampled in one batch. Only the moves are stored: the seed gives the rest.
    conf: per tick, how sure the network was of the move it made, 0-9 (tenths). rallies: paddle hits of each ball."""
    gs = [Game(s, cfg["lives"]) for s in list(seeds) * 2]
    greedy = np.arange(len(gs)) < len(gs) // 2
    mv, cf = [[] for _ in gs], [[] for _ in gs]
    rng = np.random.default_rng(0)
    while any(g.over is None for g in gs):
        x = np.stack([picture_np(g) if g.over is None else np.zeros((H, W, CH), np.float32) for g in gs])
        l = np.asarray(net_jit(p, jnp.asarray(x, DTYPE))[0], np.float64)
        a = np.where(greedy, l.argmax(1), (l + rng.gumbel(size=l.shape)).argmax(1))
        pr = np.exp(l - l.max(1, keepdims=True))
        pr /= pr.sum(1, keepdims=True)
        for i, g in enumerate(gs):
            if g.over is None:
                g.step(NAMES[a[i]])
                mv[i].append(NAMES[a[i]][0])
                cf[i].append(str(min(9, int(pr[i, a[i]] * 10))))
    rows = [dict(seed=g.seed, score=g.score, over=g.over, steps=g.steps, lost=g.lost, hits=g.hits, above=g.above, high=g.high, rallies=g.rallies, moves="".join(m), conf="".join(c))
            for g, m, c in zip(gs, mv, cf)]
    return rows[:len(rows) // 2], rows[len(rows) // 2:]


def selftest():
    """The fast game and the reference game must agree tick by tick, on 64 games at once."""
    rng, js, jp = random.Random(1), jax.jit(jax.vmap(step)), jax.jit(jax.vmap(picture))
    gs = [Game(seed, cfg["lives"]) for seed in range(64)]
    stack = lambda f: jnp.array([f(g) for g in gs], jnp.int32)
    s = State(jnp.array([g.bricks for g in gs], bool), stack(lambda g: g.ball), stack(lambda g: g.paddle), stack(lambda g: g.lives), *[stack(lambda g: 0)] * 7)
    for _ in range(2500):
        if all(g.over for g in gs):
            break
        acts, u = [], []
        for i, g in enumerate(gs):
            aim = g.ball[0] + g.ball[2] * (PROW - g.ball[1] > 2) - (i % 3)  # some paddles meet the ball with an edge, to steer it
            a = (0 if g.paddle > aim else 2 if g.paddle < aim else 1) if i % 5 else rng.randrange(3)
            a = a if rng.random() > 0.05 else rng.randrange(3)
            if g.over is None:
                _, lost = g.step(NAMES[a])
            acts.append(a)
            u.append([g.ball[0], (g.ball[2] + 1) // 2] if g.over is None and lost else [0, 0])
        s, _, why = js(s, jnp.array(acts), jnp.array(u, jnp.int32))
        got = list(zip(*map(np.asarray, (s.bricks, s.ball, s.paddle, s.lives, s.score, s.lost, s.hits, s.above, s.high, s.idle, s.steps, why))))
        pic = np.asarray(jp(s), np.float32)
        for i, g in enumerate(gs):
            bricks, ball, paddle, lives, score, lost, hits, above, high, idle, steps, w = got[i]
            if g.steps != int(steps):
                continue  # this game ended earlier; the fast copy keeps running on its own
            assert WHY[w] == (g.over or "playing"), (g.seed, g.steps, WHY[w], g.over)
            want = (g.bricks, g.ball, g.paddle, g.lives, g.score, g.lost, g.hits, g.above, g.high, g.idle)
            assert (bricks.astype(int).tolist(), ball.tolist(), paddle, lives, score, lost, hits, above, high, idle) == want, (g.seed, g.steps, ball.tolist(), g.ball)
            if g.over is None:
                assert (pic[i] == picture_np(g)).all(), ("picture", g.seed, g.steps)
        s = s._replace(steps=jnp.array([g.steps if g.over is None else -1 for g in gs], jnp.int32))
    seen = {}
    for g in gs:
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, "longest", max(g.steps for g in gs), "ticks, most bricks", max(g.score for g in gs), "above", sum(g.above for g in gs), flush=True)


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
    ST = jax.pmap(lambda k: jax.vmap(reset)(serves(k, cfg["envs"])))(KEY)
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
                why, sc, lo, hi, ab, hg, stp = map(np.asarray, exam(q, jax.random.PRNGKey(7), cfg["exam"] if marks else 8 * cfg["exam"], g))
                balls = lo + (why != 1)
                row["greedy" if g else "sampled"] = dict(mean=float(sc.mean()), median=float(np.median(sc)), p10=float(np.percentile(sc, 10)), best=int(sc.max()), ticks=float(stp.mean()),
                                                         lost=float(lo.mean()), rally=float(hi.sum() / balls.sum()), tunnel=float(ab.sum() / max(sc.sum(), 1)), high=float(hg.sum() / stp.sum()),
                                                         why={n: int((why == i).sum()) for i, n in enumerate(WHY) if (why == i).any()}, bricks=np.bincount(sc, minlength=NR * W + 1).tolist())
            row["official"], row["official_sampled"] = official(q, range(20))
            row["official_mean"] = float(np.mean([r["score"] for r in row["official"]]))
            tag = f"{int(clock):05d}"
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            if len(log) < 20 or not marks:
                bricks, ball, paddle, lives, sc, a, why = map(np.asarray, swarm(q, jax.random.PRNGKey(3)))
                np.savez_compressed(out / f"swarm_{tag}.npz", bricks=np.packbits(bricks, -1), ball=ball, paddle=paddle, lives=lives, score=sc, action=a, why=why)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            gr = row["greedy"]
            print(cfg["name"], f"{clock:7.0f}s {ticks / 1e6:8.1f}M ticks {games:9d} games | greedy bricks {gr['mean']:.1f} best {gr['best']} lost {gr['lost']:.2f} rally {gr['rally']:.1f} tunnel {gr['tunnel']:.2f}", gr["why"],
                  f"| sampled {row['sampled']['mean']:.1f} | official {row['official_mean']:.1f}", f"| exam {time.time() - t:.0f}s", flush=True)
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
        curve.append([round(clock, 2), ticks, games] + [round(float(x / max(s[0], 1)), 3) for x in s[1:6]] + [int(x) for x in s[6:]])
    print("done", cfg["name"], f"{ticks / clock / 1e3:.0f}k ticks/s", flush=True)
