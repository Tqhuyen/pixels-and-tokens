"""A tiny network learns Tetris from a picture of the 10x20 well, starting from random numbers. PPO in plain JAX.
One decision per piece: where it ends up (rotation and column); the piece then falls straight down. Placements that do not fit in the well are masked out.

`python tetris.py '{"name": "main", "minutes": 64}'` trains one run on the visible device(s). Without arguments it runs every entry of PLAN, one after the other.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

W, H = 10, 20
PIECES = "IOTSZJL"
SPAWN = {"I": [(0, 0), (0, 1), (0, 2), (0, 3)], "O": [(0, 0), (0, 1), (1, 0), (1, 1)], "T": [(0, 1), (1, 0), (1, 1), (1, 2)], "S": [(0, 1), (0, 2), (1, 0), (1, 1)],
         "Z": [(0, 0), (0, 1), (1, 1), (1, 2)], "J": [(0, 0), (1, 0), (1, 1), (1, 2)], "L": [(0, 2), (1, 0), (1, 1), (1, 2)]}  # (row, column), row 0 on top
POINTS = [0, 40, 100, 300, 1200]  # for 0, 1, 2, 3, 4 rows at once
OUT = Path(os.environ.get("OUT", "/content/out"))
cfg = dict(name="run", minutes=30, lines=[0, 1, 3, 5, 8], holes=0.3, bump=0.0, alive=0.0, death=10.0, scale=0.1, cap=1500, width=32, depth=3, mix=4, hidden=128, envs=4096, T=32,
           minibatches=8, epochs=2, gamma=0.99, lam=0.95, lr=(3e-4, 3e-5), ent=(0.01, 0.001), clip=0.2, vclip=1.0, seed=0, load=None, dtype=None, bench=0, marks=None, exam=512,
           final_exam=1024) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")


def normal(cells):
    y0, x0 = min(y for y, _ in cells), min(x for _, x in cells)
    return sorted((y - y0, x - x0) for y, x in cells)


def turns(cells):
    """The four shapes after 0, 1, 2, 3 quarter turns clockwise, each pushed to the top left corner."""
    out = [normal(cells)]
    for _ in range(3):
        out.append(normal([(x, -y) for y, x in out[-1]]))
    return out


SHAPES = [turns(SPAWN[p]) for p in PIECES]  # [piece][rotation] -> 4 cells (row, column)
ROTATIONS = [[r for r in range(4) if SHAPES[p][r] not in SHAPES[p][:r]] for p in range(7)]  # rotations that give a new shape
WIDTH = [[max(x for _, x in SHAPES[p][r]) + 1 for r in range(4)] for p in range(7)]


class Game:
    """The reference rules, also used for the seeded games and the language models. The well has 20 rows (row 0 on top) of 10 cells: 0 is empty, else 1 + the index in "IOTSZJL" of the piece that filled it.
    Pieces come in bags of all seven: random.Random(f"tetris/{seed}") shuffles [0..6] again (rng.shuffle) whenever the previous bag is used up. The player sees the current and the next piece.
    A turn is one placement: a rotation r (quarter turns clockwise from the spawn shape) and the column x of the shape's left edge. The piece falls straight down from above the well until a block or the floor stops it.
    Full rows vanish and everything above drops by one row per vanished row. A piece that comes to rest sticking out above the top ends the game ("top")."""

    def __init__(self, seed, pieces=None):
        self.seed, self.rng, self.queue = seed, random.Random(f"tetris/{seed}"), list(pieces or [])
        self.board = [[0] * W for _ in range(H)]
        self.n = self.lines = self.tetrises = self.score = 0
        self.over = None

    def piece(self, i):
        while len(self.queue) <= i:
            bag = list(range(7))
            self.rng.shuffle(bag)
            self.queue += bag
        return self.queue[i]

    def legal(self):
        p = self.piece(self.n)
        return [(r, x) for r in ROTATIONS[p] for x in range(W - WIDTH[p][r] + 1)]

    def result(self, r, x):
        """The well after placing the current piece, the number of rows cleared, and whether it sticks out above the top. Changes nothing."""
        p = self.piece(self.n)
        cells = SHAPES[p][r]
        fits = lambda y: all(y + dy < H and (y + dy < 0 or not self.board[y + dy][x + dx]) for dy, dx in cells)
        y = -4
        while fits(y + 1):
            y += 1
        b = [row[:] for row in self.board]
        for dy, dx in cells:
            if y + dy >= 0:
                b[y + dy][x + dx] = p + 1
        if y < 0:
            return b, 0, True
        keep = [row for row in b if not all(row)]
        return [[0] * W for _ in range(H - len(keep))] + keep, H - len(keep), False

    def place(self, r, x):
        assert (r, x) in self.legal(), (r, x)
        self.board, k, top = self.result(r, x)
        self.n += 1
        self.lines += k
        self.tetrises += k == 4
        self.score += POINTS[k]
        if top:
            self.over = "top"
        return k

    def holes(self, board=None):
        """Empty cells with a block somewhere above them."""
        n = 0
        for x in range(W):
            seen = False
            for row in board or self.board:
                seen |= row[x] > 0
                n += seen and not row[x]
        return n


# Runs one after the other on the same GPU(s).
PLAN = [dict(name="main", minutes=64), dict(name="lines_only", holes=0.0, death=0.0, minutes=10)]

if __name__ == "__main__" and len(sys.argv) == 1:
    import shutil
    n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()) if shutil.which("nvidia-smi") else 0
    print("GPUs", n, flush=True)
    if n and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    codes = [subprocess.run([sys.executable, __file__, json.dumps(c)]).returncode for c in PLAN]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp
import numpy as np

ND, NA = jax.local_device_count(), 4 * W  # action = rotation * 10 + column
CELLS = jnp.array(SHAPES, jnp.int32)  # (piece, rotation, cell, row/column)
VALID = np.zeros((7, NA), bool)
for _p in range(7):
    for _r in ROTATIONS[_p]:
        VALID[_p, _r * W:_r * W + W - WIDTH[_p][_r] + 1] = True
LINE_REWARD = jnp.array(cfg["lines"], jnp.float32)
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers


# ---------- the game, for one well; vmap makes thousands ----------
class State(NamedTuple):
    board: jnp.ndarray  # (20, 10) filled cells
    bag: jnp.ndarray  # (7,) the bag being used
    nbag: jnp.ndarray  # (7,) the bag after it
    i: jnp.ndarray  # position in bag
    pieces: jnp.ndarray
    lines: jnp.ndarray
    tetrises: jnp.ndarray
    score: jnp.ndarray
    holes: jnp.ndarray


def cur(s):
    return jnp.concatenate([s.bag, s.nbag])[s.i]


def nxt(s):
    return jnp.concatenate([s.bag, s.nbag])[s.i + 1]


def tops(board):
    """The first filled row of each column (20 when empty)."""
    return jnp.where(board.any(0), jnp.argmax(board, 0), H)


def count_holes(board):
    return ((jnp.cumsum(board, 0) > 0) & ~board).sum()


def bumps(board):
    return jnp.abs(jnp.diff(tops(board))).sum()


def reset(u):
    z = jnp.int32(0)
    return State(jnp.zeros((H, W), bool), jnp.argsort(u[:7]).astype(jnp.int32), jnp.argsort(u[7:]).astype(jnp.int32), z, z, z, z, z, z)


def step(s, a, perm):
    """perm: the bag that follows nbag, used once the current bag runs out. why: 0 playing, 1 top, 2 cut at cfg cap."""
    cells = CELLS[cur(s), a // W]
    cols = jnp.minimum(a % W + cells[:, 1], W - 1)
    y = (tops(s.board)[cols] - cells[:, 0] - 1).min()
    rows = y + cells[:, 0]
    top = y < 0
    b = s.board.at[jnp.where(rows < 0, H, rows), cols].set(True, mode="drop")
    full = b.all(1) & ~top
    k = full.sum()
    order = jnp.argsort(~full, stable=True)  # full rows first (they become empty rows on top), the rest keep their order
    b = b[order] & ~full[order][:, None]
    holes = count_holes(b)
    i = s.i + 1
    shift = i == 7
    pieces = s.pieces + 1
    why = jnp.select([top, pieces >= cfg["cap"]], [1, 2], 0)
    n = State(b, jnp.where(shift, s.nbag, s.bag), jnp.where(shift, perm, s.nbag), jnp.where(shift, 0, i), pieces, s.lines + k, s.tetrises + (k == 4), s.score + jnp.array(POINTS)[k], holes)
    shaping = cfg["holes"] * (holes - s.holes) + (cfg["bump"] * (bumps(b) - bumps(s.board)) if cfg["bump"] else 0.0)
    r = cfg["scale"] * (LINE_REWARD[k] - shaping + cfg["alive"] - cfg["death"] * top)
    return n, r, why


def picture(s):
    """What the network sees: 20x10 pixels in 15 layers. Filled cells, then 7 layers saying which piece comes now, then 7 for the piece after it."""
    pieces = jnp.concatenate([jax.nn.one_hot(cur(s), 7), jax.nn.one_hot(nxt(s), 7)])
    return jnp.concatenate([s.board[..., None].astype(jnp.float32), jnp.broadcast_to(pieces, (H, W, 14))], -1).astype(DTYPE)


# ---------- the network ----------
def init(key):
    w, h, m, ks = cfg["width"], cfg["hidden"], cfg["mix"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * 15, w), 9 * 15, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, (2 / cfg["depth"]) ** 0.5) for i in range(1, cfg["depth"])}
    return p | {"mix": layer((w, m), w, 2 ** 0.5), "d": layer((H * W * m, h), H * W * m, 2 ** 0.5), "pi": layer((h, NA), h, 0.01), "v": layer((h, 1), h, 1.0)}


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


def policy(p, s):
    logits, v = net(p, jax.vmap(picture)(s))
    return jnp.where(jnp.asarray(VALID)[jax.vmap(cur)(s)], logits, -1e9), v


# ---------- learning: play, look at what went better or worse than expected, adjust ----------
def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        ka, ku = jax.random.split(k)
        logits, v = policy(p, s)
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        u = jax.random.uniform(ku, (N, 21))
        n, r, why = jax.vmap(step)(s, a, jnp.argsort(u[:, :7], -1).astype(jnp.int32))
        done = why > 0
        nxt_s = jax.tree.map(lambda f, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), f, x), jax.vmap(reset)(u[:, 7:]), n)
        small = (s.board, jax.vmap(cur)(s).astype(jnp.uint8), jax.vmap(nxt)(s).astype(jnp.uint8))
        return nxt_s, (small, a.astype(jnp.uint8), lp, v, r, done, why.astype(jnp.uint8), n.lines, n.pieces, n.tetrises, n.holes)

    states, (S, A, LP, V, R, D, WHY, LI, PC, TE, HO) = jax.lax.scan(play, states, jax.random.split(k, T))
    last = policy(p, states)[1]

    def back(c, x):
        adv, nv = c
        r, d, v = x
        delta = r + cfg["gamma"] * nv * (1 - d) - v
        adv = delta + cfg["gamma"] * cfg["lam"] * (1 - d) * adv
        return (adv, v), adv

    _, ADV = jax.lax.scan(back, (jnp.zeros(N), last), (R, D.astype(jnp.float32), V), reverse=True)
    RET = ADV + V

    def loss(p, b):
        (board, c, n), a, lp0, adv, ret, v0 = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        z = jnp.zeros(len(a), jnp.int32)
        bag = jnp.stack([c, n] + [c] * 5, -1).astype(jnp.int32)  # only the current and the next piece matter here
        s = State(board, bag, bag, z, z, z, z, z, z)
        logits, v = policy(p, s)
        l = jax.nn.log_softmax(logits)
        lp = jnp.take_along_axis(l, a[:, None].astype(jnp.int32), 1)[:, 0]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        ratio = jnp.exp(lp - lp0)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv).mean()
        vc = v0 + jnp.clip(v - v0, -cfg["vclip"], cfg["vclip"])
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
    Df = D.astype(jnp.float32)
    stats = jax.lax.psum(jnp.stack([Df.sum(), (LI * Df).sum(), (PC * Df).sum(), (TE * Df).sum(), (HO * Df).sum(), (WHY == 2).sum(), HO.sum(), jnp.float32(N * T)]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, key, n, greedy):
    """n fresh games, each played to its end (or the cap). Keeps every placement and piece, so that any game can be replayed exactly."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(jax.random.uniform(k0, (n, 14)))
    z = jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, holes, hist, key, t = c
        key, ka, ku = jax.random.split(key, 3)
        logits = policy(p, s)[0]
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w = jax.vmap(step)(s, a, jnp.argsort(jax.random.uniform(ku, (n, 7)), -1).astype(jnp.int32))
        live = why == 0
        hist = hist.at[:, :, t].set(jnp.stack([a, jax.vmap(cur)(s), jax.vmap(nxt)(s)]).astype(jnp.uint8))
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        return s, jnp.where(live, w, why), holes + live * s.holes, hist, key, t + 1

    init_c = (s, z, z, jnp.zeros((3, n, cfg["cap"]), jnp.uint8), key, 0)
    s, why, holes, hist, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[5] < cfg["cap"]), body, init_c)
    return dict(why=why, lines=s.lines, pieces=s.pieces, tetrises=s.tetrises, score=s.score, holes=s.holes, holes_sum=holes, hist=hist)


def summary(r):
    li, pc = r["lines"], r["pieces"]
    return dict(n=len(li), lines=float(li.mean()), median=float(np.median(li)), p10=float(np.percentile(li, 10)), p90=float(np.percentile(li, 90)), best=int(li.max()),
                pieces=float(pc.mean()), tetrises=float(r["tetrises"].mean()), tetris_share=float(4 * r["tetrises"].sum() / max(li.sum(), 1)), score=float(r["score"].mean()),
                holes_end=float(r["holes"].mean()), holes_time=float(r["holes_sum"].sum() / max(pc.sum(), 1)),
                why={w: int((r["why"] == i).sum()) for i, w in enumerate(["playing", "top", "cut"]) if (r["why"] == i).any()})


def replay(actions, pieces):
    """Plays a recorded exam game again on the reference rules. Returns the game and every well."""
    g = Game(-1, pieces=pieces)
    boards = [[row[:] for row in g.board]]
    for a in actions:
        g.place(a // W, a % W)
        boards.append([row[:] for row in g.board])
    return g, boards


net_jit = jax.jit(net)


def picture_np(g):
    x = np.zeros((H, W, 15), np.float32)
    x[..., 0] = np.array(g.board) > 0
    x[..., 1 + g.piece(g.n)] = 1
    x[..., 8 + g.piece(g.n + 1)] = 1
    return x


def official(p, seeds, greedy=True):
    """The seeded games every player gets, on the reference rules. Returns one summary per game and every well of every game."""
    gs = [Game(s) for s in seeds]
    boards, mv = [[[row[:] for row in g.board]] for g in gs], [[] for _ in gs]
    rng = np.random.default_rng(0)
    while True:
        live = [i for i, g in enumerate(gs) if g.over is None and g.n < cfg["cap"]]
        if not live:
            break
        x = np.zeros((len(gs), H, W, 15), np.float32)  # always the same batch size: one compile
        for i in live:
            x[i] = picture_np(gs[i])
        l = np.where(VALID[[g.piece(g.n) for g in gs]], np.asarray(net_jit(p, jnp.asarray(x, DTYPE))[0]), -np.inf)
        a = l.argmax(1) if greedy else (l + rng.gumbel(size=l.shape)).argmax(1)
        for i in live:
            gs[i].place(a[i] // W, a[i] % W)
            boards[i].append([row[:] for row in gs[i].board])
            mv[i].append(int(a[i]))
    rows = [dict(seed=g.seed, lines=g.lines, pieces=g.n, tetrises=g.tetrises, score=g.score, holes=g.holes(), over=g.over or "cut", path="".join(f"{a // W}{a % W}" for a in m))
            for g, m in zip(gs, mv)]
    arrays = dict(seeds=np.array(seeds, np.int32), placed=np.array([g.n for g in gs], np.int32), lines=np.array([g.lines for g in gs], np.int32),
                  pieces=np.array([g.piece(k) for g in gs for k in range(g.n + 1)], np.uint8), rot=np.array([a // W for m in mv for a in m], np.uint8),
                  col=np.array([a % W for m in mv for a in m], np.uint8), boards=np.array([b for bs in boards for b in bs], np.uint8))
    return rows, arrays


def selftest():
    """The fast game and the reference game must agree piece by piece."""
    rng, js = random.Random(1), jax.jit(step)
    bag = lambda g, b: (g.piece(7 * b + 6), jnp.array(g.queue[7 * b:7 * b + 7], jnp.int32))[1]
    to_state = lambda g: State(jnp.array(np.array(g.board) > 0), bag(g, g.n // 7), bag(g, g.n // 7 + 1), jnp.int32(g.n % 7), jnp.int32(g.n), jnp.int32(g.lines),
                               jnp.int32(g.tetrises), jnp.int32(g.score), jnp.int32(g.holes()))

    def judge(g, r, x):  # a simple hand-made player, so that rows get cleared
        b, k, top = g.result(r, x)
        return -1000 * top + 8 * k - 4 * g.holes(b) - sum(any(row) for row in b) + rng.random()

    def check(g, s, r, x):
        legal = g.legal()
        assert VALID[g.piece(g.n)].tolist() == [(a // W, a % W) in legal for a in range(NA)], g.piece(g.n)
        assert (int(cur(s)), int(nxt(s))) == (g.piece(g.n), g.piece(g.n + 1)), (g.seed, g.n)
        perm = bag(g, g.n // 7 + 2)
        holes0, k = g.holes(), g.place(r, x)
        s, rew, why = js(s, jnp.int32(r * W + x), perm)
        want = {None: 0, "top": 1}[g.over]
        assert int(why) == want and (np.asarray(s.board) == (np.array(g.board) > 0)).all(), (g.seed, g.n, int(why), g.over)
        assert (int(s.lines), int(s.tetrises), int(s.score), int(s.holes), int(s.pieces)) == (g.lines, g.tetrises, g.score, g.holes(), g.n), (g.seed, g.n)
        if not cfg["bump"]:
            want_r = cfg["scale"] * (cfg["lines"][k] - cfg["holes"] * (g.holes() - holes0) + cfg["alive"] - cfg["death"] * (g.over == "top"))
            assert abs(float(rew) - want_r) < 1e-4, (float(rew), want_r)
        return s, k

    seen, clears = {}, [0] * 5
    for seed in range(24):
        g = Game(seed)
        s = to_state(g)
        while g.over is None and g.n < min(150, cfg["cap"] - 1):
            legal = g.legal()
            r, x = rng.choice(legal) if seed % 3 == 0 else max(legal, key=lambda m: judge(g, *m))
            s, k = check(g, s, r, x)
            clears[k] += 1
        seen[g.over] = seen.get(g.over, 0) + 1
    for seed in range(6):  # four rows waiting for an upright I, with a few blocks above
        g = Game(100 + seed)
        while g.piece(g.n) != 0:
            g.n += 1
        for y in range(H - 4, H):
            g.board[y] = [1 + (y + x) % 7 for x in range(W - 1)] + [0]
        g.board[H - 5][seed] = 3
        s, k = check(g, to_state(g), 1, W - 1)
        assert k == 4 and g.tetrises == 1, k
        clears[k] += 1
    print("self test passed", seen, "clears by size", clears, flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    key = jax.random.PRNGKey(cfg["seed"])
    p = pickle.load(open(OUT / cfg["load"], "rb")) if cfg["load"] else init(key)
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    P, OPT = rep(p), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    ST = jax.pmap(lambda k: jax.vmap(reset)(jax.random.uniform(k, (cfg["envs"], 14))))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    end = int(cfg["minutes"] * 60)
    marks = sorted(cfg["marks"] or {m for m in (0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300) if m < end} | set(range(420, end, 120)) | {end})
    log, curve, clock, placed, games, per, best = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND, -1
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            P, OPT, ST, KEY, x = go(P, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", {k: cfg[k] for k in ("width", "depth", "mix", "hidden", "envs", "T", "minibatches", "epochs")}, DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k pieces/s", flush=True)
        sys.exit()
    go(P, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], P)
            t = time.time()
            row, tag = dict(seconds=clock, pieces=placed, games=games), f"{int(clock):05d}"
            for g in (True, False):
                r = jax.tree.map(np.asarray, exam(q, jax.random.PRNGKey(7), cfg["exam"] if marks else cfg["final_exam"], g))
                row["greedy" if g else "sampled"] = summary(r)
                i = int(r["lines"].argmax())
                if r["lines"][i] > best:  # a new best game: replay it on the reference rules and keep every well
                    best, n = int(r["lines"][i]), int(r["pieces"][i])
                    acts, pcs = r["hist"][0, i, :n].tolist(), r["hist"][1, i, :n].tolist() + [int(r["hist"][2, i, n - 1])]
                    bg, bb = replay(acts, pcs)
                    assert bg.lines == best, (bg.lines, best)
                    np.savez_compressed(out / f"best_{tag}.npz", lines=best, tetrises=bg.tetrises, score=bg.score, greedy=g, pieces=np.array(pcs, np.uint8), rot=np.array(acts, np.uint8) // W,
                                        col=np.array(acts, np.uint8) % W, boards=np.array(bb, np.uint8))
                    row["best_game"] = dict(lines=best, pieces=n, tetrises=bg.tetrises, greedy=g, file=f"best_{tag}.npz")
            row["official"], arrays = official(q, range(20))
            np.savez_compressed(out / f"official_{tag}.npz", **arrays)
            row["official_lines"] = float(np.mean([o["lines"] for o in row["official"]]))
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            gr = row["greedy"]
            print(cfg["name"], f"{clock:7.0f}s {placed / 1e6:8.1f}M pieces {games:9d} games | greedy lines {gr['lines']:.1f} best {gr['best']} pieces {gr['pieces']:.0f} tetrises {gr['tetrises']:.2f}",
                  f"holes {gr['holes_time']:.1f} {gr['why']} | sampled lines {row['sampled']['lines']:.1f} | official lines {row['official_lines']:.1f} | best ever {best} | exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        P, OPT, ST, KEY, s = go(P, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        placed += per
        games += int(s[0])
        g = max(s[0], 1)
        curve.append([round(clock, 2), placed, games, round(float(s[1] / g), 2), round(float(s[2] / g), 1), round(float(s[3] / g), 3), round(float(s[4] / g), 2), round(float(s[5] / g), 4),
                      round(float(s[6] / s[7]), 2)])
    print("done", cfg["name"], f"{placed / clock / 1e3:.0f}k pieces/s", flush=True)
