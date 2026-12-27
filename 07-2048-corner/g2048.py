"""A tiny network learns 2048 from a picture of the 4x4 board, starting from random numbers. PPO in plain JAX; moves that change nothing are masked out.

`python g2048.py '{"name": "main", "minutes": 52}'` trains one run on the visible device(s). Without arguments it runs every entry of PLAN, one after the other.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

SIZE, STALL = 4, 8
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
NAMES = list(MOVES)
CORNERS = (0, SIZE - 1, SIZE * (SIZE - 1), SIZE * SIZE - 1)
OUT = Path(os.environ.get("OUT", "/content/out"))
cfg = dict(name="run", minutes=30, mask=1, reward="log", scale=0.01, death=1.0, invalid=0.0, cap=6000, width=64, depth=3, hidden=256, envs=8192, T=32, minibatches=8, epochs=2,
           gamma=0.99, lam=0.95, lr=(3e-4, 3e-5), ent=(0.02, 0.002), clip=0.2, vclip=1.0, seed=0, load=None, dtype=None, bench=0, marks=None, exam=512, final_exam=2048) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")


def slide(line):
    """One row or column, read from the edge the tiles move towards. Returns the new line and the exponents of the tiles made by merging."""
    tiles, out, made, i = [t for t in line if t], [], [], 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            out.append(tiles[i] + 1)
            made.append(tiles[i] + 1)
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    return out + [0] * (SIZE - len(out)), made


def line_cells(move):
    """The cells (row * 4 + column) of each of the 4 lines a move pushes, starting at the edge the tiles move towards."""
    dx, dy = MOVES[move]
    edge = list(range(SIZE)) if dx + dy < 0 else list(range(SIZE - 1, -1, -1))
    return [[k * SIZE + j if dy else j * SIZE + k for k in edge] for j in range(SIZE)]


class Game:
    """The reference rules, also used for the seeded games and the language models. The board holds exponents, in reading order: 0 is empty, 1 is the tile 2, 11 is 2048.
    A move slides every tile as far as it goes; two equal tiles that meet merge into one, at most once per tile per move, the pair nearest the wall first. The score grows by each merged tile.
    A move that changes nothing is wasted: no new tile, and STALL wasted moves in a row end the game ("stuck"). After every real move one new tile appears; with no real move left the game is over ("full").
    Tile number k (0 and 1 are the two starting tiles, then one per real move) comes from random.Random(f"2048/{seed}/{k}"): the first draw picks the empty cell (int(draw * number of empty cells), cells in reading order), the second makes it a 4 if below 0.1, else a 2."""

    def __init__(self, seed, board=None):
        self.seed, self.board = seed, [0] * SIZE * SIZE if board is None else list(board)
        self.score = self.moves = self.steps = self.stall = self.spawns = 0
        self.over = self.last = None
        if board is None:
            self.spawn()
            self.spawn()

    def spawn(self, forced=None):
        empty = [i for i, t in enumerate(self.board) if not t]
        if forced is None:
            r = random.Random(f"2048/{self.seed}/{self.spawns}")
            k = int(r.random() * len(empty))
            v = 2 if r.random() < 0.1 else 1
        else:
            k, v = empty.index(forced[0]), forced[1]
        self.board[empty[k]] = v
        self.spawns += 1
        self.last = (empty[k], v, k, len(empty))

    def after(self, move):
        b, made = list(self.board), []
        for cells in line_cells(move):
            new, m = slide([self.board[c] for c in cells])
            for c, t in zip(cells, new):
                b[c] = t
            made += m
        return b, made

    def legal(self):
        return [m for m in NAMES if self.after(m)[0] != self.board]

    def step(self, move, spawn=None):
        """Plays one move; `spawn` = (cell, exponent) replays a recorded game instead of drawing the new tile. Returns the exponents of the merged tiles."""
        b, made = self.after(move)
        self.steps += 1
        if b == self.board:
            self.stall += 1
            if self.stall >= STALL:
                self.over = "stuck"
            return []
        self.board, self.stall = b, 0
        self.score += sum(2 ** m for m in made)
        self.moves += 1
        self.spawn(spawn)
        if not self.legal():
            self.over = "full"
        return made


# Runs one after the other on the same GPU(s).
PLAN = [dict(name="main", minutes=52), dict(name="nomask", mask=0, minutes=8)]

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

ND, C = jax.local_device_count(), SIZE * SIZE
LINES = jnp.array([line_cells(m) for m in NAMES], jnp.int32)  # (move, line, position from the wall)
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers


# ---------- the game, for one board; vmap makes thousands ----------
class State(NamedTuple):
    board: jnp.ndarray  # (16,) exponents
    mask: jnp.ndarray  # (4,) which moves would change the board
    score: jnp.ndarray
    moves: jnp.ndarray  # real moves
    steps: jnp.ndarray  # real and wasted moves
    stall: jnp.ndarray  # wasted moves in a row


def slide_j(l):
    """Lines (..., 4) read from the wall. Merges at (0,1), (1,2), (2,3) after pushing the tiles together."""
    l = jnp.take_along_axis(l, jnp.argsort(l == 0, axis=-1, stable=True), -1)
    a, b, c, d = l[..., 0], l[..., 1], l[..., 2], l[..., 3]
    m0 = (a == b) & (a > 0)
    m1 = ~m0 & (b == c) & (b > 0)
    m2 = ~m1 & (c == d) & (c > 0)
    out = jnp.stack([a + m0, jnp.where(m0, c + m2, b + m1), jnp.where(m0, jnp.where(m2, 0, d), jnp.where(m1, d, c + m2)), jnp.where(m0 | m1 | m2, 0, d)], -1)
    made = jnp.stack([m0 * (a + 1), m1 * (b + 1), m2 * (c + 1)], -1)
    return out, made.sum((-1, -2)), jnp.where(made > 0, 2 ** made, 0).sum((-1, -2))


def after(board):
    """All four moves at once: the new boards (4, 16), whether each changes anything, the sum of merged exponents and the points."""
    out, gain, pts = slide_j(board[LINES])
    new = jnp.zeros((4, C), jnp.int32).at[jnp.arange(4)[:, None, None], LINES].set(out)
    return new, (new != board).any(-1), gain, pts


def spawn(b, u, v):
    free = b == 0
    k = jnp.minimum(jnp.floor(u * free.sum()).astype(jnp.int32), free.sum() - 1)
    cell = jnp.argmax(jnp.cumsum(free) > k)
    return b.at[cell].set(jnp.where(v < 0.1, 2, 1)), cell


def reset(u):
    b = spawn(spawn(jnp.zeros(C, jnp.int32), u[0], u[1])[0], u[2], u[3])[0]
    z = jnp.int32(0)
    return State(b, after(b)[1], z, z, z, z)


def step(s, a, u):
    """u: two uniform numbers for the new tile. why: 0 playing, 1 full, 2 stuck, 3 cut at cfg cap. code: new tile cell + 16 * (exponent - 1), 255 if none."""
    new, ok, gain, pts = after(s.board)
    valid = ok[a]
    b, cell = spawn(new[a], u[0], u[1])
    b = jnp.where(valid, b, s.board)
    mask = after(b)[1]
    stall, steps = jnp.where(valid, 0, s.stall + 1), s.steps + 1
    why = jnp.select([valid & ~mask.any(), stall >= STALL, steps >= cfg["cap"]], [1, 2, 3], 0)
    base = {"log": gain[a], "score": pts[a] / 64.0, "moves": 1.0}[cfg["reward"]]
    r = cfg["scale"] * valid * base - cfg["invalid"] * ~valid - cfg["death"] * ((why == 1) | (why == 2))
    code = jnp.where(valid, cell + 16 * (b[cell] - 1), 255)
    return State(b, mask, s.score + valid * pts[a], s.moves + valid, steps, stall), r, why, code


def picture(s):
    """What the network sees: 4x4 pixels in 16 layers, one per tile value (layer 0 = empty, layer 11 = 2048)."""
    return jax.nn.one_hot(jnp.minimum(s.board, 15), 16, dtype=DTYPE).reshape(SIZE, SIZE, 16)


# ---------- the network ----------
def init(key):
    w, h, ks = cfg["width"], cfg["hidden"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * 16, w), 9 * 16, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, (2 / cfg["depth"]) ** 0.5) for i in range(1, cfg["depth"])}
    return p | {"mix": layer((w, 16), w, 2 ** 0.5), "d": layer((C * 16, h), C * 16, 2 ** 0.5), "pi": layer((h, 4), h, 0.01), "v": layer((h, 1), h, 1.0)}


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
    return (jnp.where(s.mask, logits, -1e9) if cfg["mask"] else logits), v


# ---------- learning: play, look at what went better or worse than expected, adjust ----------
def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        ka, ku = jax.random.split(k)
        logits, v = policy(p, s)
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        u = jax.random.uniform(ku, (N, 6))
        n, r, why, _ = jax.vmap(step)(s, a, u[:, :2])
        done = why > 0
        nxt = jax.tree.map(lambda f, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), f, x), jax.vmap(reset)(u[:, 2:]), n)
        return nxt, (s.board.astype(jnp.int8), s.mask, a.astype(jnp.uint8), lp, v, r, done, why.astype(jnp.uint8), n.score, n.moves, n.steps, n.board.max(-1))

    states, (B, M, A, LP, V, R, D, WHY, SC, MV, ST, TOP) = jax.lax.scan(play, states, jax.random.split(k, T))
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
        b, m, a, lp0, adv, ret, v0 = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        s = State(b.astype(jnp.int32), m, *(jnp.zeros(len(a), jnp.int32),) * 4)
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
        g = jax.grad(loss)(p, jax.tree.map(lambda x: x[:, idx], (B, M, A, LP, ADV, RET, V)))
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
    stats = jax.lax.psum(jnp.stack([Df.sum(), (SC * Df).sum(), (MV * Df).sum(), (TOP * Df).sum()] + [((TOP >= e) * Df).sum() for e in (9, 10, 11)]
                                   + [((ST - MV) * Df).sum(), (ST * Df).sum(), (WHY == 2).sum()]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, key, n, greedy):
    """n fresh games, each played to its end (or the cap). Keeps every move and new tile, so that any game can be replayed exactly."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(jax.random.uniform(k0, (n, 4)))
    first, z = s.board.astype(jnp.uint8), jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, corner, hist, key, t = c
        key, ka, ku = jax.random.split(key, 3)
        logits = policy(p, s)[0]
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w, code = jax.vmap(step)(s, a, jax.random.uniform(ku, (n, 2)))
        live = why == 0
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        hist = hist.at[:, :, t].set(jnp.stack([a, code]).astype(jnp.uint8))
        inc = (s.board[:, jnp.array(CORNERS)] == s.board.max(-1, keepdims=True)).any(-1)
        return s, jnp.where(live, w, why), corner + live * inc, hist, key, t + 1

    init_c = (s, z, z, jnp.zeros((2, n, cfg["cap"]), jnp.uint8), key, 0)
    s, why, corner, hist, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[5] < cfg["cap"]), body, init_c)
    top = s.board.max(-1)
    return dict(why=why, score=s.score, moves=s.moves, steps=s.steps, top=top, corner=corner, corner_end=(s.board[:, jnp.array(CORNERS)] == top[:, None]).any(-1),
                first=first, hist=hist)


def summary(r):
    sc, top, st = r["score"], r["top"], r["steps"]
    return dict(n=len(sc), mean=float(sc.mean()), median=float(np.median(sc)), p10=float(np.percentile(sc, 10)), p90=float(np.percentile(sc, 90)), best=int(sc.max()),
                moves=float(r["moves"].mean()), steps=float(st.mean()), wasted=float(1 - r["moves"].sum() / max(st.sum(), 1)),
                corner_end=float(r["corner_end"].mean()), corner_time=float(r["corner"].sum() / max(st.sum(), 1)),
                top={str(2 ** e): int((top == e).sum()) for e in range(1, 18) if (top == e).any()}, reach={str(2 ** e): float((top >= e).mean()) for e in range(7, 14)},
                why={w: int((r["why"] == i).sum()) for i, w in enumerate(["playing", "full", "stuck", "cut"]) if (r["why"] == i).any()})


def replay(first, moves, codes):
    """Plays a recorded exam game again on the reference rules. Returns the game and every board."""
    g = Game(-1, board=first.tolist())
    boards = [g.board[:]]
    for a, c in zip(moves.tolist(), codes.tolist()):
        g.step(NAMES[a], None if c == 255 else (c % 16, c // 16 + 1))
        boards.append(g.board[:])
    return g, boards


net_jit = jax.jit(net)


def onehot_np(board):
    return np.eye(16, dtype=np.float32)[np.minimum(np.array(board), 15)].reshape(SIZE, SIZE, 16)


def official(p, seeds, greedy=True):
    """The seeded games every player gets, on the reference rules. Returns one summary per game and every board of every game."""
    gs = [Game(s) for s in seeds]
    boards, mv = [[g.board[:]] for g in gs], [[] for _ in gs]
    rng = np.random.default_rng(0)
    while True:
        live = [i for i, g in enumerate(gs) if g.over is None and g.steps < cfg["cap"]]
        if not live:
            break
        x = np.zeros((len(gs), SIZE, SIZE, 16), np.float32)  # always the same batch size: one compile
        for i in live:
            x[i] = onehot_np(gs[i].board)
        l = np.asarray(net_jit(p, jnp.asarray(x, DTYPE))[0])
        if cfg["mask"]:
            l = np.where([[m in gs[i].legal() for m in NAMES] for i in range(len(gs))], l, -np.inf)
        a = l.argmax(1) if greedy else (l + rng.gumbel(size=l.shape)).argmax(1)
        for i in live:
            gs[i].step(NAMES[a[i]])
            boards[i].append(gs[i].board[:])
            mv[i].append(int(a[i]))
    rows = [dict(seed=g.seed, score=g.score, top=2 ** max(g.board), moves=g.moves, steps=g.steps, over=g.over or "cut", path="".join(NAMES[a][0] for a in m)) for g, m in zip(gs, mv)]
    arrays = dict(seeds=np.array(seeds, np.int32), steps=np.array([len(m) for m in mv], np.int32), scores=np.array([g.score for g in gs], np.int32),
                  moves=np.array([a for m in mv for a in m], np.uint8), boards=np.array([b for bs in boards for b in bs], np.uint8).reshape(-1, SIZE, SIZE))
    return rows, arrays


def selftest():
    """The fast game and the reference game must agree move by move, wasted moves included."""
    rng, js, jr = random.Random(1), jax.jit(step), jax.jit(reset)
    u = lambda last: jnp.array([(last[2] + 0.5) / last[3], 0.05 if last[1] == 2 else 0.5], jnp.float32)
    seen, made = {}, 0
    for seed in range(60):
        g0 = Game(seed, board=[0] * C)  # the same two starting tiles, one at a time, to read off the draws
        g0.spawn()
        u0 = u(g0.last)
        g0.spawn()
        g = Game(seed)
        s = jr(jnp.concatenate([u0, u(g0.last)]))
        assert np.asarray(s.board).tolist() == g.board, (seed, np.asarray(s.board).tolist(), g.board)
        while g.over is None and g.steps < min(3000, cfg["cap"] - 1):
            legal = g.legal()
            assert [m in legal for m in NAMES] == np.asarray(s.mask).tolist(), (seed, g.steps)
            a = NAMES.index(rng.choice(legal)) if rng.random() < (0.4 if seed % 3 == 0 else 0.97) else rng.randrange(4) if seed % 3 else 0
            moves = g.moves
            gained = g.step(NAMES[a])
            s, r, why, code = js(s, jnp.int32(a), u(g.last) if g.moves > moves else jnp.array([0.5, 0.5], jnp.float32))
            made += len(gained)
            want = {None: 0, "full": 1, "stuck": 2}[g.over]
            assert int(why) == want, (seed, g.steps, int(why), g.over)
            assert np.asarray(s.board).tolist() == g.board and int(s.score) == g.score and int(s.stall) == g.stall and int(s.moves) == g.moves, (seed, g.steps)
            if cfg["reward"] == "log":
                assert abs(float(r) - (cfg["scale"] * sum(gained) - cfg["invalid"] * (g.moves == moves) - cfg["death"] * (want > 0))) < 1e-4, (seed, g.steps, float(r), gained)
            if g.moves > moves:
                assert int(code) == g.last[0] + 16 * (g.last[1] - 1), (seed, g.steps)
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, "merges", made, flush=True)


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
    ST = jax.pmap(lambda k: jax.vmap(reset)(jax.random.uniform(k, (cfg["envs"], 4))))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    end = int(cfg["minutes"] * 60)
    marks = sorted(cfg["marks"] or {m for m in (0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 180, 240, 300) if m < end} | set(range(420, end, 120)) | {end})
    log, curve, clock, steps, games, per, best = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND, -1
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            P, OPT, ST, KEY, x = go(P, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", {k: cfg[k] for k in ("width", "depth", "hidden", "envs", "T", "minibatches", "epochs")}, DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k moves/s", flush=True)
        sys.exit()
    go(P, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], P)
            t = time.time()
            row, tag = dict(seconds=clock, steps=steps, games=games), f"{int(clock):05d}"
            for g in (True, False):
                r = jax.tree.map(np.asarray, exam(q, jax.random.PRNGKey(7), cfg["exam"] if marks else cfg["final_exam"], g))
                row["greedy" if g else "sampled"] = summary(r)
                i = int(r["score"].argmax())
                if r["score"][i] > best:  # a new best game: replay it on the reference rules and keep every board
                    best = int(r["score"][i])
                    n = int(r["steps"][i])
                    bg, bb = replay(r["first"][i], r["hist"][0, i, :n], r["hist"][1, i, :n])
                    assert bg.score == best, (bg.score, best)
                    np.savez_compressed(out / f"best_{tag}.npz", score=best, top=2 ** int(r["top"][i]), greedy=g, moves=r["hist"][0, i, :n], spawns=r["hist"][1, i, :n], boards=np.array(bb, np.uint8).reshape(-1, SIZE, SIZE))
                    row["best_game"] = dict(score=best, top=2 ** int(r["top"][i]), steps=n, greedy=g, file=f"best_{tag}.npz")
            row["official"], arrays = official(q, range(20))
            np.savez_compressed(out / f"official_{tag}.npz", **arrays)
            row["official_mean"] = float(np.mean([o["score"] for o in row["official"]]))
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            gr = row["greedy"]
            print(cfg["name"], f"{clock:7.0f}s {steps / 1e6:8.1f}M moves {games:9d} games | greedy mean {gr['mean']:.0f} best {gr['best']} 512+ {gr['reach']['512']:.2f} 1024+ {gr['reach']['1024']:.2f} 2048+ {gr['reach']['2048']:.2f}",
                  f"corner {gr['corner_end']:.2f} moves {gr['moves']:.0f} wasted {gr['wasted']:.2f} | sampled mean {row['sampled']['mean']:.0f} | official mean {row['official_mean']:.0f} top",
                  max(o["top"] for o in row["official"]), f"| best ever {best} | exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        P, OPT, ST, KEY, s = go(P, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        steps += per
        games += int(s[0])
        g = max(s[0], 1)
        curve.append([round(clock, 2), steps, games, round(float(s[1] / g), 1), round(float(s[2] / g), 1), round(float(s[3] / g), 3), round(float(s[4] / g), 4), round(float(s[5] / g), 4),
                      round(float(s[6] / g), 4), round(float(s[7] / max(s[8], 1)), 4), int(s[9])])
    print("done", cfg["name"], f"{steps / clock / 1e3:.0f}k moves/s", flush=True)
