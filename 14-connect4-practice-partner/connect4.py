"""A tiny network learns Connect Four by playing itself, starting from random numbers. PPO in plain JAX.
One network plays both sides. It sees the 6x7 board as a picture from the side to move: my pieces, their pieces, and a plane that says whether I moved first.
Full columns are masked out. At every mark it climbs a ladder: a random player, then alpha-beta searchers of depth 1..6, 100 games each
(50 seeded openings, each played once with the network moving first and once moving second).

`python connect4.py '{"name": "selfplay"}'` trains one run on the visible device(s). Without arguments it runs the PLAN, one lane per GPU.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

ROWS, COLS = 6, 7
CELLS = ROWS * COLS
OPENING = 4  # random plies that start every seeded game; X is to move after them
ORDER = (3, 2, 4, 1, 5, 0, 6)  # the searchers try the middle first and keep the first column with the best score
WIN, BIG = 10000, 1 << 20  # a win found with d plies of search left scores WIN + d; the heuristic stays far below WIN
# every line of four cells, as indices into the board read row by row from the top
WINDOWS = [[(r + i * dr) * COLS + c + i * dc for i in range(4)] for r in range(ROWS) for c in range(COLS)
           for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)) if 0 <= r + 3 * dr < ROWS and 0 <= c + 3 * dc < COLS]
assert len(WINDOWS) == 69
OUT = Path(os.environ.get("OUT", "/content/out"))
cfg = dict(name="run", opponent="self", minutes=20, width=64, depth=4, envs=4096, T=32, minibatches=8, epochs=2, gamma=0.99, lam=0.95,
           lr=(5e-4, 5e-5), ent=(0.02, 0.002), clip=0.2, opening=2, seed=0, load=None, dtype=None, bench=0, marks=None,
           games=100, depths=6, rival=4, official=20, chunk=25, cap=90, cross=12) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")


class Game:
    """The reference rules, also used for the seeded games and the language models.
    Columns are 0-6 from the left; a piece falls to the lowest empty cell of its column. X moves first. Four in a row (across, down or diagonal) wins; a full board is a draw.
    A seeded game starts with OPENING random plies drawn from the seed. `moves` holds every column played, opening included, as digits."""

    def __init__(self, seed=None, opening=OPENING):
        self.seed, self.board, self.moves, self.over, self.winner = seed, [["."] * COLS for _ in range(ROWS)], "", None, None
        if seed is not None:
            rng = random.Random(f"connect4/{seed}")
            for _ in range(opening):
                self.play(rng.choice(self.legal()))

    @property
    def turn(self):
        return "XO"[len(self.moves) % 2]

    def legal(self):
        return [c for c in range(COLS) if self.board[0][c] == "."]

    def play(self, c):
        assert self.over is None and self.board[0][c] == ".", (self.moves, c)
        me, r = self.turn, max(r for r in range(ROWS) if self.board[r][c] == ".")
        self.board[r][c] = me
        self.moves += str(c)
        flat = [x for row in self.board for x in row]
        if any(all(flat[i] == me for i in w) for w in WINDOWS):
            self.over, self.winner = "win", me
        elif len(self.moves) == CELLS:
            self.over = "draw"

    def relative(self):
        """The board from the side to move: +1 mine, -1 theirs, 0 empty, row by row from the top."""
        me = self.turn
        return [0 if x == "." else 1 if x == me else -1 for row in self.board for x in row]

    def text(self):
        return "\n".join(" ".join(row) for row in self.board) + "\n" + " ".join(map(str, range(COLS)))


# ---------- the searchers: plain negamax with alpha-beta on the relative board ----------
def heuristic(b):
    """Score for the side to move: open lines of four with 2 or 3 of my pieces count for me, the same for theirs against me, plus 3 per piece in the middle column."""
    s = 3 * sum(b[r * COLS + 3] for r in range(ROWS))
    for w in WINDOWS:
        m, t = sum(b[i] == 1 for i in w), sum(b[i] == -1 for i in w)
        if not t:
            s += (m == 2) * 2 + (m == 3) * 5
        if not m:
            s -= (t == 2) * 2 + (t == 3) * 5
    return s


def drop(b, c):
    for r in range(ROWS - 1, -1, -1):
        if b[r * COLS + c] == 0:
            nb = list(b)
            nb[r * COLS + c] = 1
            return nb
    return None


def four(b):
    return any(all(b[i] == 1 for i in w) for w in WINDOWS)


def child_score(b, plies, c, d, alpha, beta):
    nb = drop(b, c)
    if nb is None:
        return None
    if four(nb):
        return WIN + d
    if plies + 1 == CELLS:
        return 0
    return -negamax([-x for x in nb], plies + 1, d - 1, -beta, -alpha)


def negamax(b, plies, d, alpha, beta):
    if d == 0:
        return heuristic(b)
    best = -BIG
    for c in ORDER:
        s = child_score(b, plies, c, d, alpha, beta)
        if s is None:
            continue
        best, alpha = max(best, s), max(alpha, s)
        if alpha >= beta:
            break
    return best


def search(b, plies, d):
    """The column a depth-d searcher plays: the first one in ORDER with the best negamax score."""
    best, move = -BIG, None
    for c in ORDER:
        s = child_score(b, plies, c, d, best, BIG)
        if s is not None and s > best:
            best, move = s, c
    return move


# Each list runs one entry after the other on the same GPU.
PLAN = [
    [dict(name="selfplay", minutes=40), dict(name="pushover", opponent="random", minutes=12)],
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
import numpy as np

ND = jax.local_device_count()
JORDER = jnp.array(ORDER, jnp.int32)
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers


# ---------- the game, for one board; vmap makes thousands ----------
class State(NamedTuple):
    b: jnp.ndarray  # (42,) int8, +1 for the side to move
    plies: jnp.ndarray


def jdrop(b, c):
    n = (b[jnp.arange(ROWS) * COLS + c] != 0).sum()
    legal = n < ROWS
    return jnp.where(legal, b.at[jnp.maximum(ROWS - 1 - n, 0) * COLS + c].set(1), b), legal


def lines(p):
    """The sums over all 69 lines of four of a (42,) 0/1 board, from shifted slices (cheaper than gathers inside the search trees)."""
    g = p.astype(jnp.int32).reshape(ROWS, COLS)
    h = g[:, 0:4] + g[:, 1:5] + g[:, 2:6] + g[:, 3:7]
    v = g[0:3] + g[1:4] + g[2:5] + g[3:6]
    d = g[0:3, 0:4] + g[1:4, 1:5] + g[2:5, 2:6] + g[3:6, 3:7]
    a = g[0:3, 3:7] + g[1:4, 2:6] + g[2:5, 1:5] + g[3:6, 0:4]
    return jnp.concatenate([h.reshape(-1), v.reshape(-1), d.reshape(-1), a.reshape(-1)])


def jfour(b):
    return (lines(b == 1) == 4).any()


def step(s, a):
    """The side to move drops a piece in column a. Returns the next state (seen from the other side), won, draw."""
    nb, _ = jdrop(s.b, a)
    won, plies = jfour(nb), s.plies + 1
    return State(-nb, plies), won, ~won & (plies == CELLS)


def reset(key):
    """An empty board, then 0..opening random plies so that both colours and many lines get played."""
    k0, k1 = jax.random.split(key)
    s = State(jnp.zeros(CELLS, jnp.int8), jnp.int32(0))
    n = jax.random.randint(k0, (), 0, cfg["opening"] + 1)
    for i, k in enumerate(jax.random.split(k1, cfg["opening"])):
        t, _, _ = step(s, jax.random.randint(k, (), 0, COLS))  # an empty board after at most a few plies: every column is legal
        s = jax.tree.map(lambda x, y: jnp.where(i < n, y, x), s, t)
    return s


def picture(s):
    """What the network sees: 6x7 pixels in three layers. My pieces, their pieces, and all ones if I moved first."""
    b = s.b.reshape(ROWS, COLS)
    return jnp.stack([b == 1, b == -1, jnp.full((ROWS, COLS), s.plies % 2 == 0)], -1).astype(DTYPE)


def masked(logits, x):
    return jnp.where(x[:, 0, :, 0] + x[:, 0, :, 1] == 0, logits, -1e9)  # a column is full when its top cell holds a piece


# ---------- the searchers, all branches at once (the same scores as alpha-beta, which only skips branches) ----------
def jheuristic(b):
    m, t = lines(b == 1), lines(b == -1)
    s = jnp.where(t == 0, (m == 2) * 2 + (m == 3) * 5, 0) - jnp.where(m == 0, (t == 2) * 2 + (t == 3) * 5, 0)
    return s.sum() + 3 * b[3::COLS].astype(jnp.int32).sum()


def jscores(b, plies, d):
    def child(c):
        nb, legal = jdrop(b, c)
        sub = jheuristic(-nb) if d == 1 else jscores(-nb, plies + 1, d - 1).max()
        s = jnp.where(jfour(nb), WIN + d, jnp.where(plies + 1 == CELLS, 0, -sub))
        return jnp.where(legal, s, -BIG)

    return jax.vmap(child)(jnp.arange(COLS))


def jsearch(b, plies, d):
    return JORDER[jnp.argmax(jscores(b, plies, d)[JORDER])]


def search_batch(b, plies, d):
    """Depth-d moves for a batch of boards, in chunks so that the deepest trees fit in memory."""
    n = b.shape[0]
    ch = min(cfg["chunk"], n)
    pad = -n % ch
    bb, pp = jnp.concatenate([b, jnp.repeat(b[:1], pad, 0)]), jnp.concatenate([plies, jnp.repeat(plies[:1], pad)])
    m = jax.lax.map(lambda z: jax.vmap(jsearch, (0, 0, None))(z[0], z[1], d), (bb.reshape(-1, ch, CELLS), pp.reshape(-1, ch)))
    return m.reshape(-1)[:n]


# ---------- the network ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * 3, w), 9 * 3, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, 1.0) for i in range(1, cfg["depth"])}
    return p | {"mix": layer((w, 8), w, 2 ** 0.5), "d": layer((CELLS * 8, 128), CELLS * 8, 2 ** 0.5), "pi": layer((128, COLS), 128, 0.01), "v": layer((128, 1), 128, 1.0)}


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


# ---------- learning: play, look at what went better or worse than expected, adjust ----------
def ppo(p, x, a, lp0, adv, ret, v0, ent):
    logits, v = net(p, x)
    l = jax.nn.log_softmax(masked(logits, x))
    lp = jnp.take_along_axis(l, a[:, None].astype(jnp.int32), 1)[:, 0]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    ratio = jnp.exp(lp - lp0)
    pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg["clip"], 1 + cfg["clip"]) * adv).mean()
    vc = v0 + jnp.clip(v - v0, -cfg["clip"], cfg["clip"])
    vl = 0.5 * jnp.maximum((v - ret) ** 2, (vc - ret) ** 2).mean()
    return pg + 0.5 * vl + ent * (jnp.exp(l) * l).sum(-1).mean()


def gae(R, D, V, last):
    """In self-play the next position belongs to the opponent, so its value counts against the mover: sign -1."""
    sign = -1.0 if cfg["opponent"] == "self" else 1.0

    def back(c, x):
        adv, nv = c
        r, d, v = x
        delta = r + sign * cfg["gamma"] * nv * (1 - d) - v
        adv = delta + sign * cfg["gamma"] * cfg["lam"] * (1 - d) * adv
        return (adv, v), adv

    _, adv = jax.lax.scan(back, (jnp.zeros_like(last), last), (R, D, V), reverse=True)
    return adv, adv + V


def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)
    where = lambda m, a, b: jax.tree.map(lambda x, y: jnp.where(m.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)

    def play(s, k):
        ka, ko, kr = jax.random.split(k, 3)
        x = jax.vmap(picture)(s)
        logits, v = net(p, x)
        logits = masked(logits, x)
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        n, won, draw = jax.vmap(step)(s, a)
        r, done, first = won.astype(jnp.float32), won | draw, won & (s.plies % 2 == 0)
        if cfg["opponent"] == "random":  # the other side picks any legal column
            o = jax.random.categorical(ko, jnp.where(n.b[:, :COLS] == 0, 0.0, -1e9))
            n2, won2, draw2 = jax.vmap(step)(n, o)
            lost = won2 & ~done
            r, first = r - lost, won  # in this run `first` counts the learner's wins
            draw = draw | (draw2 & ~done)
            n, done = where(done, n, n2), done | won2 | draw2
        fresh = jax.vmap(reset)(jax.random.split(kr, N))
        return where(done, fresh, n), (s.b, s.plies.astype(jnp.uint8), a.astype(jnp.uint8), lp, v, r, done, first, draw, n.plies)

    states, (B, PL, A, LP, V, R, D, F, DR, NP) = jax.lax.scan(play, states, jax.random.split(k, T))
    last = net(p, jax.vmap(picture)(states))[1]
    ADV, RET = gae(R, D.astype(jnp.float32), V, last)

    def loss(p, b):
        bb, pl, a, lp, adv, ret, v = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        return UP * ppo(p, jax.vmap(picture)(State(bb, pl.astype(jnp.int32))), a, lp, adv, ret, v, ent)

    def update(carry, idx):
        p, (mo, nu, t) = carry
        g = jax.grad(loss)(p, jax.tree.map(lambda x: x[:, idx], (B, PL, A, LP, ADV, RET, V)))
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
    stats = jax.lax.psum(jnp.stack([D.sum(), (F & D).sum(), (DR & D).sum(), (NP * D).sum()]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


# ---------- matches: any two players from given positions ----------
def choose(kind, p, b, plies, key):
    if kind[0] == "d":
        return search_batch(b, plies, int(kind[1:]))
    x = jax.vmap(picture)(State(b, plies))
    if kind == "random":
        return jax.random.categorical(key, jnp.where(b[:, :COLS] == 0, 0.0, -1e9))
    logits = masked(net(p, x)[0], x)
    return jnp.argmax(logits, 1) if kind == "net" else jax.random.categorical(key, logits)


@functools.partial(jax.jit, static_argnums=(0, 1))
def duel(ka, kb, pa, pb, b0, p0, afirst, key):
    """Games from the given positions; A is to move where afirst. Kinds: "net" (greedy), "sample", "random", "d1".."d6".
    Returns the result for A (+1 win, 0 draw, -1 loss), the plies played after the start, and every column played (CELLS, n), -1 once over."""
    n = b0.shape[0]

    def f(c, k):
        b, plies, over, res = c
        k1, k2 = jax.random.split(k)
        turn_a = ((plies - p0) % 2 == 0) == afirst
        m = jnp.where(turn_a, choose(ka, pa, b, plies, k1), choose(kb, pb, b, plies, k2))
        s, won, draw = jax.vmap(step)(State(b, plies), m)
        live = ~over
        res = jnp.where(live & won, jnp.where(turn_a, 1, -1), res)
        return (jnp.where(live[:, None], s.b, b), jnp.where(live, s.plies, plies), over | won | draw, res), jnp.where(live, m, -1)

    (_, plies, _, res), moves = jax.lax.scan(f, (b0, p0, jnp.zeros(n, bool), jnp.zeros(n, jnp.int32)), jax.random.split(key, CELLS))
    return res, plies - p0, moves


net_jit = jax.jit(net)
search_jit = jax.jit(search_batch, static_argnums=2)


def openings(n):
    """n games: seeded openings 0 .. n/2-1, each once with A moving first (X) and once with A moving second (O)."""
    gs = [Game(s) for s in range(n // 2)]
    b = np.array([g.relative() for g in gs for _ in (0, 1)], np.int8)
    pl = np.array([len(g.moves) for g in gs for _ in (0, 1)], np.int32)
    return jnp.asarray(b), jnp.asarray(pl), jnp.asarray(np.array([True, False] * (n // 2)))


def summary(res, ln, af):
    res, ln, af = map(np.asarray, (res, ln, af))
    return dict(win=float((res == 1).mean()), draw=float((res == 0).mean()), loss=float((res == -1).mean()),
                win_first=float((res[af] == 1).mean()), win_second=float((res[~af] == 1).mean()), plies=float(ln.mean()))


def picture_np(g):
    b = np.array(g.relative(), np.int8).reshape(ROWS, COLS)
    return np.stack([b == 1, b == -1, np.full((ROWS, COLS), len(g.moves) % 2 == 0)], -1).astype(np.float32)


def official(q, seeds, rival):
    """The seeded games every player gets, on the reference rules. rival "self": the network plays both sides; "d4": the network is X on even seeds, O on odd ones.
    For every network move it also stores what it thought: the chances it gave each column and the value it saw (from its own side, -1 .. 1)."""
    gs = [Game(s) for s in seeds]
    side = ["XO" if rival == "self" else "XO"[s % 2] for s in seeds]
    seen = [[] for _ in seeds]
    n = len(gs)
    pad = lambda x: np.concatenate([x, np.repeat(x[:1], n - len(x), 0)])
    while any(g.over is None for g in gs):
        live = [i for i, g in enumerate(gs) if g.over is None]
        mine = [i for i in live if gs[i].turn in side[i]]
        rest = [i for i in live if gs[i].turn not in side[i]]
        if mine:
            x = pad(np.stack([picture_np(gs[i]) for i in mine]))
            logits, v = map(np.asarray, net_jit(q, jnp.asarray(x, DTYPE)))
            logits = np.where(x[:, 0, :, 0] + x[:, 0, :, 1] == 0, logits, -np.inf)
            pr = np.exp(logits - logits.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            for j, i in enumerate(mine):
                seen[i].append(dict(ply=len(gs[i].moves), p=[round(float(z), 3) for z in pr[j]], v=round(float(v[j]), 3)))
                gs[i].play(int(np.argmax(logits[j])))
        if rest:
            b = pad(np.array([gs[i].relative() for i in rest], np.int8))
            pl = pad(np.array([len(gs[i].moves) for i in rest], np.int32))
            mv = np.asarray(search_jit(jnp.asarray(b), jnp.asarray(pl), int(rival[1:])))
            for j, i in enumerate(rest):
                gs[i].play(int(mv[j]))
    return [dict(seed=g.seed, net=s, moves=g.moves, over=g.over, winner=g.winner, plies=len(g.moves), thought=t) for g, s, t in zip(gs, side, seen)]


def selftest():
    """The fast game and the reference game must agree ply by ply, and the fast searchers must pick the reference alpha-beta's column."""
    rng, js = random.Random(1), jax.jit(step)
    seen, spots = {}, []
    for seed in range(60):
        g = Game(seed)
        s = State(jnp.array(g.relative(), jnp.int8), jnp.int32(len(g.moves)))
        while g.over is None:
            if rng.random() < 0.15:
                spots.append((g.relative(), len(g.moves)))
            calm = [c for c in g.legal() if not four(drop(g.relative(), c))]  # odd seeds avoid making four, so that full-board draws get tested too
            c = rng.choice(calm if seed % 2 and calm else g.legal())
            g.play(c)
            s, won, draw = js(s, jnp.int32(c))
            assert bool(won) == (g.over == "win") and bool(draw) == (g.over == "draw"), (seed, g.moves)
            if g.over is None:
                assert np.asarray(s.b).tolist() == g.relative() and int(s.plies) == len(g.moves), (seed, g.moves)
        seen[g.over] = seen.get(g.over, 0) + 1
    jh = jax.jit(jheuristic)
    for b, _ in spots[:200]:
        assert int(jh(jnp.array(b, jnp.int8))) == heuristic(b), b
    checked = {}
    for d in range(1, cfg["depths"] + 1):
        pos = spots[:12] if d <= 4 else spots[:6]
        b, pl = jnp.array([z[0] for z in pos], jnp.int8), jnp.array([z[1] for z in pos], jnp.int32)
        got = np.asarray(search_jit(b, pl, d)).tolist()
        assert got == [search(z[0], z[1], d) for z in pos], (d, got)
        checked[d] = len(pos)
    print("self test passed", seen, "searchers checked", checked, flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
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
    log, curve, clock, plies, games, per = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            PP, OPT, ST, KEY, x = go(PP, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k plies/s", flush=True)
        sys.exit()
    go(PP, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    OB, OP, OF = openings(cfg["games"])
    rungs = ["random"] + [f"d{d}" for d in range(1, cfg["depths"] + 1)]
    rival = f"d{min(cfg['rival'], cfg['depths'])}"
    t = time.time()
    for r in rungs:  # compile every rung once, outside the clock and before the exam time cap starts counting
        duel("net", r, P, P, OB, OP, OF, jax.random.PRNGKey(0))[0].block_until_ready()
    official(P, range(cfg["official"]), rival)
    print("ladder compiled", f"{time.time() - t:.0f}s", flush=True)
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], PP)
            t = time.time()
            row = dict(seconds=clock, plies=plies, games=games, ladder={})
            for r in rungs:  # the ladder, bottom to top; rungs past the time cap are skipped (None)
                row["ladder"][r] = summary(*duel("net", r, q, q, OB, OP, OF, jax.random.PRNGKey(7))[:2], OF) if time.time() - t < cfg["cap"] else None
            row["official"] = {f"vs_{rival}": official(q, range(cfg["official"]), rival), "self": official(q, range(cfg["official"]), "self")}
            row["exam_seconds"] = round(time.time() - t, 1)
            tag = f"{int(clock):05d}"
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            vs = row["official"][f"vs_{rival}"]
            print(cfg["name"], f"{clock:7.0f}s {plies / 1e6:8.1f}M plies {games:9d} games | wins", " ".join(f"{r} {row['ladder'][r]['win']:.2f}" if row["ladder"][r] else f"{r} -" for r in rungs),
                  f"| length {row['ladder']['random']['plies']:.1f} | official vs {rival}", sum(g["winner"] == g["net"] for g in vs), "/", len(vs), f"| exam {row['exam_seconds']:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        PP, OPT, ST, KEY, s = go(PP, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        plies += per
        games += int(s[0])
        # seconds, plies, games finished, share won by X (pushover: by the learner), share drawn, mean game length
        curve.append([round(clock, 2), plies, games, round(float(s[1] / max(s[0], 1)), 4), round(float(s[2] / max(s[0], 1)), 4), round(float(s[3] / max(s[0], 1)), 2)])
    nets = sorted(out.glob("net_0*.pkl"))
    nets = [nets[round(i * (len(nets) - 1) / (cfg["cross"] - 1))] for i in range(cfg["cross"])] if len(nets) > cfg["cross"] else nets
    if len(nets) > 1:  # old self against new self: every saved network against every other, 50 openings x both colours
        Q = [pickle.load(open(n, "rb")) for n in nets]
        grid = [[float((np.asarray(duel("net", "net", a, b, OB, OP, OF, jax.random.PRNGKey(11))[0]) + 1).mean() / 2) for b in Q] for a in Q]
        (out / "cross.json").write_text(json.dumps(dict(nets=[n.stem for n in nets], score=grid)))
        print("cross play saved", len(nets), flush=True)
    print("done", cfg["name"], f"{plies / clock / 1e3:.0f}k plies/s", flush=True)
