"""Federated Snake: eight tiny AIs each learn on their own phone and never share a single game. Can they still teach each other?

Eight clients play Snake (10x10, the rules of video 4), each on its own boards, and a client's apples only ever appear in its own slice
of the board (eight pizza slices around the centre). cfg "mode":
  alone   every client learns only from its own games; nothing is ever sent
  pooled  the gradients of all clients are averaged at every update: one model that learns from everyone's games (the upper bound)
  fedavg  every client learns alone for `local` iterations, then the server replaces all weights by their average, and again
Every run trains for the same number of seconds. All clients start from the same random network.

`python fed.py '{"name": "x", "mode": "fedavg", "local": 4}'` trains one run on the visible device(s).
Without arguments it times both convolution codes, then trains the runs in PLAN one after the other.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

SIZE, HUNGER, CLIENTS = 10, 100, 8
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
NAMES = list(MOVES)
OUT = Path(os.environ.get("OUT", "/content/out"))
SLICES = ["ENE", "NNE", "NNW", "WNW", "WSW", "SSW", "SSE", "ESE"]  # counterclockwise from east


def slice_of(x, y):
    """Eight slices cut along the two axes and the two diagonals through the centre. A cell on a diagonal belongs to the flatter
    slice when its ring (0 = innermost) is even, to the steeper one when it is odd: 13 or 12 cells per slice."""
    dx, dy = x - 4.5, 4.5 - y
    flat = abs(dx) > abs(dy) or (abs(dx) == abs(dy) and int(abs(dx)) % 2 == 0)
    q = (0 if dx > 0 else 1) if dy > 0 else (2 if dx < 0 else 3)  # NE, NW, SW, SE
    return [(0, 1), (3, 2), (4, 5), (7, 6)][q][0 if flat else 1]


REGIONS = [frozenset((x, y) for y in range(SIZE) for x in range(SIZE) if slice_of(x, y) == r) for r in range(CLIENTS)]


class Game:  # same rules as llm/snake.py and video 4; with a region, the apple is the first free cell of the shuffle inside the region
    def __init__(self, seed, region=None):
        self.seed, self.region, self.snake = seed, region, [(4, 5), (3, 5), (2, 5)]
        self.score = self.steps = self.hungry = 0
        self.over = None
        self.apple = self._apple()

    def _apple(self):
        cells = [(x, y) for y in range(SIZE) for x in range(SIZE)]
        random.Random(f"{self.seed}/{self.score}").shuffle(cells)
        taken = set(self.snake)
        free = [c for c in cells if c not in taken]
        inside = [c for c in free if c in REGIONS[self.region]] if self.region is not None else free
        return (inside or free or [None])[0]

    def step(self, move):
        dx, dy = MOVES[move]
        head = (self.snake[0][0] + dx, self.snake[0][1] + dy)
        self.steps += 1
        if not (0 <= head[0] < SIZE and 0 <= head[1] < SIZE):
            self.over = "wall"
            return False
        eat = head == self.apple
        body = self.snake if eat else self.snake[:-1]
        if head in body:
            self.over = "body"
            return False
        self.snake = [head] + body
        self.hungry = 0 if eat else self.hungry + 1
        if eat:
            self.score += 1
            self.apple = self._apple()
            if self.apple is None:
                self.over = "full"
        elif self.hungry >= HUNGER:
            self.over = "hunger"
        return eat


# Run one after the other on one GPU. Same training seconds for every run.
PLAN = [
    dict(name="alone", mode="alone"),
    dict(name="pooled", mode="pooled"),
    dict(name="fedavg_4", mode="fedavg", local=4, probe=32),
    dict(name="fedavg_128", mode="fedavg", local=128, probe=1),
    dict(name="fedprox_128", mode="fedavg", local=128, probe=1, prox=0.1),
]

if __name__ == "__main__" and len(sys.argv) == 1:
    import shutil
    me = __file__
    n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()) if shutil.which("nvidia-smi") else 0
    print("GPUs", n, flush=True)
    if n and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    speed = {}
    for conv in (0, 1):  # a 3x3 convolution with a different kernel per client: as a grouped convolution, or as shifts plus a batched matrix product
        r = subprocess.run([sys.executable, me, json.dumps(dict(name="bench", bench=4, conv=conv))], capture_output=True, text=True)
        lines = [l for l in r.stdout.splitlines() if l.startswith("bench")]
        print(*lines, r.stderr[-1500:] if r.returncode else "", sep="\n", flush=True)
        speed[conv] = float(lines[-1].split()[-3]) if lines else 0.0
    conv = max(speed, key=speed.get)
    print("conv", conv, speed, flush=True)
    codes = [subprocess.run([sys.executable, me, json.dumps(c | dict(conv=conv))]).returncode for c in PLAN]
    print("exit codes", codes, flush=True)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp
import numpy as np

cfg = dict(name="run", mode="fedavg", local=4, probe=1, adam="keep", prox=0.0, weights=None, death=1.0, win=5.0, minutes=12, width=32, depth=4,
           envs=1024, T=32, minibatches=8, epochs=2, gamma=0.995, lam=0.95, lr=(5e-4, 3e-5), ent=(0.05, 0.002), clip=0.2, scale=0.2, seed=0,
           exam=512, marks=None, dtype=None, bench=0, conv=1) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
assert cfg["mode"] in ("alone", "pooled", "fedavg") and cfg["adam"] in ("keep", "reset", "avg"), cfg
C = SIZE * SIZE
ND = max(d for d in range(1, jax.local_device_count() + 1) if CLIENTS % d == 0)  # devices; the clients are split evenly over them
K, DEVS = CLIENTS // ND, jax.local_devices()[:ND]
DELTA = jnp.array([[dy, dx] for dx, dy in MOVES.values()])
LIMIT = HUNGER
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
START = jnp.zeros(C, jnp.int32).at[jnp.array([54, 53, 52])].set(jnp.array([3, 2, 1]))
MASK = np.zeros((CLIENTS, C), bool)  # MASK[r, y * SIZE + x]: may an apple of client r appear here
for r, cells in enumerate(REGIONS):
    for x, y in cells:
        MASK[r, y * SIZE + x] = True
ALL = np.ones(C, bool)
WHY = ["cut", "wall", "body", "hunger", "full"]
MAXMOVES = 10000  # no game can last longer: 97 apples, at most 100 moves each


def ranks(seeds):
    """rank[i, score, cell]: where the cell sits in the shuffle that places the apple of game seeds[i] after `score` apples."""
    out = np.zeros((len(seeds), C - 2, C), np.int32)
    for i, s in enumerate(seeds):
        for k in range(C - 2):
            cells = [(x, y) for y in range(SIZE) for x in range(SIZE)]
            random.Random(f"{s}/{k}").shuffle(cells)
            out[i, k, [y * SIZE + x for x, y in cells]] = np.arange(C)
    return out


# ---------- the game, for one board; vmap makes thousands ----------
class State(NamedTuple):
    life: jnp.ndarray  # moves until each body cell is free again: the head holds the length, the tail end holds 1
    head: jnp.ndarray
    apple: jnp.ndarray
    length: jnp.ndarray
    hungry: jnp.ndarray
    steps: jnp.ndarray


def spawn(u, life, mask):
    """A random free cell inside the mask; a random free cell anywhere if the snake covers the whole region."""
    free = life == 0
    ok = free & mask
    ok = jnp.where(ok.any(), ok, free)
    return jnp.argmax(jnp.cumsum(ok) > jnp.floor(u * ok.sum()).astype(jnp.int32))


def first(rank, life, mask):
    """The reference Game's apple: the first free cell of the seeded shuffle, inside the mask if it can be."""
    free = life == 0
    ok = free & mask
    ok = jnp.where(ok.any(), ok, free)
    return jnp.argmin(jnp.where(ok, rank, 2 * C))


def rolled(u, mask):
    return lambda life, length: spawn(u, life, mask)


def seeded(rank, mask):
    return lambda life, length: first(rank[length - 3], life, mask)


def reset(pick):
    i = lambda v: jnp.array(v, jnp.int32)
    return State(START, i(54), pick(START, i(3)).astype(jnp.int32), i(3), i(0), i(0))


def step(s, a, pick):
    r, c = s.head // SIZE + DELTA[a, 0], s.head % SIZE + DELTA[a, 1]
    out = (r < 0) | (r >= SIZE) | (c < 0) | (c >= SIZE)
    new = jnp.clip(r, 0, SIZE - 1) * SIZE + jnp.clip(c, 0, SIZE - 1)
    at = jnp.arange(C) == new
    eat = ~out & (new == s.apple)
    life = jnp.where(eat, s.life, jnp.maximum(s.life - 1, 0))
    body = ~out & (at & (life > 0)).any()
    dead = out | body
    length = s.length + eat
    life = jnp.where(at & ~dead, length, life)
    hungry = jnp.where(eat, 0, s.hungry + 1)
    full = eat & (length == C)
    starve = ~dead & ~eat & (hungry >= LIMIT)
    apple = jnp.where(eat & ~full, pick(life, length), s.apple).astype(jnp.int32)
    reward = eat * 1.0 - cfg["death"] * (dead | starve) + cfg["win"] * full
    why = jnp.select([out, body, starve, full], [1, 2, 3, 4], 0)  # 0 = still playing
    return State(life, new, apple, length, hungry, s.steps + 1), reward, why


def picture(s):
    """What the network sees: 10x10 pixels. Red = apple, fading while the snake gets hungry. Green = body, bright at the head and dark at the tail. Blue = head."""
    hot = lambda i: jnp.arange(C) == i
    return jnp.stack([hot(s.apple) * (1 - 0.9 * s.hungry / LIMIT), s.life / s.length, hot(s.head)], -1).reshape(SIZE, SIZE, 3).astype(DTYPE)


def where(done, a, b):
    return jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), a, b)


# ---------- the network (the one of video 4) ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((27, w), 27, 2 ** 0.5)}
    for i in range(1, cfg["depth"]):
        p[f"c{i}"] = layer((9 * w, w), 9 * w, (2 / cfg["depth"]) ** 0.5)
    return p | {"mix": layer((w, 8), w, 2 ** 0.5), "d": layer((C * 8, 128), C * 8, 2 ** 0.5), "pi": layer((128, 4), 128, 0.01), "v": layer((128, 1), 128, 1.0)}


def dense(x, wb):
    return x @ wb[0].astype(DTYPE) + wb[1].astype(DTYPE)


def look(x):
    """Every cell gets the values of its 3x3 neighbourhood. A 3x3 convolution is this plus one matrix product."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    return jnp.concatenate([x[:, i:i + SIZE, j:j + SIZE] for i in range(3) for j in range(3)], -1)


def conv3(x, wb):
    if not cfg["conv"]:
        return dense(look(x), wb)
    return jax.lax.conv_general_dilated(x, wb[0].reshape(3, 3, x.shape[-1], -1).astype(DTYPE), (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + wb[1].astype(DTYPE)


def net(p, x):
    x = jax.nn.relu(conv3(x, p["c0"]))
    for i in range(1, cfg["depth"]):
        x = x + jax.nn.relu(conv3(x, p[f"c{i}"]))
    x = jax.nn.relu(dense(x, p["mix"])).reshape(x.shape[0], -1)
    x = jax.nn.relu(dense(x, p["d"]))
    return dense(x, p["pi"]).astype(jnp.float32), dense(x, p["v"])[:, 0].astype(jnp.float32)


# ---------- learning, for one client; vmap over the client axis "d", pmap over the device axis "p" ----------
def iterate(p, opt, states, key, lr, ent, mask, anchor):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(carry, k):
        s = carry
        ka, ku = jax.random.split(k)
        logits, v = net(p, jax.vmap(picture)(s))
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        u = jax.random.uniform(ku, (2, N))
        n, r, why = jax.vmap(lambda s, a, u: step(s, a, rolled(u, mask)))(s, a, u[0])
        done = why > 0
        nxt = where(done, jax.vmap(lambda u: reset(rolled(u, mask)))(u[1]), n)
        small = s._replace(life=s.life.astype(jnp.uint8))
        return nxt, (small, a.astype(jnp.uint8), lp, v, r * cfg["scale"], done, why.astype(jnp.uint8), n.length - 3, n.steps)

    states, (S, A, LP, V, R, D, WHY_, SC, ST) = jax.lax.scan(play, states, jax.random.split(k, T))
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
        s, a, lp0, adv, ret, v0 = b
        f = lambda x: x.reshape((-1,) + x.shape[2:])
        s, a, lp0, adv, ret, v0 = jax.tree.map(f, (s, a, lp0, adv, ret, v0))
        s = s._replace(life=s.life.astype(jnp.int32))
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
        if cfg["mode"] == "pooled":  # every client gets the average gradient of all clients
            g = jax.lax.pmean(g, ("p", "d"))
        g = jax.tree.map(lambda x: x / UP, g)
        norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g)))
        g = jax.tree.map(lambda x: x * jnp.minimum(1.0, 0.5 / (norm + 1e-8)), g)
        if cfg["prox"]:  # FedProx: a spring that pulls the client back towards the last global model
            g = jax.tree.map(lambda g, p, a: g + cfg["prox"] * (p - a), g, p, anchor)
        t = t + 1
        m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g)
        n = jax.tree.map(lambda n, g: 0.999 * n + 0.001 * g * g, n, g)
        p = jax.tree.map(lambda p, m, n: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(n / (1 - 0.999 ** t)) + 1e-5), p, m, n)
        return (p, (m, n, t)), None

    key, k = jax.random.split(key)
    idx = jnp.concatenate([jax.random.permutation(q, N).reshape(cfg["minibatches"], -1) for q in jax.random.split(k, cfg["epochs"])])
    (p, opt), _ = jax.lax.scan(update, (p, opt), idx)
    stats = jnp.stack([D.sum(), (SC * D).sum(), (ST * D).sum()] + [(WHY_ == i).sum() for i in (1, 2, 3, 4)]).astype(jnp.float32)
    return p, opt, states, key, stats


def server(p, opt, w):
    """FedAvg: every client sends its weights, gets back the (weighted) average. Also: how far each client had drifted from it."""
    tot = jax.lax.psum(w, ("p", "d"))
    mean = lambda x: jax.lax.psum(x * w, ("p", "d")) / tot
    g = jax.tree.map(mean, p)
    drift = jnp.sqrt(sum(((a - b) ** 2).sum() for a, b in zip(jax.tree.leaves(p), jax.tree.leaves(g))))
    m, n, t = opt
    if cfg["adam"] == "reset":
        opt = (jax.tree.map(jnp.zeros_like, m), jax.tree.map(jnp.zeros_like, n), jnp.zeros_like(t))
    elif cfg["adam"] == "avg":
        opt = (jax.tree.map(mean, m), jax.tree.map(mean, n), t)
    return g, opt, drift


def exam(p, key, n, greedy, mask):
    """n fresh games, each played to its end, apples inside the mask."""
    k0, key = jax.random.split(key)
    s = jax.vmap(lambda u: reset(rolled(u, mask)))(jax.random.uniform(k0, (n,)))
    z = jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, score, steps, key, t = c
        key, ka, ku = jax.random.split(key, 3)
        logits, _ = net(p, jax.vmap(picture)(s))
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w = jax.vmap(lambda s, a, u: step(s, a, rolled(u, mask)))(s, a, jax.random.uniform(ku, (n,)))
        live = why == 0
        s = where(live, nx, s)
        return s, jnp.where(live, w, why), jnp.where(live, nx.length - 3, score), jnp.where(live, nx.steps, steps), key, t + 1

    _, why, score, steps, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[5] < 12000), body, (s, z, z, z, key, 0))
    return why, score, steps


@functools.partial(jax.jit, static_argnums=(2, 3))
def exams(P, key, n, greedy, M):
    """The same exam for a stack of (network, apple mask) pairs."""
    return jax.vmap(lambda p, m: exam(p, key, n, greedy, m))(P, M)


def official(p, rank, mask):
    """The seeded games of the reference Game, greedy, all at once. rank: ranks(seeds)."""
    n = rank.shape[0]
    s = jax.vmap(lambda r: reset(seeded(r, mask)))(rank)
    z = jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, mv, t = c
        a = jnp.argmax(net(p, jax.vmap(picture)(s))[0], 1)
        nx, _, w = jax.vmap(lambda s, a, r: step(s, a, seeded(r, mask)))(s, a, rank)
        live = why == 0
        mv = jax.lax.dynamic_update_slice(mv, jnp.where(live, a, 4).astype(jnp.uint8)[:, None], (0, t))
        return where(live, nx, s), jnp.where(live, w, why), mv, t + 1

    s, why, mv, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[3] < MAXMOVES), body, (s, z, jnp.full((n, MAXMOVES), 4, jnp.uint8), 0))
    return why, s.length - 3, s.steps, mv


officials = jax.jit(jax.vmap(official, in_axes=(0, None, 0)))


def replay(game):
    """Play the stored moves through the reference Game; True if it ends the same way."""
    g = Game(game["seed"], game["region"])
    for m in game["moves"]:
        if g.over:
            return False
        g.step({"U": "UP", "D": "DOWN", "L": "LEFT", "R": "RIGHT"}[m])
    return (g.over, g.score, g.steps) == (game["over"], game["score"], game["steps"])


SEEDS = list(range(20))
RANK = ranks(SEEDS)
# every evaluation looks at the same 25 (network, apples) pairs: client i in its own slice (8), client i on the whole board (8),
# the global model on the whole board (1), the global model in slice r (8)
EREG = list(range(CLIENTS)) + [None] * (CLIENTS + 1) + list(range(CLIENTS))
EMASK = np.stack([ALL if r is None else MASK[r] for r in EREG])


def stack25(cl, gl):
    return jax.tree.map(lambda c, g: np.concatenate([c, c, np.broadcast_to(g, (CLIENTS + 1,) + g.shape)]), cl, gl)


def evaluate(cl, gl, check):
    """Exams and official games of the 25 pairs. cl: the clients' weights [8, ...]; gl: the global weights."""
    P = stack25(cl, gl)
    why, sc, stp = map(np.asarray, exams(P, jax.random.PRNGKey(7), cfg["exam"], True, EMASK))
    ow, osc, ost, omv = map(np.asarray, officials(P, RANK, EMASK))
    res, bad = [], 0
    for j, reg in enumerate(EREG):
        games = [dict(seed=s, region=reg, score=int(osc[j, i]), over=WHY[ow[j, i]], steps=int(ost[j, i]), moves=omv[j, i, :ost[j, i]].tobytes().translate(LETTER).decode()) for i, s in enumerate(SEEDS)]
        if check or j == 2 * CLIENTS:
            bad += sum(not replay(g) for g in games)
        res.append(dict(region=reg, exam=dict(mean=float(sc[j].mean()), median=float(np.median(sc[j])), p10=float(np.percentile(sc[j], 10)), best=int(sc[j].max()), steps=float(stp[j].mean()),
                                               why={n: int((why[j] == i).sum()) for i, n in enumerate(WHY) if (why[j] == i).any()}), official=games, official_mean=float(np.mean([g["score"] for g in games]))))
    return res, bad


LETTER = bytes.maketrans(bytes([0, 1, 2, 3]), b"UDLR")


def selftest(p):
    """The fast game and the reference game must agree move by move, with and without regions; apples must stay in their region."""
    assert sorted(c for r in REGIONS for c in r) == [(x, y) for x in range(SIZE) for y in range(SIZE)] and min(map(len, REGIONS)) >= 12
    js = jax.jit(lambda s, a, rank, mask: step(s, a, seeded(rank, mask))[::2])
    jr = jax.jit(lambda rank, mask: reset(seeded(rank, mask)))
    rng, seen = random.Random(1), {}
    games = [(s, None) for s in range(60)] + [(s, r) for r in range(CLIENTS) for s in range(6)]
    rk = ranks(range(60))
    for seed, reg in games:
        g, mask = Game(seed, reg), ALL if reg is None else MASK[reg]
        s = jr(rk[seed], mask)
        while g.over is None and g.steps < 400:
            assert int(s.apple) == g.apple[1] * SIZE + g.apple[0], (seed, reg, g.steps)
            safe = []
            for i, (dx, dy) in enumerate(MOVES.values()):
                h = (g.snake[0][0] + dx, g.snake[0][1] + dy)
                if 0 <= h[0] < SIZE and 0 <= h[1] < SIZE and h not in g.snake[:-1]:
                    safe.append((abs(h[0] - g.apple[0]) + abs(h[1] - g.apple[1]) if seed % 3 else rng.random(), i))
            a = min(safe)[1] if safe and rng.random() > 0.01 else rng.randrange(4)
            if g.step(NAMES[a]) and g.over is None:  # a new apple: inside the slice unless the snake covers all of it
                assert reg is None or g.apple in REGIONS[reg] or REGIONS[reg] <= set(g.snake), (seed, reg, g.steps)
            s, why = js(s, a, rk[seed], mask)
            assert {0: None, 1: "wall", 2: "body", 3: "hunger", 4: "full"}[int(why)] == g.over, (seed, reg, g.steps, int(why), g.over)
            if g.over is None:
                life = np.zeros(C, int)
                for j, (x, y) in enumerate(g.snake):
                    life[y * SIZE + x] = len(g.snake) - j
                assert (np.asarray(s.life) == life).all() and int(s.hungry) == g.hungry, (seed, reg, g.steps)
        seen[g.over] = seen.get(g.over, 0) + 1
    # training apples: on an empty board every cell of the slice and nothing else; on crowded boards only free cells of the slice,
    # anywhere free once the slice is covered
    sp = jax.jit(jax.vmap(spawn, in_axes=(0, 0, None)))
    key = jax.random.PRNGKey(5)
    for r in range(CLIENTS):
        k1, k2, k3, key = jax.random.split(key, 4)
        cells = np.asarray(sp(jax.random.uniform(k1, (4000,)), jnp.zeros((4000, C), jnp.int32), MASK[r]))
        assert set(cells.tolist()) == set(np.flatnonzero(MASK[r]).tolist()), r
        life = np.asarray(jax.random.uniform(k2, (4000, C)) < jnp.linspace(0, 1, 4000)[:, None]).astype(np.int32)
        life[:200] = MASK[r]  # slice fully covered, the rest free
        cells = np.asarray(sp(jax.random.uniform(k3, (4000,)), life, MASK[r]))
        room = (MASK[r] & (life == 0)).any(1)
        hit = life[np.arange(4000), cells] == 0
        assert (hit | ((life != 0).all(1))).all() and (MASK[r][cells] | ~room).all() and not MASK[r][cells[:200]].any(), r
    # the official runner against the reference Game
    res, bad = evaluate(jax.tree.map(lambda x: np.broadcast_to(np.asarray(x), (CLIENTS,) + x.shape), p), jax.tree.map(np.asarray, p), True)
    assert bad == 0, bad
    print("self test passed", seen, "| official games replayed", len(res) * len(SEEDS), flush=True)


if __name__ == "__main__":
    print(cfg["name"], cfg["mode"], jax.__version__, jax.default_backend(), jax.devices(), DTYPE.__name__, "devices used", ND, flush=True)
    out = OUT / cfg["name"]
    p0 = init(jax.random.PRNGKey(cfg["seed"]))
    size = sum(x.size for x in jax.tree.leaves(p0))
    if not cfg["bench"]:
        selftest(p0)
        out.mkdir(parents=True, exist_ok=True)
    print("parameters", size, "| slices", [len(r) for r in REGIONS], flush=True)
    lay = lambda x: jnp.asarray(x).reshape((ND, K) + x.shape[1:])  # client axis -> [device, client]
    flat = lambda t: jax.tree.map(lambda x: np.asarray(x, np.float32).reshape((-1,) + x.shape[2:]), t)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND, K) + x.shape), t)
    W = np.asarray(cfg["weights"] or [1.0] * CLIENTS, np.float32)
    W = W / W.sum()
    zeros = jax.tree.map(jnp.zeros_like, p0)
    # through an identity pmap, so that every input already looks like a pmap output and nothing compiles again inside the clock
    P, OPT, MS, WS, KEY = jax.pmap(lambda t: t, axis_name="p", devices=DEVS)((rep(p0), rep((zeros, zeros, jnp.float32(0))), lay(MASK), lay(W), lay(jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), CLIENTS))))
    ANCHOR = P
    ST = jax.pmap(jax.vmap(lambda k, m: jax.vmap(lambda u: reset(rolled(u, m)))(jax.random.uniform(k, (cfg["envs"],)))), axis_name="p", devices=DEVS)(KEY, MS)
    ax = (0, 0, 0, 0, None, None, 0, 0)
    go = jax.pmap(jax.vmap(iterate, axis_name="d", in_axes=ax), axis_name="p", in_axes=ax, devices=DEVS)
    avg = jax.pmap(jax.vmap(server, axis_name="d"), axis_name="p", devices=DEVS)
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    per = CLIENTS * cfg["envs"] * cfg["T"]
    if cfg["bench"]:
        for i in range(cfg["bench"]):
            t = time.time()
            P, OPT, ST, KEY, x = go(P, OPT, ST, KEY, 1e-4, 1e-4, MS, ANCHOR)
            x.block_until_ready()
            dt = time.time() - t
            print("bench", f"conv={cfg['conv']}", {k: cfg[k] for k in ("width", "depth", "envs", "T", "minibatches", "epochs")}, DTYPE.__name__, f"{dt:.2f}s", f"{per / dt / 1e3:.0f} k moves/s", flush=True)
        sys.exit()
    if cfg["mode"] == "fedavg":
        P, OPT, _ = avg(P, OPT, WS)  # compiles; all clients are still the same network
    go(P, OPT, ST, KEY, 0.0, 0.0, MS, ANCHOR)[4].block_until_ready()  # compile outside the clock
    marks = cfg["marks"] or sorted({0, 5, 10, 15, 20, 30, 45, 60, 80, 100, 120, 150, 180, 240, 300} | set(range(360, int(cfg["minutes"] * 60), 120)) | {int(cfg["minutes"] * 60)})
    marks = [m for m in marks if m <= cfg["minutes"] * 60]
    regions = [dict(name=n, cells=np.flatnonzero(MASK[r]).tolist()) for r, n in enumerate(SLICES)]
    log, rounds, curve, clock, moves, games, it, sent = [], [], [], 0.0, 0, 0, 0, 0
    save = lambda: (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, regions=regions, log=log, rounds=rounds, curve=curve)))
    mean = lambda x: round(float(np.mean(x)), 2)
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            t = time.time()
            cl = flat(P)
            gl = jax.tree.map(lambda x: np.tensordot(W, x, 1).astype(np.float32), cl)  # the global model: the average of the clients right now
            drift = [float(np.sqrt(sum(((a[i] - b) ** 2).sum() for a, b in zip(jax.tree.leaves(cl), jax.tree.leaves(gl))))) for i in range(CLIENTS)]
            res, bad = evaluate(cl, gl, not marks)
            tag = f"{int(clock):05d}"
            pickle.dump(gl, open(out / f"net_{tag}.pkl", "wb"))
            for i in range(CLIENTS):
                pickle.dump(jax.tree.map(lambda x: x[i], cl), open(out / f"net_{tag}_c{i}.pkl", "wb"))
            own, uni, glo, greg = res[:CLIENTS], res[CLIENTS:2 * CLIENTS], res[2 * CLIENTS], res[2 * CLIENTS + 1:]
            (out / f"games_{tag}.json").write_text(json.dumps(dict(seconds=clock, iteration=it, glob=dict(uniform=glo["official"], regions=[g["official"] for g in greg]),
                                                                    clients=[dict(region=i, own=own[i]["official"], uniform=uni[i]["official"]) for i in range(CLIENTS)])))
            row = dict(seconds=clock, iteration=it, round=len(rounds), moves=moves, games=games, bytes=sent, greedy=glo["exam"], official=glo["official"], official_mean=glo["official_mean"],
                       glob=dict(uniform=glo["exam"]["mean"], uniform_official=glo["official_mean"], regions=[g["exam"]["mean"] for g in greg], regions_official=[g["official_mean"] for g in greg]),
                       clients=[dict(region=i, own=own[i]["exam"], uniform=uni[i]["exam"], own_official=own[i]["official_mean"], uniform_official=uni[i]["official_mean"], drift=drift[i]) for i in range(CLIENTS)],
                       mismatch=bad)
            log.append(row)
            save()
            print(cfg["name"], f"{clock:6.0f}s it {it:5d} round {len(rounds):4d} {moves / 1e6:7.1f}M moves | global {glo['exam']['mean']:5.1f} official {glo['official_mean']:5.1f} in slices {mean(row['glob']['regions']):5.1f}",
                  "| clients own", [round(c["exam"]["mean"], 1) for c in own], "whole board", [round(c["exam"]["mean"], 1) for c in uni], f"| drift {mean(drift)} | mismatch {bad} | exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        P, OPT, ST, KEY, s = go(P, OPT, ST, KEY, val(cfg["lr"], f), val(cfg["ent"], f), MS, ANCHOR)
        s = np.asarray(s).reshape(CLIENTS, -1)
        clock += time.time() - t
        it += 1
        moves += per
        games += int(s[:, 0].sum())
        if cfg["mode"] == "pooled":
            sent += size * 4 * CLIENTS * cfg["minibatches"] * cfg["epochs"]  # every client sends its gradient at every update
        tot = s.sum(0)
        curve.append([round(clock, 2), it, moves, games, round(float(tot[1] / max(tot[0], 1)), 3), round(float(tot[2] / max(tot[0], 1)), 1)] + [int(x) for x in tot[3:]] + [[round(float(c[1] / max(c[0], 1)), 2) for c in s]])
        if cfg["mode"] == "fedavg" and it % cfg["local"] == 0:
            probe = (len(rounds) + 1) % cfg["probe"] == 0
            before = flat(P) if probe else None
            t = time.time()
            P, OPT, drift = avg(P, OPT, WS)
            drift = np.asarray(drift).reshape(-1)
            ANCHOR = P
            clock += time.time() - t
            sent += size * 4 * CLIENTS
            rnd = dict(round=len(rounds) + 1, iteration=it, seconds=clock, bytes=sent, drift=[round(float(d), 4) for d in drift])
            if probe:  # the clients just before the average against the average just after
                t = time.time()
                res, _ = evaluate(before, jax.tree.map(lambda x: x[0], flat(P)), False)
                rnd |= dict(before=dict(own=[r["exam"]["mean"] for r in res[:CLIENTS]], uniform=[r["exam"]["mean"] for r in res[CLIENTS:2 * CLIENTS]]),
                            after=dict(uniform=res[2 * CLIENTS]["exam"]["mean"], regions=[r["exam"]["mean"] for r in res[2 * CLIENTS + 1:]]))
                print(cfg["name"], f"round {rnd['round']:4d} {clock:6.0f}s | before: own", mean(rnd["before"]["own"]), "whole board", mean(rnd["before"]["uniform"]),
                      "| after: whole board", round(rnd["after"]["uniform"], 1), "in slices", mean(rnd["after"]["regions"]), f"| drift {mean(drift)} | probe {time.time() - t:.0f}s", flush=True)
            rounds.append(rnd)
    print("done", cfg["name"], f"{moves / clock / 1e3:.0f}k moves/s", f"{it} iterations", f"{len(rounds)} rounds", f"{sent / 1e6:.1f} MB sent", flush=True)
