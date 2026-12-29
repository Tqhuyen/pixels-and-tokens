"""Teach a tiny network to play Snake from a 10x10 picture, starting from random numbers. PPO in plain JAX.

`python train.py '{"name": "main", ...}'` trains one run on the visible device(s). Without arguments it starts the runs in PLAN, one per GPU.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

SIZE, HUNGER = 10, 100
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
NAMES = list(MOVES)
OUT = Path(os.environ.get("OUT", "/kaggle/working"))


class Game:  # same rules as llm/snake.py
    def __init__(self, seed):
        self.seed, self.snake = seed, [(4, 5), (3, 5), (2, 5)]
        self.score = self.steps = self.hungry = 0
        self.over = None
        self.apple = self._apple()

    def _apple(self):
        cells = [(x, y) for y in range(SIZE) for x in range(SIZE)]
        random.Random(f"{self.seed}/{self.score}").shuffle(cells)
        taken = set(self.snake)
        return next((c for c in cells if c not in taken), None)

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


# Each entry of a list runs one after the other on the same GPU.
PLAN = [
    [dict(name="nohunger_d1", hunger=0, death=1.0, minutes=3), dict(name="nohunger_d10", hunger=0, death=10.0, minutes=3), dict(name="main", minutes=60)],
    [dict(name="wide", minutes=66, width=64, depth=6)],
]

if __name__ == "__main__" and len(sys.argv) == 1:
    import shutil
    n = len(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()) if shutil.which("nvidia-smi") else 0
    print("GPUs", n, flush=True)
    if n and subprocess.run([sys.executable, "-c", "import jax; assert jax.default_backend() == 'gpu', jax.devices()"]).returncode:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "jax[cuda12]"], check=True)
    lanes = PLAN if n >= 2 else [[c for lane in PLAN for c in lane]]
    procs = [subprocess.Popen(["bash", "-c", " ; ".join(f"python {sys.argv[0] if '__file__' not in globals() else __file__} '{json.dumps(c)}'" for c in lane)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(i)}) for i, lane in enumerate(lanes)]
    codes = [p.wait() for p in procs]
    print("exit codes", codes)
    sys.exit(max(codes))

import jax
import jax.numpy as jnp
import numpy as np

cfg = dict(name="run", hunger=HUNGER, cap=2000, death=1.0, win=5.0, minutes=30, width=32, depth=4, envs=8192, T=32, minibatches=8, epochs=2, gamma=0.995, lam=0.95,
           lr=(5e-4, 3e-5), ent=(0.05, 0.002), clip=0.2, scale=0.2, seed=0, load=None, dtype=None, bench=0, conv=1) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
C, ND = SIZE * SIZE, jax.local_device_count()
DELTA = jnp.array([[dy, dx] for dx, dy in MOVES.values()])
LIMIT = cfg["hunger"] or cfg["cap"]
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers
START = jnp.zeros(C, jnp.int32).at[jnp.array([54, 53, 52])].set(jnp.array([3, 2, 1]))


# ---------- the game, for one board; vmap makes thousands ----------
class State(NamedTuple):
    life: jnp.ndarray  # moves until each body cell is free again: the head holds the length, the tail end holds 1
    head: jnp.ndarray
    apple: jnp.ndarray
    length: jnp.ndarray
    hungry: jnp.ndarray
    steps: jnp.ndarray


def spawn(u, life):
    free = life == 0
    return jnp.argmax(jnp.cumsum(free) > jnp.floor(u * free.sum()).astype(jnp.int32))


def reset(u):
    i = lambda v: jnp.array(v, jnp.int32)
    return State(START, i(54), spawn(u, START).astype(jnp.int32), i(3), i(0), i(0))


def step(s, a, u):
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
    apple = jnp.where(eat & ~full, spawn(u, life), s.apple).astype(jnp.int32)
    reward = eat * 1.0 - cfg["death"] * dead - (cfg["death"] if cfg["hunger"] else 0.0) * starve + cfg["win"] * full
    why = jnp.select([out, body, starve, full], [1, 2, 3, 4], 0)  # 0 = still playing
    return State(life, new, apple, length, hungry, s.steps + 1), reward, why


def picture(s):
    """What the network sees: 10x10 pixels. Red = apple, fading while the snake gets hungry. Green = body, bright at the head and dark at the tail. Blue = head."""
    hot = lambda i: jnp.arange(C) == i
    return jnp.stack([hot(s.apple) * (1 - 0.9 * s.hungry / LIMIT), s.life / s.length, hot(s.head)], -1).reshape(SIZE, SIZE, 3).astype(DTYPE)


# ---------- the network ----------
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
    """Every cell gets the values of its 3x3 neighbourhood. A 3x3 convolution is this plus one matrix product, which is much faster on small boards."""
    x = jnp.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    return jnp.concatenate([x[:, i:i + SIZE, j:j + SIZE] for i in range(3) for j in range(3)], -1)


def local(x, wb):
    if not cfg["conv"]:
        return dense(look(x), wb)
    return jax.lax.conv_general_dilated(x, wb[0].reshape(3, 3, x.shape[-1], -1).astype(DTYPE), (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + wb[1].astype(DTYPE)


def net(p, x):
    x = jax.nn.relu(local(x, p["c0"]))
    for i in range(1, cfg["depth"]):
        x = x + jax.nn.relu(local(x, p[f"c{i}"]))
    x = jax.nn.relu(dense(x, p["mix"])).reshape(x.shape[0], -1)
    x = jax.nn.relu(dense(x, p["d"]))
    return dense(x, p["pi"]).astype(jnp.float32), dense(x, p["v"])[:, 0].astype(jnp.float32)


# ---------- learning: play, look at what went better or worse than expected, adjust ----------
def iterate(p, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(carry, k):
        s = carry
        ka, ku = jax.random.split(k)
        logits, v = net(p, jax.vmap(picture)(s))
        a = jax.random.categorical(ka, logits)
        lp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:, None], 1)[:, 0]
        u = jax.random.uniform(ku, (2, N))
        n, r, why = jax.vmap(step)(s, a, u[0])
        done = why > 0
        fresh = jax.vmap(reset)(u[1])
        nxt = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), fresh, n)
        small = s._replace(life=s.life.astype(jnp.uint8))
        return nxt, (small, a.astype(jnp.uint8), lp, v, r * cfg["scale"], done, why.astype(jnp.uint8), n.length - 3, n.steps)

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
    games = D.sum()
    stats = jax.lax.psum(jnp.stack([games, (SC * D).sum(), (ST * D).sum()] + [(WHY == i).sum() for i in (1, 2, 3, 4)]).astype(jnp.float32), "d")
    return p, opt, states, key, stats


@functools.partial(jax.jit, static_argnums=(2, 3))
def exam(p, key, n, greedy):
    """n fresh games, each played to its end."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(jax.random.uniform(k0, (n,)))
    z = jnp.zeros(n, jnp.int32)

    def body(c):
        s, why, score, steps, key, t = c
        key, ka, ku = jax.random.split(key, 3)
        logits, _ = net(p, jax.vmap(picture)(s))
        a = jnp.argmax(logits, 1) if greedy else jax.random.categorical(ka, logits)
        nx, _, w = jax.vmap(step)(s, a, jax.random.uniform(ku, (n,)))
        live = why == 0
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        return s, jnp.where(live, w, why), jnp.where(live, nx.length - 3, score), jnp.where(live, nx.steps, steps), key, t + 1

    _, why, score, steps, _, _ = jax.lax.while_loop(lambda c: (c[1] == 0).any() & (c[5] < 12000), body, (s, z, z, z, key, 0))
    return why, score, steps


@jax.jit
def swarm(p, key):
    """400 boards of the kind it trains on, 150 moves, for the footage."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(jax.random.uniform(k0, (400,)))

    def f(s, k):
        ka, ku = jax.random.split(k)
        a = jax.random.categorical(ka, net(p, jax.vmap(picture)(s))[0])
        u = jax.random.uniform(ku, (2, 400))
        n, _, why = jax.vmap(step)(s, a, u[0])
        done = why > 0
        nx = jax.tree.map(lambda x, y: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), jax.vmap(reset)(u[1]), n)
        return nx, (s.life.astype(jnp.uint8), s.apple.astype(jnp.uint8), why.astype(jnp.uint8))

    return jax.lax.scan(f, s, jax.random.split(key, 150))[1]


net_jit = jax.jit(net)


def official(p, seeds, greedy=True):
    """The seeded games every player gets. Only the moves are stored: the seed gives the rest."""
    gs, mv = [Game(s) for s in seeds], [[] for _ in seeds]
    rng = np.random.default_rng(0)
    while any(g.over is None for g in gs):
        x = np.zeros((len(gs), C, 3), np.float32)
        for i, g in enumerate(gs):
            if g.over is None:
                L = len(g.snake)
                x[i, g.apple[1] * SIZE + g.apple[0], 0] = 1 - 0.9 * g.hungry / LIMIT
                for j, (a, b) in enumerate(g.snake):
                    x[i, b * SIZE + a, 1] = (L - j) / L
                x[i, g.snake[0][1] * SIZE + g.snake[0][0], 2] = 1
        l = np.asarray(net_jit(p, jnp.asarray(x.reshape(-1, SIZE, SIZE, 3), DTYPE))[0])
        a = l.argmax(1) if greedy else (l + rng.gumbel(size=l.shape)).argmax(1)
        for i, g in enumerate(gs):
            if g.over is None:
                g.step(NAMES[a[i]])
                mv[i].append(NAMES[a[i]][0])
    return [dict(seed=g.seed, score=g.score, over=g.over, steps=g.steps, moves="".join(m)) for g, m in zip(gs, mv)]


def selftest():
    """The fast game and the reference game must agree move by move."""
    if cfg["hunger"] != HUNGER:
        return
    rng, js = random.Random(1), jax.jit(step)
    seen = {}
    for seed in range(60):
        g = Game(seed)
        s = reset(jnp.float32(0))._replace(apple=jnp.int32(g.apple[1] * SIZE + g.apple[0]))
        while g.over is None and g.steps < 400:
            safe = []
            for i, (dx, dy) in enumerate(MOVES.values()):
                h = (g.snake[0][0] + dx, g.snake[0][1] + dy)
                if 0 <= h[0] < SIZE and 0 <= h[1] < SIZE and h not in g.snake[:-1]:
                    safe.append((abs(h[0] - g.apple[0]) + abs(h[1] - g.apple[1]) if seed % 3 else rng.random(), i))
            a = min(safe)[1] if safe and rng.random() > 0.01 else rng.randrange(4)
            g.step(NAMES[a])
            s, _, why = js(s, a, jnp.float32(0.5))
            assert {0: None, 1: "wall", 2: "body", 3: "hunger", 4: "full"}[int(why)] == g.over, (seed, g.steps, int(why), g.over)
            if g.over is None:
                life = np.zeros(C, int)
                for j, (x, y) in enumerate(g.snake):
                    life[y * SIZE + x] = len(g.snake) - j
                assert (np.asarray(s.life) == life).all() and int(s.hungry) == g.hungry, (seed, g.steps)
                s = s._replace(apple=jnp.int32(g.apple[1] * SIZE + g.apple[0]))
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    key = jax.random.PRNGKey(cfg["seed"])
    p = pickle.load(open(cfg["load"], "rb")) if cfg["load"] else init(key)
    size = sum(x.size for x in jax.tree.leaves(p))
    print("parameters", size, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, p)
    P, OPT = rep(p), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    ST = jax.pmap(lambda k: jax.vmap(reset)(jax.random.uniform(k, (cfg["envs"],))))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    marks = cfg.get("marks") or sorted({0, 5, 10, 15, 20, 30, 45, 60, 80, 100, 120, 150, 180, 240, 300} | set(range(360, int(cfg["minutes"] * 60), 120)) | {int(cfg["minutes"] * 60)})
    log, curve, clock, moves, games, per = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            P, OPT, ST, KEY, x = go(P, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", {k: cfg[k] for k in ("width", "depth", "envs", "T", "minibatches", "epochs")}, DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k moves/s", flush=True)
        sys.exit()
    go(P, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], P)
            t = time.time()
            row = dict(seconds=clock, moves=moves, games=games)
            for g in (True, False):
                why, sc, stp = map(np.asarray, exam(q, jax.random.PRNGKey(7), 512 if marks else 4096, g))
                row["greedy" if g else "sampled"] = dict(mean=float(sc.mean()), median=float(np.median(sc)), p10=float(np.percentile(sc, 10)), best=int(sc.max()), steps=float(stp.mean()), why={n: int((why == i).sum()) for i, n in enumerate(["cut", "wall", "body", "hunger", "full"]) if (why == i).any()})
            tag = f"{int(clock):05d}"
            if cfg["hunger"] == HUNGER:
                row["official"] = official(q, range(20))
                row["official_mean"] = float(np.mean([r["score"] for r in row["official"]]))
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            if len(log) < 20 or not marks:
                life, apple, why = map(np.asarray, swarm(q, jax.random.PRNGKey(3)))
                np.savez_compressed(out / f"swarm_{tag}.npz", life=life, apple=apple, why=why)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            print(cfg["name"], f"{clock:7.0f}s {moves / 1e6:8.1f}M moves {games:9d} games | greedy", {k: v for k, v in row["greedy"].items()}, "| sampled mean", round(row["sampled"]["mean"], 1), "| official", round(row.get("official_mean", -1), 1), f"| exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        P, OPT, ST, KEY, s = go(P, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        moves += per
        games += int(s[0])
        curve.append([round(clock, 2), moves, games, round(float(s[1] / max(s[0], 1)), 3), round(float(s[2] / max(s[0], 1)), 1)] + [int(x) for x in s[3:]])
    print("done", cfg["name"], f"{moves / clock / 1e3:.0f}k moves/s", flush=True)
