"""Chasers and a runner learn tag from pictures of an 11x11 room, starting from random numbers. PPO in plain JAX; both sides learn at the same time.

`python tag.py '{"name": "duel", "chasers": 1}'` trains one run on the visible device(s). Without arguments it starts the runs in PLAN, one lane per GPU.
"""
import functools, json, os, pickle, random, subprocess, sys, time
from pathlib import Path
from typing import NamedTuple

SIZE, LIMIT = 11, 100
MOVES = {"STAY": (0, 0), "UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
NAMES = list(MOVES)
ROOMS = {"pillar": {(x, y) for x in range(4, 7) for y in range(4, 7)}, "open": set()}
OUT = Path(os.environ.get("OUT", "/kaggle/working"))
cfg = dict(name="run", room="pillar", chasers=1, minutes=20, width=32, depth=4, envs=8192, T=32, minibatches=8, epochs=2, gamma=0.99, lam=0.95,
           lr=(5e-4, 5e-5), ent=(0.03, 0.003), clip=0.2, tick=0.005, seed=0, load=None, learn="cr", dtype=None, bench=0, marks=None) | json.loads(sys.argv[1] if len(sys.argv) > 1 else "{}")
WALLS = ROOMS[cfg["room"]]


def open_cell(c):
    return 0 <= c[0] < SIZE and 0 <= c[1] < SIZE and tuple(c) not in WALLS


def far(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) >= 6


class Game:
    """The reference rules, also used for the seeded games and the language models. Agent 0 runs, the others chase it.
    Each tick the chasers move first, one after the other, then the runner. Sharing a cell means caught; lasting LIMIT ticks means escaped."""

    def __init__(self, seed, chasers=1):
        rng = random.Random(f"tag/{seed}")
        cells = [(x, y) for y in range(SIZE) for x in range(SIZE) if open_cell((x, y))]
        self.seed, self.pos = seed, [rng.choice(cells)]
        for _ in range(chasers):
            self.pos.append(rng.choice([c for c in cells if far(c, self.pos[0]) and c not in self.pos]))
        self.steps, self.over = 0, None

    def move(self, i, name):
        c = (self.pos[i][0] + MOVES[name][0], self.pos[i][1] + MOVES[name][1])
        if open_cell(c) and not (i and c in self.pos[1:i] + self.pos[i + 1:]):  # chasers never share a cell
            self.pos[i] = c

    def tick(self, chase, run):
        for i, m in enumerate(chase, 1):
            self.move(i, m)
        if self.pos[0] not in self.pos[1:]:
            self.move(0, run)
        self.steps += 1
        self.over = "caught" if self.pos[0] in self.pos[1:] else "escaped" if self.steps >= LIMIT else None


# Each list runs one entry after the other on the same GPU; a run can start from the networks another run saved.
PLAN = [
    [dict(name="duel", chasers=1, minutes=20), dict(name="team", chasers=2, minutes=20, load={"c": "duel/net_final.pkl", "r": "duel/net_final.pkl"})],
    [dict(name="open", room="open", chasers=1, minutes=12), dict(name="scratch", chasers=2, minutes=25)],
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

K, ND = cfg["chasers"], jax.local_device_count()
A, C = K + 1, SIZE * SIZE
OPEN = np.array([[open_cell((x, y)) for x in range(SIZE)] for y in range(SIZE)], np.float32)
DELTA = jnp.array(list(MOVES.values()), jnp.int32)  # (dx, dy)
DTYPE = getattr(jnp, cfg["dtype"] or ("bfloat16" if jax.default_backend() == "tpu" or any(g in jax.devices()[0].device_kind for g in ("L4", "A100", "H100", "RTX")) else "float16" if jax.default_backend() == "gpu" else "float32"))
UP = 2048.0 if DTYPE == jnp.float16 else 1.0  # loss scale, so that small gradients survive 16-bit numbers


# ---------- the game, for one room; vmap makes thousands ----------
class State(NamedTuple):
    pos: jnp.ndarray  # (A, 2) x and y; agent 0 runs
    t: jnp.ndarray


def reset(key):
    ks = jax.random.split(key, A)
    cell = jnp.arange(C)
    x, y, ok = cell % SIZE, cell // SIZE, jnp.asarray(OPEN.reshape(-1)) > 0
    r = jax.random.choice(ks[0], C, p=ok / ok.sum())
    taken, got = cell == r, [r]
    for i in range(1, A):
        w = ok & (jnp.abs(x - r % SIZE) + jnp.abs(y - r // SIZE) >= 6) & ~taken
        c = jax.random.choice(ks[i], C, p=w / w.sum())
        taken, got = taken | (cell == c), got + [c]
    got = jnp.stack(got)
    return State(jnp.stack([got % SIZE, got // SIZE], -1).astype(jnp.int32), jnp.int32(0))


def move(pos, i, a):
    c = pos[i] + DELTA[a]
    ok = (c >= 0).all() & (c < SIZE).all() & (jnp.asarray(OPEN)[jnp.clip(c[1], 0, SIZE - 1), jnp.clip(c[0], 0, SIZE - 1)] > 0)
    if i:
        ok &= ~jnp.any((pos[1:] == c).all(-1) & (jnp.arange(1, A) != i))
    return pos.at[i].set(jnp.where(ok, c, pos[i]))


def touch(pos):
    return (pos[1:] == pos[0]).all(-1).any()


def chase(s, a):
    """The chasers move, one after the other. a: (K,)"""
    pos = s.pos
    for i in range(1, A):
        pos = move(pos, i, a[i - 1])
    return s._replace(pos=pos), touch(pos)


def run(m, a, caught):
    pos = jnp.where(caught, m.pos, move(m.pos, 0, a))
    caught = touch(pos)
    t = m.t + 1
    return State(pos, t), caught, ~caught & (t >= LIMIT)


def picture(s, who):
    """What agent `who` sees: 11x11 pixels in five layers. Floor, me, my team, the other side, time used."""
    idx = jnp.arange(A)
    me, runner = idx == who, idx == 0
    team = ~me & ~runner & (who > 0)
    other = jnp.where(who > 0, runner, ~runner)
    grid = lambda m: jnp.zeros((SIZE, SIZE)).at[s.pos[:, 1], s.pos[:, 0]].add(m.astype(jnp.float32))
    return jnp.stack([jnp.asarray(OPEN), grid(me), grid(team), grid(other), jnp.full((SIZE, SIZE), s.t / LIMIT)], -1).astype(DTYPE)


def chaser_pictures(s):
    return jax.vmap(lambda i: picture(s, i))(jnp.arange(1, A))


# ---------- the network: the same shape for both sides ----------
def init(key):
    w, ks = cfg["width"], iter(jax.random.split(key, cfg["depth"] + 5))
    layer = lambda shape, fan, g: (jax.random.normal(next(ks), shape) * g / fan ** 0.5, jnp.zeros(shape[-1]))
    p = {"c0": layer((9 * 5, w), 9 * 5, 2 ** 0.5)} | {f"c{i}": layer((9 * w, w), 9 * w, 1.0) for i in range(1, cfg["depth"])}
    return p | {"mix": layer((w, 8), w, 2 ** 0.5), "d": layer((C * 8, 128), C * 8, 2 ** 0.5), "pi": layer((128, 5), 128, 0.01), "v": layer((128, 1), 128, 1.0)}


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


# ---------- learning: both sides play, look at what went better or worse than expected, adjust ----------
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


def iterate(P, opt, states, key, lr, ent):
    N, T = cfg["envs"], cfg["T"]
    key, k = jax.random.split(key)

    def play(s, k):
        kc, kr, ks = jax.random.split(k, 3)
        lc, vc = net(P["c"], jax.vmap(chaser_pictures)(s).reshape(N * K, SIZE, SIZE, 5))
        ac = jax.random.categorical(kc, lc)
        lpc = jnp.take_along_axis(jax.nn.log_softmax(lc), ac[:, None], 1)[:, 0]
        m, c1 = jax.vmap(chase)(s, ac.reshape(N, K))
        lr_, vr = net(P["r"], jax.vmap(picture, (0, None))(m, 0))
        ar = jax.random.categorical(kr, lr_)
        lpr = jnp.take_along_axis(jax.nn.log_softmax(lr_), ar[:, None], 1)[:, 0]
        n, caught, timeout = jax.vmap(run)(m, ar, c1)
        done = caught | timeout
        rc = caught.astype(jnp.float32) - timeout.astype(jnp.float32) - cfg["tick"]
        fresh = jax.vmap(reset)(jax.random.split(ks, N))
        nxt = jax.tree.map(lambda f, x: jnp.where(done.reshape((-1,) + (1,) * (x.ndim - 1)), f, x), fresh, n)
        rec = (s.pos.astype(jnp.uint8), m.pos.astype(jnp.uint8), s.t.astype(jnp.uint8), ac.reshape(N, K).astype(jnp.uint8), lpc.reshape(N, K), vc.reshape(N, K),
               ar.astype(jnp.uint8), lpr, vr, rc, done, caught, n.t)
        return nxt, rec

    states, (S, M, TT, AC, LPC, VC, AR, LPR, VR, RC, D, CA, NT) = jax.lax.scan(play, states, jax.random.split(k, T))
    lastc = net(P["c"], jax.vmap(chaser_pictures)(states).reshape(N * K, SIZE, SIZE, 5))[1].reshape(N, K)
    lastr = net(P["r"], jax.vmap(picture, (0, None))(states, 0))[1]
    Df = D.astype(jnp.float32)
    ADVC, RETC = gae(jnp.broadcast_to(RC[..., None], VC.shape), jnp.broadcast_to(Df[..., None], VC.shape), VC, lastc)
    ADVR, RETR = gae(-RC, Df, VR, lastr)

    def loss(P, b):
        s, m, tt, ac, lpc, advc, retc, vc, ar, lpr, advr, retr, vr = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), b)
        xs = jax.vmap(chaser_pictures)(State(s.astype(jnp.int32), tt.astype(jnp.int32))).reshape(-1, SIZE, SIZE, 5)
        f = lambda x: x.reshape(-1)
        lc = ppo(P["c"], xs, f(ac), f(lpc), f(advc), f(retc), f(vc), ent)
        lr_ = ppo(P["r"], jax.vmap(picture, (0, None))(State(m.astype(jnp.int32), tt.astype(jnp.int32)), 0), ar, lpr, advr, retr, vr, ent)
        return UP * (lc + lr_)

    def update(carry, idx):
        P, (mo, nu, t) = carry
        g = jax.grad(loss)(P, jax.tree.map(lambda x: x[:, idx], (S, M, TT, AC, LPC, ADVC, RETC, VC, AR, LPR, ADVR, RETR, VR)))
        g = jax.tree.map(lambda x: x / UP, jax.lax.pmean(g, "d"))
        clipped = {}
        for side in "cr":
            norm = jnp.sqrt(sum((x ** 2).sum() for x in jax.tree.leaves(g[side])))
            clipped[side] = jax.tree.map(lambda x: x * jnp.minimum(1.0, 0.5 / (norm + 1e-8)) * (side in cfg["learn"]), g[side])
        g, t = clipped, t + 1
        mo = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, mo, g)
        nu = jax.tree.map(lambda n, g: 0.999 * n + 0.001 * g * g, nu, g)
        P = jax.tree.map(lambda p, m, n: p - lr * (m / (1 - 0.9 ** t)) / (jnp.sqrt(n / (1 - 0.999 ** t)) + 1e-5), P, mo, nu)
        return (P, (mo, nu, t)), None

    key, k = jax.random.split(key)
    idx = jnp.concatenate([jax.random.permutation(q, N).reshape(cfg["minibatches"], -1) for q in jax.random.split(k, cfg["epochs"])])
    (P, opt), _ = jax.lax.scan(update, (P, opt), idx)
    stats = jax.lax.psum(jnp.stack([D.sum(), CA.sum(), (NT * CA).sum()]).astype(jnp.float32), "d")
    return P, opt, states, key, stats


def match(pc, pr, key, n, greedy):
    """n fresh games, each to its end. Returns caught (n,), ticks (n,) and every position (LIMIT + 1, n, A, 2)."""
    k0, key = jax.random.split(key)
    s = jax.vmap(reset)(jax.random.split(k0, n))

    def f(c, k):
        s, over, ticks = c
        kc, kr = jax.random.split(k)
        lc = net(pc, jax.vmap(chaser_pictures)(s).reshape(n * K, SIZE, SIZE, 5))[0]
        ac = (jnp.argmax(lc, 1) if greedy else jax.random.categorical(kc, lc)).reshape(n, K)
        m, c1 = jax.vmap(chase)(s, ac)
        lr_ = net(pr, jax.vmap(picture, (0, None))(m, 0))[0]
        ar = jnp.argmax(lr_, 1) if greedy else jax.random.categorical(kr, lr_)
        nx, caught, timeout = jax.vmap(run)(m, ar, c1)
        live = over == 0
        s = jax.tree.map(lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), y, x), s, nx)
        over = jnp.where(live, caught * 1 + timeout * 2, over)
        ticks = jnp.where(live, nx.t, ticks)
        return (s, over, ticks), s.pos.astype(jnp.uint8)

    (s0, over, ticks), path = jax.lax.scan(f, (s, jnp.zeros(n, jnp.int32), jnp.zeros(n, jnp.int32)), jax.random.split(key, LIMIT))
    first = jax.vmap(reset)(jax.random.split(k0, n)).pos.astype(jnp.uint8)
    return over == 1, ticks, jnp.concatenate([first[None], path])


match_jit = jax.jit(match, static_argnums=(3, 4))
net_jit = jax.jit(net)


def picture_np(g, who):
    x = np.zeros((SIZE, SIZE, 5), np.float32)
    x[..., 0] = OPEN
    for i, (a, b) in enumerate(g.pos):
        x[b, a, 1 if i == who else 3 if (i == 0) != (who == 0) else 2] += 1
    x[..., 4] = g.steps / LIMIT
    return x


def official(P, seeds, greedy=True):
    """The seeded games every player gets, on the reference rules. Only the moves are stored: the seed gives the rest."""
    gs, mv = [Game(s, K) for s in seeds], [[] for _ in seeds]
    rng = np.random.default_rng(0)
    pick = lambda l: l.argmax(1) if greedy else (l + rng.gumbel(size=l.shape)).argmax(1)
    while any(g.over is None for g in gs):
        live = [i for i, g in enumerate(gs) if g.over is None]
        lc = np.asarray(net_jit(P["c"], jnp.asarray(np.stack([picture_np(gs[i], w) for i in live for w in range(1, A)]), DTYPE))[0])
        ac = pick(lc).reshape(len(live), K)
        for j, i in enumerate(live):
            for w, a in enumerate(ac[j], 1):
                gs[i].move(w, NAMES[a])
        caught = [gs[i].pos[0] in gs[i].pos[1:] for i in live]
        ar = pick(np.asarray(net_jit(P["r"], jnp.asarray(np.stack([picture_np(gs[i], 0) for i in live]), DTYPE))[0]))
        for j, i in enumerate(live):
            g = gs[i]
            if not caught[j]:
                g.move(0, NAMES[ar[j]])
            g.steps += 1
            g.over = "caught" if g.pos[0] in g.pos[1:] else "escaped" if g.steps >= LIMIT else None
            mv[i].append("".join(NAMES[a][0] for a in ac[j]) + NAMES[ar[j]][0])
    return [dict(seed=g.seed, over=g.over, steps=g.steps, moves=m) for g, m in zip(gs, mv)]


def selftest():
    """The fast game and the reference game must agree tick by tick."""
    rng, jc, jr = random.Random(1), jax.jit(chase), jax.jit(run)
    seen = {}
    for seed in range(80):
        g = Game(seed, K)
        s = State(jnp.array(g.pos, jnp.int32), jnp.int32(0))
        while g.over is None:
            ac, ar = [rng.randrange(5) for _ in range(K)], rng.randrange(5)
            g.tick([NAMES[a] for a in ac], NAMES[ar])
            m, c1 = jc(s, jnp.array(ac))
            s, caught, timeout = jr(m, jnp.int32(ar), c1)
            assert [tuple(p) for p in np.asarray(s.pos).tolist()] == g.pos, (seed, g.steps, np.asarray(s.pos).tolist(), g.pos)
            assert {None: (False, False), "caught": (True, False), "escaped": (False, True)}[g.over] == (bool(caught), bool(timeout)), (seed, g.steps)
        seen[g.over] = seen.get(g.over, 0) + 1
    print("self test passed", seen, flush=True)


if __name__ == "__main__":
    print(cfg["name"], jax.__version__, jax.default_backend(), jax.devices(), flush=True)
    selftest()
    out = OUT / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    key = jax.random.PRNGKey(cfg["seed"])
    P = {"c": init(jax.random.fold_in(key, 1)), "r": init(jax.random.fold_in(key, 2))}
    for side, path in (cfg["load"] or {}).items():
        P[side] = pickle.load(open(OUT / path, "rb"))[side]
    size = sum(x.size for x in jax.tree.leaves(P["c"]))
    print("parameters per side", size, flush=True)
    rep = lambda t: jax.tree.map(lambda x: jnp.broadcast_to(x, (ND,) + x.shape), t)
    zeros = jax.tree.map(jnp.zeros_like, P)
    PP, OPT = rep(P), rep((zeros, zeros, jnp.float32(0)))
    KEY = jax.random.split(jax.random.PRNGKey(cfg["seed"] + 1), ND)
    ST = jax.pmap(lambda k: jax.vmap(reset)(jax.random.split(k, cfg["envs"])))(KEY)
    go = jax.pmap(iterate, axis_name="d")
    val = lambda a, f: float(a[0] * (a[1] / a[0]) ** min(1.0, f))
    marks = cfg["marks"] or sorted({0, 5, 10, 15, 20, 30, 45, 60, 90, 120, 150, 180, 240, 300} | set(range(420, int(cfg["minutes"] * 60), 120)) | {int(cfg["minutes"] * 60)})
    log, curve, clock, ticks, games, per = [], [], 0.0, 0, 0, cfg["envs"] * cfg["T"] * ND
    if cfg["bench"]:
        z = rep(jnp.float32(1e-4))
        for i in range(cfg["bench"]):
            t = time.time()
            PP, OPT, ST, KEY, x = go(PP, OPT, ST, KEY, z, z)
            x.block_until_ready()
            print("bench", K, DTYPE.__name__, f"{time.time() - t:.2f}s", f"{per / (time.time() - t) / 1e3:.0f}k ticks/s", flush=True)
        sys.exit()
    go(PP, OPT, ST, KEY, rep(jnp.float32(0)), rep(jnp.float32(0)))[4].block_until_ready()  # compile outside the clock
    while True:
        if marks and clock >= marks[0]:
            while marks and clock >= marks[0]:
                marks.pop(0)
            q = jax.tree.map(lambda x: x[0], PP)
            t = time.time()
            row = dict(seconds=clock, ticks=ticks, games=games)
            for g in (True, False):
                caught, tk, _ = map(np.asarray, match_jit(q["c"], q["r"], jax.random.PRNGKey(7), 1024, g))
                row["greedy" if g else "sampled"] = dict(caught=float(caught.mean()), ticks=float(tk[caught].mean()) if caught.any() else None)
            row["official"] = official(q, range(20))
            tag = f"{int(clock):05d}"
            pickle.dump(jax.tree.map(np.asarray, q), open(out / f"net_{tag}.pkl", "wb"))
            _, _, path = map(np.asarray, match_jit(q["c"], q["r"], jax.random.PRNGKey(3), 256, False))
            np.savez_compressed(out / f"swarm_{tag}.npz", pos=path)
            log.append(row)
            (out / "log.json").write_text(json.dumps(dict(cfg=cfg, parameters=size, log=log, curve=curve)))
            print(cfg["name"], f"{clock:7.0f}s {ticks / 1e6:8.1f}M ticks {games:9d} games | caught greedy {row['greedy']['caught']:.3f} sampled {row['sampled']['caught']:.3f} in {row['sampled']['ticks']} ticks | official",
                  sum(r["over"] == "caught" for r in row["official"]), "/ 20", f"| exam {time.time() - t:.0f}s", flush=True)
            if not marks:
                pickle.dump(jax.tree.map(np.asarray, q), open(out / "net_final.pkl", "wb"))
                break
        f = clock / (cfg["minutes"] * 60)
        t = time.time()
        PP, OPT, ST, KEY, s = go(PP, OPT, ST, KEY, rep(jnp.float32(val(cfg["lr"], f))), rep(jnp.float32(val(cfg["ent"], f))))
        s = np.asarray(s[0])
        clock += time.time() - t
        ticks += per
        games += int(s[0])
        curve.append([round(clock, 2), ticks, games, round(float(s[1] / max(s[0], 1)), 4), round(float(s[2] / max(s[1], 1)), 1)])
    nets = sorted(out.glob("net_0*.pkl"))
    if len(nets) > 1:  # every saved chaser against every saved runner: who was ahead when
        Q = [pickle.load(open(n, "rb")) for n in nets]
        grid = [[float(np.asarray(match_jit(a["c"], b["r"], jax.random.PRNGKey(11), 512, False)[0]).mean()) for b in Q] for a in Q]
        (out / "cross.json").write_text(json.dumps(dict(nets=[n.stem for n in nets], caught=grid)))
        print("cross play saved", len(nets), flush=True)
    print("done", cfg["name"], f"{ticks / clock / 1e3:.0f}k ticks/s", flush=True)
