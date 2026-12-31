# %%
# Connect Four: a language model reads the board as text and picks a column, against the tiny network of video 14 (157,264 parameters).
import json, re, threading, time
from concurrent.futures import ThreadPoolExecutor
import kaggle_benchmarks as kbench

CFG = {"gpt-6-luna": {"seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "budget": 3.0, "workers": 4}, "gpt-6.2-sol": {"seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "budget": 3.0, "workers": 4}, "gpt-6.3-astra": {"seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "budget": 3.0, "workers": 4}, "claude-sonnet-5-5": {"seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "budget": 3.0, "workers": 4}, "gemini-3.6-flash": {"seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], "budget": 3.0, "workers": 4}}
MAX_TOKENS = 16000

# %%
"""Connect Four rules and the tiny network (selfplay, 40 min, from video 14) in plain numpy. Shared by the Kaggle task and the local checks."""
import base64, io, random

import numpy as np

ROWS, COLS, CELLS, OPENING = 6, 7, 42, 4
WINDOWS = [[(r + i * dr) * COLS + c + i * dc for i in range(4)] for r in range(ROWS) for c in range(COLS)
           for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)) if 0 <= r + 3 * dr < ROWS and 0 <= c + 3 * dc < COLS]


class Game:
    """Same rules and seeded openings as video 14: 4 random plies from random.Random(f"connect4/{seed}"), then X is to move."""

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
        me = self.turn
        return [0 if x == "." else 1 if x == me else -1 for row in self.board for x in row]

    def text(self):
        return "\n".join(" ".join(row) for row in self.board) + "\n" + " ".join(map(str, range(COLS)))


def load(b64):
    z = np.load(io.BytesIO(base64.b64decode(b64)))
    return {k: (z[k + "_w"], z[k + "_b"]) for k in ("c0", "c1", "c2", "c3", "mix", "d", "pi", "v")}


def dump(p):
    buf = io.BytesIO()
    np.savez_compressed(buf, **{f"{k}_{n}": np.asarray(v[i], np.float32) for k, v in p.items() for i, n in enumerate("wb")})
    return base64.b64encode(buf.getvalue()).decode()


def conv(x, wb):
    """3x3 convolution with zero padding, x: (6, 7, cin), weight (9*cin, cout) laid out as HWIO."""
    w = wb[0].reshape(3, 3, x.shape[-1], -1)
    xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    out = np.zeros((ROWS, COLS, w.shape[-1]), np.float32)
    for i in range(3):
        for j in range(3):
            out += xp[i:i + ROWS, j:j + COLS] @ w[i, j]
    return out + wb[1]


def forward(p, g):
    """Logits for the 7 columns (full columns at -inf) and the value, from the side to move."""
    b = np.array(g.relative(), np.int8).reshape(ROWS, COLS)
    x = np.stack([b == 1, b == -1, np.full((ROWS, COLS), len(g.moves) % 2 == 0)], -1).astype(np.float32)
    relu = lambda a: np.maximum(a, 0)
    h = relu(conv(x, p["c0"]))
    for k in ("c1", "c2", "c3"):
        h = h + relu(conv(h, p[k]))
    h = relu(h @ p["mix"][0] + p["mix"][1]).reshape(-1)
    h = relu(h @ p["d"][0] + p["d"][1])
    logits = h @ p["pi"][0] + p["pi"][1]
    logits = np.where(b[0] == 0, logits, -np.inf)
    return logits, float(h @ p["v"][0][:, 0] + p["v"][1][0])


WEIGHTS = dump(__import__("pickle").load(open("../14-connect4-practice-partner/nets/selfplay.pkl", "rb")))
NET = load(WEIGHTS)

RULES = """You are playing Connect Four on a board with 6 rows and 7 columns (columns 0 to 6, from the left).
Players take turns dropping one piece into a column; it falls to the lowest empty cell of that column.
X moves first. The first player with four pieces in a row (across, up and down, or diagonally) wins. A full board is a draw."""


def prompt(g, me):
    hist = " ".join(g.moves)
    return f"""{RULES}

You play {me}. Your opponent plays {"O" if me == "X" else "X"}.
Board (top row first, "." is empty):
{g.text()}

Moves so far (columns, X first): {hist}
Columns you can play: {", ".join(map(str, g.legal()))}

Think as much as you want, then end with one line in this format:
COLUMN: 3"""


def parse(text):
    for line in reversed((text or "").replace("*", "").replace("`", "").splitlines()):
        m = re.search(r"COLUMN\s*:?\s*(\d)", line.upper())
        if m:
            return int(m.group(1))
    return None


spent, lock = [0.0], threading.Lock()


def ask(llm, text):
    for attempt in range(6):
        t = time.time()
        try:
            r = llm.client.chat.completions.create(model=llm.model, messages=[{"role": "user", "content": text}], timeout=1200, max_completion_tokens=MAX_TOKENS)
            u = r.usage.model_dump() if r.usage else {}
            cost = sum(v or 0 for v in (u.get("cost") or {}).values()) / 1e9
            with lock:
                spent[0] += cost
            c = r.choices[0] if r.choices else None
            return (c.message.content or "") if c and c.message else "", cost, u, time.time() - t
        except Exception as e:
            print("retry", attempt, type(e).__name__, str(e)[:300], flush=True)
            if attempt == 5 or "quota" in str(e):
                raise
            time.sleep(5 * 2 ** attempt)


def play(llm, seed, me, budget):
    if spent[0] > budget:
        print("seed", seed, me, "not started, spent", round(spent[0], 2), flush=True)
        return None
    g, log, tiny = Game(seed), [], []
    try:
        while g.over is None:
            if g.turn == me:
                col, tries = None, 0
                while col is None and tries < 3:
                    text, cost, u, secs = ask(llm, prompt(g, me))
                    c = parse(text)
                    log.append(dict(ply=len(g.moves), text=text[-6000:], col=c, cost=cost, tokens_out=u.get("completion_tokens"), seconds=round(secs, 2)))
                    col = c if c in g.legal() else None
                    tries += 1
                if col is None:
                    g.over, g.winner = "illegal", "O" if me == "X" else "X"
                    break
                g.play(col)
            else:
                lg, v = forward(NET, g)
                tiny.append(dict(ply=len(g.moves), value=round(v, 3)))
                g.play(int(lg.argmax()))
    except Exception as e:
        g.over = "error: " + str(e)[:200]
    res = dict(model=llm.model, seed=seed, llm=me, moves=g.moves, over=g.over, winner=g.winner,
               result="win" if g.winner == me else "draw" if g.over == "draw" else "loss" if g.winner else g.over, log=log, tiny=tiny)
    print(llm.model, "seed", seed, "as", me, res["result"], len(g.moves), "plies", f"${sum(x['cost'] for x in log):.3f}", f"total ${spent[0]:.2f}", flush=True)
    with open(f"game_{re.sub('[^a-z0-9.]+', '-', llm.model)}_{seed:02d}{me}.json", "w") as f:
        json.dump(res, f)
    return res


@kbench.task(name="c4-llm-vs-tiny", description="Seeded Connect Four games: a language model reading the board as text against a 157k-parameter network. Score is the share of games the model wins.")
def c4(llm) -> float:
    c = next((v for k, v in CFG.items() if k in llm.model), None)
    if c is None:
        print("no games planned for", llm.model)
        return 0.0
    jobs = [(s, me) for s in c["seeds"] for me in "XO"]
    with ThreadPoolExecutor(c["workers"]) as ex:
        res = [r for r in ex.map(lambda j: play(llm, j[0], j[1], c["budget"]), jobs) if r]
    done = [r for r in res if r["result"] in ("win", "draw", "loss")]
    print("finished", len(done), {k: sum(r["result"] == k for r in done) for k in ("win", "draw", "loss")}, "illegal", sum(r["over"] == "illegal" for r in res), "spent", round(spent[0], 3))
    return float(sum(r["result"] == "win" for r in done) / max(1, len(done)))


# %%
c4.run(kbench.llm)
