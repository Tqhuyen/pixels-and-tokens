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
