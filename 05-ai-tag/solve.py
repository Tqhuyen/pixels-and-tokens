"""Perfect play, worked out by brute force: from every start, how many ticks do perfect chasers need to catch a perfect runner?

Same rules as tag.py. The chasers move first, one after the other, then the runner; anyone can stay; a move into a wall is a stay; chasers never share a cell.
python solve.py <room> <chasers> <out.npz>
"""
import sys

import numpy as np

sys.argv, (room, k, out) = sys.argv[:1], sys.argv[1:4]
k = int(k)
import tag as T

cells = [(x, y) for y in range(T.SIZE) for x in range(T.SIZE) if (x, y) not in T.ROOMS[room]]
n, index = len(cells), {c: i for i, c in enumerate(cells)}
nbr = np.array([[index.get((x + dx, y + dy), i) for dx, dy in T.MOVES.values()] for i, (x, y) in enumerate(cells)])  # (n, 5); a wall keeps you in place
INF = 10 ** 6
r = np.arange(n)


def solve_one():
    # V[r, a]: ticks to catch with perfect play when the chaser is about to move; INF = never
    V = np.full((n, n), INF, np.int32)
    for t in range(1, 401):
        # after the chaser moved to a2, the runner picks the move that lasts longest
        W = np.maximum.reduce([np.where(nbr[:, j][:, None] == r[None, :], 0, V[nbr[:, j]]) for j in range(5)])  # W[r, a2]: ticks left after this tick
        caught_now = nbr[None, :, :] == r[:, None, None]  # (r, a, 5)
        cand = np.where(caught_now, 1, np.minimum(INF, 1 + W[r[:, None, None], nbr[None, :, :]]))
        new = np.minimum(V, cand.min(-1))
        new[r, r] = 0
        if (new == V).all():
            break
        V = new
    return V


def solve_two():
    # V[r, a, b], a moves first, b cannot step onto a's new cell, a cannot step onto b's cell
    V = np.full((n, n, n), INF, np.int32)
    A2 = np.where(nbr[:, None, :] == np.arange(n)[None, :, None], np.arange(n)[:, None, None], nbr[:, None, :])  # (a, b, 5): a's new cell
    for t in range(1, 401):
        W = np.full((n, n, n), 0, np.int32)  # W[r, a2, b2] = ticks left after the runner's best reply
        for j in range(5):
            r2 = nbr[:, j]
            caught = (r2[:, None, None] == r[None, :, None]) | (r2[:, None, None] == r[None, None, :])
            W = np.maximum(W, np.where(caught, 0, V[r2]))
        best = np.full((n, n, n), INF, np.int32)
        for ja in range(5):
            a2 = A2[:, :, ja]  # (a, b)
            for jb in range(5):
                b2 = nbr[None, :, jb].repeat(n, 0)  # (a, b)
                b2 = np.where(b2 == a2, np.arange(n)[None, :].repeat(n, 0), b2)
                caught = (a2[None] == r[:, None, None]) | (b2[None] == r[:, None, None])
                best = np.minimum(best, np.where(caught, 1, np.minimum(INF, 1 + W[r[:, None, None], a2[None], b2[None]])))
        new = np.minimum(V, best)
        new[r, r, :] = 0
        new[r, :, r] = 0
        changed = int((new != V).sum())
        V = new
        print("round", t, "changed", changed, flush=True)
        if not changed:
            break
    return V


V = solve_one() if k == 1 else solve_two()
np.savez_compressed(out, V=V, cells=np.array(cells))
P = np.array(cells)
far = np.abs(P[:, None] - P[None]).sum(-1) >= 6  # the starts the game uses: every chaser at least 6 steps from the runner
ok = far if k == 1 else far[:, :, None] & far[:, None, :] & (r[:, None] != r[None, :])[None]
v = V[ok]
fin = v[v < INF]
print(room, k, "chasers | starts", v.size, "| perfect chasers win from", round(float((v < INF).mean()), 4), "| ticks needed: worst", int(fin.max()) if fin.size else None, "mean", round(float(fin.mean()), 2) if fin.size else None)
