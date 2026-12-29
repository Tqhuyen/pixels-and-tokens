"""Watch the trained network play Snake in the terminal. Needs only NumPy.

python play.py            the ten games of the video, scores only
python play.py --show 3   watch the game with seed 3
"""
import argparse, time
from pathlib import Path
import numpy as np
from snake import SIZE, Game

NAMES = ["UP", "DOWN", "LEFT", "RIGHT"]
W = dict(np.load(Path(__file__).with_name("network.npz")))


def picture(g):
    """The 10x10 picture the network gets. Red: apple, darker when the snake is hungry. Green: body, bright at the head. Blue: head."""
    x, L = np.zeros((SIZE, SIZE, 3), np.float32), len(g.snake)
    x[g.apple[1], g.apple[0], 0] = 1 - 0.9 * g.hungry / 100
    for i, (c, r) in enumerate(g.snake):
        x[r, c, 1] = (L - i) / L
    x[g.snake[0][1], g.snake[0][0], 2] = 1
    return x


def conv(x, w, b):
    """3x3 convolution: every cell looks at its 9 neighbours."""
    p = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    near = np.concatenate([p[i:i + SIZE, j:j + SIZE] for i in range(3) for j in range(3)], -1)
    return np.maximum(near @ w.reshape(-1, len(b)) + b, 0)


def think(g):
    """Four scores, one per direction, and a guess of the points still to come."""
    x = conv(picture(g), W["c0w"], W["c0b"])
    for i in range(1, 4):
        x = x + conv(x, W[f"c{i}w"], W[f"c{i}b"])
    x = np.maximum(x @ W["mixw"] + W["mixb"], 0).ravel()
    x = np.maximum(x @ W["dw"] + W["db"], 0)
    return x @ W["piw"] + W["pib"], float((x @ W["vw"] + W["vb"])[0]) / 0.2


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--show", type=int, metavar="SEED")
    a.add_argument("--games", type=int, default=10)
    a = a.parse_args()
    scores = []
    for seed in [a.show] if a.show is not None else range(a.games):
        g = Game(seed)
        while g.over is None:
            p, guess = think(g)
            if a.show is not None:
                print(f"\033[H\033[2J{g.text()}\n\napples {g.score}  moves {g.steps}  the network expects about {guess:.0f} more points", flush=True)
                time.sleep(0.05)
            g.step(NAMES[int(p.argmax())])
        scores.append(g.score)
        print(f"game {seed}: {g.score} apples, {g.steps} moves, ended by: {g.over}")
    if len(scores) > 1:
        print("average", sum(scores) / len(scores))
