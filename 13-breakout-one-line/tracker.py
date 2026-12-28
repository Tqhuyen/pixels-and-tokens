"""The one-line Breakout player from the video: move the paddle's centre toward the ball. Plays the reference rules of breakout.py."""
import sys
from pathlib import Path

src = Path(__file__).with_name("breakout.py").read_text(encoding="utf8")
ns = {}
exec(src[: src.index("PLAN = [")], ns)  # the rules only, no JAX
Game = ns["Game"]


def track(g):
    centre = g.paddle + 1
    return "LEFT" if g.ball[0] < centre else "RIGHT" if g.ball[0] > centre else "STAY"


def play(seed):
    g = Game(seed)
    while not g.over:
        g.step(track(g))
    return g.score, g.over


if __name__ == "__main__":
    seeds = range(int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else range(1000, 1300)
    res = [play(s) for s in seeds]
    print("mean bricks", round(sum(r[0] for r in res) / len(res), 1), {k: sum(r[1] == k for r in res) for k in {r[1] for r in res}})
