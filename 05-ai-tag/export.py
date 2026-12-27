"""Footage for the film, from the saved networks of a run.

python export.py games <run folder> <net tag or final> <out.json> '{"seeds": [0, 20], "greedy": true, "c": "<other run>/net_x.pkl"}'
    seeded games on the reference rules, every position of every tick
python export.py swarm <run folder> <net tag> <out.bin>
    the 256 rooms the run saved at that moment: header [ticks, rooms, agents], then uint8 x, y
"""
import json, pickle, sys
from pathlib import Path

mode, run, which, out = sys.argv[1:5]
extra = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
run = Path(run)
c = json.load(open(run / "log.json"))["cfg"]
sys.argv = ["tag.py", json.dumps({"chasers": extra.get("chasers", c["chasers"]), "room": c["room"]})]
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import tag as T

name = lambda w: run / (f"net_{w}.pkl" if w != "final" else "net_final.pkl")
if mode == "games":
    P = pickle.load(open(name(which), "rb"))
    for side in "cr":  # a side can come from another run or another moment
        if side in extra:
            P[side] = pickle.load(open(run.parent / extra[side], "rb"))[side]
    seeds = range(*extra.get("seeds", [0, 20]))
    games = []
    for g in T.official(P, seeds, extra.get("greedy", True)):
        ref = T.Game(g["seed"], T.K)
        pos = [[list(p) for p in ref.pos]]
        for m in g["moves"]:
            ref.tick([T.NAMES["SUDLR".index(x)] for x in m[:-1]], T.NAMES["SUDLR".index(m[-1])])
            pos.append([list(p) for p in ref.pos])
        assert ref.over == g["over"] and ref.steps == g["steps"], (g["seed"], ref.over, g["over"])
        games.append(dict(seed=g["seed"], over=g["over"], steps=g["steps"], pos=pos))
    Path(out).write_text(json.dumps(games, separators=(",", ":")))
    print(out, len(games), "games", sum(g["over"] == "caught" for g in games), "caught", "mean ticks", round(float(np.mean([g["steps"] for g in games])), 1))
elif mode == "swarm":
    pos = np.load(run / f"swarm_{which}.npz")["pos"]
    Path(out).write_bytes(np.array(pos.shape[:3], np.uint16).tobytes() + pos.astype(np.uint8).tobytes())
    print(out, pos.shape)
