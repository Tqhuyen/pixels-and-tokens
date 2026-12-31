import json, glob, collections, sys
import c4_core as C
R = collections.defaultdict(dict)
for f in sorted(glob.glob("games/*.json", recursive=True)):
    g = json.load(open(f))
    pass
    if g["result"] in ("win", "loss", "draw"): R[g["model"]][(g["seed"], g["llm"])] = g

def wins_at(g, who):
    """columns where `who` would win by playing now"""
    out = []
    for c in g.legal():
        h = C.Game(); h.board = [r[:] for r in g.board]; h.moves = g.moves if "XO"[len(g.moves) % 2] == who else g.moves + "?"
        h.play(c)
        if h.winner == who: out.append(c)
    return out

def replay(x):
    g = C.Game(x["seed"]); me = x["llm"]; st = {"llm": collections.Counter(), "tiny": collections.Counter()}; ev = []
    for ch in x["moves"][len(g.moves):]:
        c = int(ch); side = "llm" if g.turn == me else "tiny"; other = "O" if g.turn == "X" else "X"
        w, b = wins_at(g, g.turn), wins_at(g, other)
        if w:
            st[side]["win_chance"] += 1; st[side]["win_missed"] += c not in w
            if c not in w: ev.append((len(g.moves), side, "missed win", c, w))
        elif b:
            st[side]["must_block"] += 1; st[side]["block_missed"] += c not in b
            if len(b) == 1 and c != b[0]: ev.append((len(g.moves), side, "missed block", c, b))
        g.play(c)
    assert (g.winner == me) == (x["result"] == "win")
    return st, ev

out = {}
for m, games in R.items():
    tot = {"llm": collections.Counter(), "tiny": collections.Counter()}; evs = []
    res = collections.Counter(); byside = {"X": collections.Counter(), "O": collections.Counter()}
    for k, x in sorted(games.items()):
        st, ev = replay(x)
        for s in tot: tot[s] += st[s]
        evs += [(k, *e) for e in ev if e[1] == "llm"]
        res[x["result"]] += 1; byside[x["llm"]][x["result"]] += 1
    calls = [l for x in games.values() for l in x["log"]]
    out[m] = dict(n=len(games), res=dict(res), side={s: dict(v) for s, v in byside.items()}, llm=dict(tot["llm"]), tiny=dict(tot["tiny"]),
                  cost=round(sum(l["cost"] for l in calls), 3), moves=len(calls), sec=round(sum(l["seconds"] for l in calls) / len(calls), 1),
                  tokens=round(sum(l["tokens_out"] or 0 for l in calls) / len(calls)))
    print(m, json.dumps(out[m])); print("  events", evs[:14])
json.dump(out, open("summary.json", "w"), indent=1)

def how(x):
    """how the lost game ended, seen at the model's last move"""
    g = C.Game(x["seed"]); me = x["llm"]; mv = x["moves"]
    for ch in mv[len(g.moves):-2]: g.play(int(ch))
    assert g.turn == me
    opp = "O" if me == "X" else "X"
    before = wins_at(g, opp); c = int(mv[-2])
    h = C.Game(); h.board = [r[:] for r in g.board]; h.moves = g.moves; h.play(c)
    after = wins_at(h, opp)
    if len(before) >= 2: return "two threats"
    if before and c in before: return "block opened next" if len(after) == 1 and after[0] == c else "two threats"
    if before: return "missed block"
    safe = []
    for d in g.legal():
        k = C.Game(); k.board = [r[:] for r in g.board]; k.moves = g.moves; k.play(d)
        if not wins_at(k, opp): safe.append(d)
    return "gave the winning square" if safe else "forced: every move lost"

for m, games in R.items():
    print(m, dict(collections.Counter(how(x) for x in games.values() if x["result"] == "loss")),
          [(k, len(x["moves"]), how(x)) for k, x in sorted(games.items()) if x["result"] == "loss"][:12])
