import sys, pickle, random, numpy as np
sys.path.insert(0, r"C:/Users/HUYEN MINI PC/pixels-and-tokens/code/14-connect4-practice-partner")
sys.argv = ["connect4.py", '{"dtype": "float32"}']
import connect4 as R
import jax.numpy as jnp
import c4_core as C
p = pickle.load(open(r"C:/Users/HUYEN MINI PC/pixels-and-tokens/code/14-connect4-practice-partner/nets/selfplay.pkl", "rb"))
pn = C.load(C.dump(p)); md = 0
for s in range(40):
    g = C.Game(s); rg = R.Game(s)
    while g.over is None:
        lj, vj = R.net(p, jnp.asarray(R.picture_np(rg)[None], jnp.float32)); lj = np.asarray(lj)[0]
        ln, vn = C.forward(pn, g)
        lj = np.where(np.isfinite(ln), lj, -np.inf)
        md = max(md, float(np.nanmax(np.abs(np.where(np.isfinite(ln), ln - lj, 0)))))
        assert np.argmax(ln) == np.argmax(lj)
        c = random.Random(f"{s}/{len(g.moves)}").choice(g.legal()); g.play(c); rg.play(c)
print("max logit diff", md)
# tiny vs depth-4 searcher on seeds 0..9, both sides
res = []
for s in range(10):
    for tiny_x in (True, False):
        g = C.Game(s)
        while g.over is None:
            if (g.turn == "X") == tiny_x: g.play(int(np.argmax(C.forward(pn, g)[0])))
            else: g.play(R.search(g.relative(), len(g.moves), 4))
        res.append(("win" if g.winner == ("X" if tiny_x else "O") else "draw" if g.over == "draw" else "loss"))
print("tiny vs d4:", {k: res.count(k) for k in set(res)}, len(C.dump(p)))
