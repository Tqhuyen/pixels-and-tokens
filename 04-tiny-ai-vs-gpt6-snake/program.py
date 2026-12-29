"""Ask a language model for a Snake program, then let the program play the seeded games.

python program.py run <file.py> [games]     plays an already written program
"""
import ast, json, re, subprocess, sys, time
from pathlib import Path
from snake import MOVES, RULES, Game

ASK = f"""{RULES}

Write a Python program that plays this game. It must define
    def next_move(snake, apple):
snake is a list of (x, y) cells from head to tail, apple is an (x, y) cell. Return "UP", "DOWN", "LEFT" or "RIGHT".
The function is called once before every move. You can keep state in global variables: a new game starts when len(snake) == 3.
Use only the Python standard library. The score is the average over many games, so aim for perfect games.
Reply with the complete program in one ```python block."""

SAFE = {"collections", "heapq", "random", "math", "itertools", "functools", "typing", "dataclasses", "copy", "bisect", "time", "__future__"}
BANNED = {"open", "exec", "eval", "compile", "__import__", "globals", "input", "breakpoint", "getattr", "setattr", "vars"}


def extract(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len) if blocks else ""


def check(code):
    """Refuse anything that could touch files, processes or the network."""
    for n in ast.walk(ast.parse(code)):
        if isinstance(n, ast.Import) and any(a.name.split(".")[0] not in SAFE for a in n.names):
            return "import " + n.names[0].name
        if isinstance(n, ast.ImportFrom) and (n.module or "").split(".")[0] not in SAFE:
            return "from " + str(n.module)
        if isinstance(n, ast.Name) and n.id in BANNED:
            return n.id
        if isinstance(n, ast.Attribute) and n.attr.startswith("__"):
            return n.attr
    return None


def play(path, games):
    code = Path(path).read_text(encoding="utf8")
    assert check(code) is None, check(code)
    ns = {"__name__": "program"}
    exec(compile(code, str(path), "exec"), ns)
    res = []
    for seed in range(games):
        g, mv, err, t = Game(seed), [], None, time.time()
        while g.over is None:
            try:
                m = ns["next_move"](list(g.snake), g.apple)
            except Exception as e:
                m, err = None, f"{type(e).__name__}: {e}"
            if m not in MOVES:
                g.over = "crash"
                break
            g.step(m)
            mv.append(m[0])
        res.append(dict(seed=seed, score=g.score, over=g.over, steps=g.steps, moves="".join(mv), error=err, seconds=round(time.time() - t, 2)))
    return res


def run(path, games=20, limit=900):
    """Plays in a separate process with a time limit."""
    p = subprocess.run([sys.executable, __file__, "run", str(path), str(games)], capture_output=True, text=True, timeout=limit)
    return json.loads(p.stdout) if p.returncode == 0 else {"error": p.stderr[-400:]}


if __name__ == "__main__":
    print(json.dumps(play(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 20)))
