"""Snake rules shared by every player in this project: the tiny network, the LLMs and the code the LLMs write."""
import random

SIZE, HUNGER = 10, 100
MOVES = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}


class Game:
    """Same seed, same apples: apple k goes to the first free cell of a shuffled board that depends only on (seed, k)."""

    def __init__(self, seed):
        self.seed, self.snake = seed, [(4, 5), (3, 5), (2, 5)]  # head first
        self.score = self.steps = self.hungry = 0
        self.over = None  # "wall", "body", "hunger" or "full"
        self.apple = self._apple()

    def _apple(self):
        cells = [(x, y) for y in range(SIZE) for x in range(SIZE)]
        random.Random(f"{self.seed}/{self.score}").shuffle(cells)
        taken = set(self.snake)
        return next((c for c in cells if c not in taken), None)

    def step(self, move):
        """Returns True if the snake ate."""
        assert self.over is None
        dx, dy = MOVES[move]
        head = (self.snake[0][0] + dx, self.snake[0][1] + dy)
        self.steps += 1
        if not (0 <= head[0] < SIZE and 0 <= head[1] < SIZE):
            self.over = "wall"
            return False
        eat = head == self.apple
        body = self.snake if eat else self.snake[:-1]  # the tail moves away unless the snake eats
        if head in body:
            self.over = "body"
            return False
        self.snake = [head] + body
        self.hungry = 0 if eat else self.hungry + 1
        if eat:
            self.score += 1
            self.apple = self._apple()
            if self.apple is None:
                self.over = "full"
        elif self.hungry >= HUNGER:
            self.over = "hunger"
        return eat

    def text(self):
        cell = {c: "o" for c in self.snake[1:-1]} | {self.snake[-1]: "t", self.snake[0]: "H", self.apple: "A"}
        return "\n".join(" ".join(cell.get((x, y), ".") for x in range(SIZE)) for y in range(SIZE))


RULES = f"""You are playing Snake on a {SIZE}x{SIZE} board.
x goes from 0 (left) to {SIZE - 1} (right). y goes from 0 (top) to {SIZE - 1} (bottom).
UP is y-1, DOWN is y+1, LEFT is x-1, RIGHT is x+1.
Each move, the head enters the next cell and the last tail cell moves away, so entering the tail cell is safe.
Eating an apple gives 1 point and makes the snake one cell longer. Then a new apple appears in a random free cell.
The game ends if the head leaves the board, if the head hits the body, or after {HUNGER} moves without an apple.
Your goal is the highest score. A perfect game fills the board: {SIZE * SIZE - 3} points."""


def prompt(g):
    cells = " ".join(f"({x},{y})" for x, y in g.snake)
    return f"""{RULES}

Board (H head, o body, t tail end, A apple, . free):
{g.text()}

Snake from head to tail: {cells}
Apple: ({g.apple[0]},{g.apple[1]})
Score: {g.score}. Moves since the last apple: {g.hungry}.

Choose your next moves. You can give one move or several. You will be asked again when they are used up or when you eat the apple.
Think as much as you want, then end with one line in this format:
MOVES: UP, UP, LEFT"""


def parse(text):
    """Moves on the last MOVES line, or [] if there is none."""
    for line in reversed((text or "").replace("*", "").replace("`", "").splitlines()):
        if "MOVES" in line.upper():
            return [w for w in line.upper().split("MOVES", 1)[1].replace(":", " ").replace(",", " ").replace(".", " ").split() if w in MOVES]
    return []
