# Training a Tiny AI to Beat GPT-6 at Snake

A network with 132,077 parameters learns Snake from a 10x10 picture, starting from random numbers. Language models play the same seeded games by reading the board as text.

**[Play against it in your browser](https://tqhuyen.github.io/pixels-and-tokens/snake)**

## Results

The board has 10x10 squares and the snake starts with length 3, so a perfect game is 97 apples. A game also ends after 100 moves without an apple.

| Player | Ten games (seeds 0 to 9) | Average |
|---|---|---|
| Tiny network, after 1 hour | 97, 97, 91, 97, 79, 97, 93, 97, 97, 40 | 88.5 |
| GPT-6.2 Sol | 97, 97, 46, 97, 97, 50, 97, 61, 37, 97 | 77.6 |
| GPT-6.3 Astra | 97, 97, 42, 97, 63, 26, 64, 22, 97, 42 | 64.7 |
| GPT-6 Luna | 39, 37, 20, 34, 25, 38, 13, 16, 32, 17 | 27.1 |
| gpt-oss-120b (3 games, seeds 0 to 2) | 34, 31, 34 | 33.0 |
| GPT-5.4 nano, no reasoning | 1, 0, 0, 1, 0, 1, 0, 1, 1, 1 | 0.6 |
| Program written by GPT-6.3 Astra | 97, 97, 97, 97, 97, 97, 97, 97, 97, 97 | 97 |

The network passes GPT-6.3 Astra's average (64.7) after about 8 minutes of training and GPT-6.2 Sol's (77.6) after 12 min 53 s, when it has played 187.7 million moves.

On 4,096 other games the finished network averages 88.3 apples and fills the whole board in 69% of them.

| Training time (one L4 GPU) | Moves played | Games played | Average apples in 512 games | Perfect games |
|---|---|---|---|---|
| 0 | 0 | 0 | 0.03 | 0% |
| 1 min | 13.6 million | 1.12 million | 11.8 | 0% |
| 2 min | 28.3 million | 1.20 million | 27.9 | 0% |
| 5 min | 72.4 million | 1.27 million | 63.3 | 0% |
| 8 min | 116 million | 1.31 million | 72.4 | 13% |
| 15 min | 204 million | 1.40 million | 82.0 | 38% |
| 60 min | 879 million | 2.15 million | 88.3 (4,096 games) | 69% |

The same hour on a free Kaggle T4 gives 566 million moves, an average of 85.7 and 68% perfect games. A network with twice as many filters and six layers gets 81.6 on that T4, because it plays only 168 million moves in 66 minutes.

## What went wrong on the way

- **No hunger rule, dying costs 1 point.** After 3 minutes, 84 of 512 snakes stop eating and go in circles until the limit of 2,000 moves.
- **No hunger rule, dying costs 10 points.** After 3 minutes, 509 of 512 do it. They go to the same corner of the board and stay there.
- **The fix.** 100 moves without an apple end the game. The network sees it coming, because the apple in its picture gets darker.

## What the last 55 minutes teach it

Measured on 60 games at each point, while the snake is 40 to 60 squares long:

| Training time | Pieces the empty space is cut into | Moves with the empty space in one piece |
|---|---|---|
| 4 min | 5.1 | 0% |
| 10 min | 1.9 | 43% |
| 60 min | 1.4 | 64% |

## Files

| File | What it does |
|---|---|
| `play.py` | Plays the ten games with the trained network. Needs only NumPy. `--show 3` draws game 3 in the terminal |
| `network.npz` | The trained network |
| `train.py` | The game, the network and PPO in JAX. `python train.py '{"name": "main", "minutes": 60}'` |
| `train_colab.ipynb` | The same training in Colab |
| `snake.py` | The rules, the prompt for the language models and the parser for their answers |
| `program.py` | The prompt for writing a Snake program, and the runner that plays it |
| `results.json` | All moves of all games above |

## How the language models play

Each call gets the rules, the board as text, the coordinates of the snake and the apple, and no memory of earlier calls. The model may think as long as it wants and may answer with one move or several. It is asked again when it eats an apple or runs out of moves. Reasoning effort is the default of each API.

The network trains on moves it samples and is tested on its best move. The seeds of the ten games were fixed before any model played.
