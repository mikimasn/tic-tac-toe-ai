# AlphaZero-style Ultimate Tic-Tac-Toe

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

I trained this agent on **over 200,000 self-play games** using a single GPU. A residual network guides Monte Carlo tree search (MCTS) by ranking moves and estimating the expected outcome of each position.

With 400 simulations per move, the agent **won 89, drew 6 and lost 5** against a rollout MCTS opponent using 4,000 simulations per move. Batching inference across 128 games increased search throughput **12.5×** on an RTX 5060 Ti.

## Play

Use Python 3.11 or later in a virtual environment. The [trained weights](weights/step_400.pt) are included. The terminal client runs on CPU or CUDA.

```bash
python -m pip install -r requirements.txt
python play.py --sims 400
```

Enter a move such as `E5` or type `q` to quit. Use `--play-as o` to let the agent start. Each move sends the opponent to the corresponding small board. If that board is closed, they can play on any open board. Win three small boards in a row to win the game.

## Playing strength

The trained agent used 400 simulations per move in every match. I sampled 50 of the 720 legal two-move openings uniformly without replacement. Each agent played these openings once as X and once as O. Both agents selected the most visited move and reused their trees between moves.

| Opponent | Simulations per move | Wins | Draws | Losses | Score |
|:--|--:|--:|--:|--:|--:|
| Untrained network | 400 | 100 | 0 | 0 | 100% |
| Rollout MCTS | 400 | 98 | 2 | 0 | 99% |
| Rollout MCTS | 4,000 | 89 | 6 | 5 | 92% |
| Rollout MCTS | 20,000 | 59 | 27 | 14 | 72.5% |

Score counts a win as one point and a draw as half a point. The rollout baseline uses the same PUCT selection rule with uniform move priors and one random playout per leaf. A rollout is cheaper than a network evaluation, so simulation counts alone do not measure thinking time.

<details>
<summary>Reproduce the 100-game matches</summary>

I ran these matches on CPU with seed 0, five processes and one PyTorch thread per process. Each process plays both sides of ten openings. Keep the worker count fixed to reproduce the rollout random streams. Different hardware or library versions can change search decisions.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evaluate.py match weights/step_400.pt random-net --workers 5
python evaluate.py match weights/step_400.pt rollout --workers 5 --sims2 400
python evaluate.py match weights/step_400.pt rollout --workers 5 --sims2 4000
python evaluate.py match weights/step_400.pt rollout --workers 5 --sims2 20000
```

The defaults are `--pairs 50 --sims 400 --seed 0 --cpuct 1`. For a quick check, try `python evaluate.py match weights/step_400.pt rollout --pairs 2 --sims 20 --sims2 200`.

</details>

## Search throughput

[MCTSForest](Engine.py) advances independent games together. It collects the leaves that need a network evaluation and processes them in one GPU forward pass.

| Search configuration | Simulations per second |
|:--|--:|
| One game, individual evaluations | 1,773 |
| 128 games, batched evaluations | 22,186 |

The table shows median throughput across five runs on an NVIDIA GeForce RTX 5060 Ti and AMD Ryzen 9 9950X. Each run starts from the initial position, warms up for 50 simulations per game, then times 400 more per game. The speedup applies to total simulations per second across all games.

Run the benchmark in a GPU-enabled shell.

```bash
python evaluate.py benchmark weights/step_400.pt --games 128 --shards 1 --sims 400 --repeats 5
```

## Learning from self-play

[The network](Model.py) has eight residual blocks, 64 channels and 612,442 parameters. It sees three 9×9 planes encoding each player's stones and the legal moves. Two heads predict 81 move logits and a value between −1 and 1.

[The engine](Engine.py) uses a transposition table to share search statistics for equivalent positions. Numba compiles move generation, board scoring, input encoding and random playouts. The network learns from the search visit distribution and final game outcome, with rotations and reflections applied to both the board and move targets.

### Progress during training

I compared ten checkpoints against rollout MCTS using 400 versus 4,000 simulations per move. Each checkpoint played the same 25 openings from both sides in a separate 50-game evaluation. The score rose from 2% at step 20 to 91% at step 400. The small sample makes it hard to distinguish the later checkpoints.

![Score against rollout MCTS over 400 learner steps](docs/training-progress.svg)

<details>
<summary>Checkpoint results and evaluation settings</summary>

| Learner step | Wins | Draws | Losses | Score |
|--:|--:|--:|--:|--:|
| 20 | 0 | 2 | 48 | 2% |
| 60 | 5 | 13 | 32 | 23% |
| 100 | 20 | 10 | 20 | 50% |
| 140 | 32 | 9 | 9 | 73% |
| 180 | 34 | 9 | 7 | 77% |
| 220 | 39 | 1 | 10 | 79% |
| 260 | 39 | 4 | 7 | 82% |
| 300 | 47 | 2 | 1 | 96% |
| 340 | 39 | 6 | 5 | 84% |
| 400 | 42 | 7 | 1 | 91% |

Only the final weights are included. Run the following with the CPU settings above to reproduce the last row.

```bash
python evaluate.py match weights/step_400.pt rollout --pairs 25 --sims 400 --sims2 4000 --seed 0 --workers 1
```

</details>

### Design decisions

- **Asynchronous self-play.** Four workers each play 128 games concurrently. Each worker copies the latest published network before starting a group of games. Games already in progress can finish after the learner advances. The learner starts once workers have submitted at least four batches. It checks the model on the available positions before training and can sample new positions as they arrive.
- **No gating.** An early version required a new network to win 55% of a 30-game match before workers could use it. A few games could flip that decision and leave workers playing with an older network. Periodic matches now only track progress.
- **Exploration.** The original run added Dirichlet noise to the first move's sampling distribution. AlphaZero adds it to the root priors before each search. Testing that change would require a new training run.

### Train and test

The original run took about 16 hours across three sessions. The released checkpoint came from 400 learner steps, with 200 simulations per move through step 260 and 400 thereafter. Each step includes multiple AdamW updates with batches of 1,024 positions. The loss combines cross-entropy over legal moves with mean squared error for the value prediction.

The released weights predate fixes to weight sharing, validation of partial batches and normalization of move priors. A new run will differ because workers run asynchronously.

```bash
python train_parallel.py
```

Edit the constants at the top of [train_parallel.py](train_parallel.py) to configure training. The script saves a checkpoint every 20 steps in `SAVE_PATH` and runs until you press Ctrl+C. To follow the original schedule, stop after step 260, set `LOAD_FROM_CHECKPOINT = "checkpoint13/step_260.pt"` and `NUM_ITERS = 400`, then restart and stop after step 400.

Training uses about 620 MiB of shared memory for the replay buffer alone. Checkpoints include the optimizer and step number. The smaller file in `weights/` contains only the network parameters.

```bash
python -m pip install pytest
python -m pytest -q
```

I used an AI coding assistant to help write the evaluation scripts, tests, terminal client and documentation, and to fix issues in search and training.
