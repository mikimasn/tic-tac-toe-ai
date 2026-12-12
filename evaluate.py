import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from statistics import median
from typing import Callable

import numpy as np
import torch
from torch import nn

from Engine import (
    MCTSForest,
    MCTSForestParticipant,
    MCTSTicTacToe,
    RolloutMCTSTicTacToe,
    GameState,
    jit_seed,
    random_openings,
)
from Model import PolicyNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_BLOCKS = 8

PlayerFactory = Callable[[MCTSForest[GameState, int]], MCTSForestParticipant[GameState, int]]


def load_model(path: str) -> nn.Module:
    model = PolicyNet(num_blocks=NUM_BLOCKS)
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(DEVICE).eval()


# player spec: path to weights, "random-net" (untrained network) or "rollout" (MCTS with random playouts)
def make_player(spec: str, cpuct: float) -> tuple[nn.Module | None, PlayerFactory]:
    if spec == "rollout":
        return None, lambda forest: RolloutMCTSTicTacToe(forest, cpuct=cpuct)
    if spec == "random-net":
        model = PolicyNet(num_blocks=NUM_BLOCKS).to(DEVICE).eval()
    else:
        model = load_model(spec)
    return model, lambda forest: MCTSTicTacToe(model, DEVICE, forest, cpuct=cpuct)


# player1 plays X in every game, returns results from player1 perspective
def play_games(
    player1: tuple[nn.Module | None, PlayerFactory],
    player2: tuple[nn.Module | None, PlayerFactory],
    openings: np.ndarray,
    sims: tuple[int, int],
) -> list[int]:
    forests = [MCTSForest[GameState, int](player1[0], DEVICE), MCTSForest[GameState, int](player2[0], DEVICE)]
    num_games = openings.shape[1]
    for _ in range(num_games):
        forests[0].add_game(player1[1](forests[0]))
        forests[1].add_game(player2[1](forests[1]))
    for ply in range(openings.shape[0]):
        for idx in range(num_games):
            for forest in forests:
                forest.make_game_move(idx, int(openings[ply, idx]))
    to_move = openings.shape[0] % 2
    while not forests[0].are_all_finished():
        active = forests[to_move]
        active.execute_iterations(sims[to_move])
        for idx in range(num_games):
            selected = active.select_in_game(idx, 0)
            if selected is not None:
                for forest in forests:
                    forest.make_game_move(idx, selected)
        to_move = 1 - to_move
    return [game.game_result() for game in forests[0].games]


def _match_batch(
    spec1: str, spec2: str, openings: np.ndarray, sims: tuple[int, int], cpuct: float, seed: int, batch_id: int
) -> tuple[list[int], list[int]]:
    # All batches use the same untrained network and different playout streams.
    torch.manual_seed(seed)
    jit_seed(seed + batch_id)
    player1, player2 = make_player(spec1, cpuct), make_player(spec2, cpuct)
    as_x = play_games(player1, player2, openings, sims)
    as_o = [-r for r in play_games(player2, player1, openings, sims[::-1])]
    return as_x, as_o


def match(
    spec1: str, spec2: str, pairs: int, sims: tuple[int, int], cpuct: float, seed: int, workers: int = 1
) -> list[int]:
    """Return scores as X, then as O in the same opening order."""
    openings = random_openings(pairs, np.random.default_rng(seed))
    if min(sims) < 1 or not 1 <= workers <= pairs:
        raise ValueError("use positive simulation counts and between 1 and 'pairs' workers")
    if workers == 1:
        as_x, as_o = _match_batch(spec1, spec2, openings, sims, cpuct, seed, 0)
        return as_x + as_o

    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(_match_batch, spec1, spec2, batch, sims, cpuct, seed, i)
            for i, batch in enumerate(np.array_split(openings, workers, axis=1))
        ]
        batches = [job.result() for job in jobs]
    return [result for side in (0, 1) for batch in batches for result in batch[side]]


def summarize(results: list[int]) -> str:
    wins, draws, losses = (results.count(outcome) for outcome in (1, 0, -1))
    score = (wins + 0.5 * draws) / len(results)
    return f"W/D/L {wins}/{draws}/{losses}  score {score:.3f}"


def _measure_search(run: Callable[[int], None], sims: int, games: int) -> float:
    run(50)  # warm up Numba, PyTorch and the search trees
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    run(sims)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return games * sims / (time.perf_counter() - start)


def benchmark(spec: str, sims: int, num_games: int, cpuct: float, shards: int, repeats: int = 5):
    if min(sims, num_games, shards, repeats) < 1:
        raise ValueError("sims, games, shards and repeats must be positive")
    model, factory = make_player(spec, cpuct)
    singles, batches = [], []
    for _ in range(repeats):
        game = (
            MCTSTicTacToe(model, DEVICE, cpuct=cpuct)
            if model is not None
            else RolloutMCTSTicTacToe(cpuct=cpuct)
        )

        def run_single(count: int):
            for _ in range(count):
                game.perform_iteration()

        singles.append(_measure_search(run_single, sims, 1))
        forest = MCTSForest[GameState, int](model, DEVICE, shards=shards)
        for _ in range(num_games):
            forest.add_game(factory(forest))
        batches.append(_measure_search(forest.execute_iterations, sims, num_games))
        forest.clear()

    single, batched = median(singles), median(batches)
    device_name = torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else "CPU"
    print(f"{spec} on {device_name} (median of {repeats} runs, {sims} simulations per game)")
    print(
        f"Single game {single:.0f} sims/s, {num_games} games batched (shards={shards}) "
        f"{batched:.0f} sims/s ({batched / single:.1f}x)"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Ultimate Tic-Tac-Toe agents")
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("match", help="play player1 vs player2, every opening with both colors")
    m.add_argument("player1", help="weights path, 'random-net' or 'rollout'")
    m.add_argument("player2", help="weights path, 'random-net' or 'rollout'")
    m.add_argument("--pairs", type=int, default=50, help="number of random openings (games = 2 * pairs)")
    m.add_argument("--sims", type=int, default=400, help="MCTS simulations per move")
    m.add_argument(
        "--sims2", type=int, default=None, help="simulations per move for player2 (default: --sims)"
    )
    m.add_argument("--cpuct", type=float, default=1)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument(
        "--workers", type=int, default=1, help="split opening pairs among processes (changes playout streams)"
    )
    b = sub.add_parser("benchmark", help="measure simulations per second")
    b.add_argument("player", help="weights path, 'random-net' or 'rollout'")
    b.add_argument("--sims", type=int, default=400)
    b.add_argument("--games", type=int, default=128)
    b.add_argument("--repeats", type=int, default=5)
    b.add_argument("--shards", type=int, default=1)
    b.add_argument("--cpuct", type=float, default=1)
    args = parser.parse_args()

    if args.command == "match":
        sims = (args.sims, args.sims2 if args.sims2 is not None else args.sims)
        results = match(args.player1, args.player2, args.pairs, sims, args.cpuct, args.seed, args.workers)
        print(f"{args.player1} ({sims[0]} sims) vs {args.player2} ({sims[1]} sims): {summarize(results)}")
    else:
        benchmark(args.player, args.sims, args.games, args.cpuct, args.shards, args.repeats)
