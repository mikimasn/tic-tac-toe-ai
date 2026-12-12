import numpy as np
import pytest
import torch

import evaluate
from Engine import MCTSForest, MCTSTicTacToe, RolloutMCTSTicTacToe, random_openings


def test_openings_cover_every_legal_reply_exactly_once():
    game = RolloutMCTSTicTacToe()
    root = game.transpositionTable[game.rootnode]
    legal = set()
    for first, move in enumerate(root.possibleMoves):
        state = game._apply_move(root.gameState, move)
        legal.update((first, i) for i in range(len(game.get_possible_moves(state))))

    openings = random_openings(720, np.random.default_rng(42))
    assert openings.shape == (2, 720)
    assert set(map(tuple, openings.T)) == legal
    with pytest.raises(ValueError):
        random_openings(721, np.random.default_rng(42))


def test_match_swaps_budgets_and_scores_from_first_players_perspective(monkeypatch):
    calls = []

    def fake_games(player1, player2, openings, sims):
        calls.append((player1, player2, openings, sims))
        return [1, 0] if player1 == "A" else [-1, 1]

    monkeypatch.setattr(evaluate, "make_player", lambda spec, cpuct: spec)
    monkeypatch.setattr(evaluate, "play_games", fake_games)
    results = evaluate.match("A", "B", 2, (10, 100), 1.0, 0)
    assert results == [1, 0, 1, -1]
    assert calls[0][:2] == ("A", "B") and calls[1][:2] == ("B", "A")
    assert np.array_equal(calls[0][2], calls[1][2])
    assert calls[0][3] == (10, 100) and calls[1][3] == (100, 10)
    assert evaluate.summarize(results) == "W/D/L 2/1/1  score 0.625"


@pytest.mark.parametrize("shards, expected", [(1, [4]), (2, [2, 2]), (3, [2, 2])])
def test_batched_search_uses_shard_sized_inputs_and_normalized_priors(shards, expected):
    batches = []

    def model(inputs):
        batches.append(len(inputs))
        logits = torch.zeros(len(inputs), 81)
        logits[:, 0] = 100
        return logits, torch.zeros(len(inputs), 1)

    device = torch.device("cpu")
    forest = MCTSForest(model, device, shards=shards)
    for _ in range(4):
        forest.add_game(MCTSTicTacToe(model, device, forest))
    batches.clear()
    forest.execute_iterations(1)
    assert batches == expected
    for game in forest.games:
        root = game.transpositionTable[game.rootnode]
        assert sum(root.possibleMovesVisitCount) == 1
        assert min(root.possibleMovesProbabilityDist) > 0
        assert sum(root.possibleMovesProbabilityDist) == pytest.approx(1.0)
