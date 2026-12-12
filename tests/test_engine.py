import os

import numpy as np
import pytest
import torch

from Engine import (
    GameState,
    MCTSTicTacToe,
    RolloutMCTSTicTacToe,
    jit_random_playout,
    jit_score_game,
    jit_score_subboard,
    jit_seed,
)
from Model import PolicyNet

WEIGHTS = os.path.join(os.path.dirname(__file__), "..", "weights", "step_400.pt")


def empty_state() -> GameState:
    return GameState(True, -1, np.zeros(81, dtype=np.int8), np.full(9, -2), False)


def cell(subboard: int, pos: int) -> int:
    return ((subboard // 3) * 3 + pos // 3) * 9 + (subboard % 3) * 3 + pos % 3


def engine() -> MCTSTicTacToe:
    return RolloutMCTSTicTacToe()


@pytest.mark.parametrize(
    "line", [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
)
def test_score_subboard_lines(line):
    for player, expected in ((1, 1), (2, -1)):
        board = np.zeros(9, dtype=np.int8)
        board[list(line)] = player
        assert jit_score_subboard(board) == expected


def test_score_subboard_draw_and_unfinished():
    full = np.array([1, 2, 1, 1, 2, 2, 2, 1, 1], dtype=np.int8)
    assert jit_score_subboard(full) == 0
    unfinished = full.copy()
    unfinished[4] = 0
    assert jit_score_subboard(unfinished) == -2


def test_score_game():
    assert jit_score_game(np.array([-1, -1, -1, 1, 1, -2, -2, -2, -2])) == -1
    assert jit_score_game(np.array([1, 0, -2, 0, 1, -2, -2, -2, 1])) == 1
    # line of drawn subboards is not a win
    assert jit_score_game(np.array([0, 0, 0, 1, -1, -2, -2, -2, -2])) == -2
    # every subboard decided without a line is a draw
    assert jit_score_game(np.array([1, -1, 1, 1, -1, -1, -1, 1, 0])) == 0


def test_moves_are_sent_to_matching_subboard():
    game = engine()
    state = empty_state()
    assert len(game.get_possible_moves(state)) == 81
    state = game._apply_move(state, cell(4, 2))
    assert not state.crossNowPlaying and state.nowallowed == 2
    assert sorted(game.get_possible_moves(state)) == sorted(cell(2, p) for p in range(9))


def test_sent_to_decided_subboard_allows_any_open_subboard():
    game = engine()
    state = empty_state()
    state.board[[cell(0, 0), cell(0, 1)]] = 1
    state.board[[cell(0, 3), cell(0, 4)]] = 2
    state.nowallowed = 0
    state = game._apply_move(state, cell(0, 2))
    assert state.wins[0] == 1 and state.nowallowed == 2
    # O is sending X back to subboard 0, which is already won
    state = game._apply_move(state, cell(2, 0))
    assert state.nowallowed == -1
    moves = game.get_possible_moves(state)
    assert all(state.wins[(m // 27) * 3 + (m % 9) // 3] == -2 and state.board[m] == 0 for m in moves)
    assert len(moves) == 81 - 9 - 1


def test_embedding_matches_legal_moves():
    game = engine()
    state = game._apply_move(empty_state(), cell(4, 2))
    encoded = state.embed_board()
    assert encoded[1].sum() == 1 and encoded[0].sum() == 0
    legal = set(int(i) for i in torch.nonzero(encoded[2].reshape(81)).flatten())
    assert legal == set(game.get_possible_moves(state))


def transform_state(state: GameState, transform) -> GameState:
    position = lambda idx3: transform(np.arange(9).reshape(3, 3)).reshape(9).tolist().index(idx3)
    board = transform(state.board.reshape(9, 9)).reshape(81).copy()
    wins = transform(state.wins.reshape(3, 3)).reshape(9).copy()
    nowallowed = position(state.nowallowed) if state.nowallowed >= 0 else -1
    return GameState(state.crossNowPlaying, nowallowed, board, wins, state.finished)


# training data is augmented with 4 rotations and their mirror images, they must be symmetries of the game
def test_augmentation_is_a_symmetry():
    game = engine()
    rng = np.random.default_rng(0)
    state = empty_state()
    for _ in range(25):
        moves = game.get_possible_moves(state)
        state = game._apply_move(state, moves[rng.integers(len(moves))])
        encoded = state.embed_board()
        for k in range(4):
            rotated = torch.rot90(encoded, k, dims=[1, 2])
            assert torch.equal(transform_state(state, lambda a: np.rot90(a, k)).embed_board(), rotated)
            assert torch.equal(
                transform_state(state, lambda a: np.fliplr(np.rot90(a, k))).embed_board(),
                torch.flip(rotated, dims=[2]),
            )


def test_random_playout_finishes():
    jit_seed(0)
    state = empty_state()
    results = [jit_random_playout(state.board, state.wins, -1, True) for _ in range(200)]
    assert set(results) <= {-1, 0, 1}


def test_mcts_finds_winning_move():
    # X won subboards 0 and 1 and has two in a row in subboard 2, winning move: subboard 2, position 2
    state = empty_state()
    for move in [cell(0, p) for p in (0, 1, 2)] + [cell(1, p) for p in (0, 1, 2)] + [cell(2, 0), cell(2, 1)]:
        state.board[move] = 1
    for move in [cell(b, p) for b in (5, 6, 7, 8) for p in (0, 1)]:
        state.board[move] = 2
    state.wins[0], state.wins[1] = 1, 1
    state.nowallowed = 2
    jit_seed(0)
    game = RolloutMCTSTicTacToe(start_state=state)
    for _ in range(500):
        game.perform_iteration()
    root = game.transpositionTable[game.rootnode]
    assert root.possibleMoves[game.select(0)] == cell(2, 2)


@pytest.mark.skipif(not os.path.exists(WEIGHTS), reason="no trained weights")
def test_trained_weights_load():
    model = PolicyNet(num_blocks=8)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    model.eval()
    with torch.inference_mode():
        policy, value = model(empty_state().embed_board().unsqueeze(0))
    assert policy.shape == (1, 81) and value.shape == (1, 1)
    assert -1 <= value.item() <= 1
