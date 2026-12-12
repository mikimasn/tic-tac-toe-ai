import argparse

from Engine import MCTSTicTacToe
from evaluate import DEVICE, load_model


def parse_move(text: str) -> int | None:
    text = text.strip().upper()
    if len(text) != 2 or not ("A" <= text[0] <= "I") or not ("1" <= text[1] <= "9"):
        return None
    return (int(text[1]) - 1) * 9 + ord(text[0]) - ord("A")


def move_name(move: int) -> str:
    return f"{chr(ord('A') + move % 9)}{move // 9 + 1}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Play Ultimate Tic-Tac-Toe against the trained engine")
    parser.add_argument("--weights", default="weights/step_400.pt")
    parser.add_argument("--sims", type=int, default=800, help="MCTS simulations per engine move (more = stronger)")
    parser.add_argument("--play-as", choices=["x", "o"], default="x", help="X moves first")
    args = parser.parse_args()
    if args.sims < 1:
        parser.error("--sims must be positive")

    game = MCTSTicTacToe(load_model(args.weights), DEVICE)
    human_cross = args.play_as == "x"
    print("Moves are entered as column + row, e.g. E5. 'A' marks fields where the next move is allowed.")
    while not game.is_finished():
        root = game.transpositionTable[game.rootnode]
        root.gameState.visualize_board()
        if root.gameState.crossNowPlaying == human_cross:
            text = input(f"Your move ({'X' if human_cross else 'O'}): ")
            if text.strip().lower() in ("q", "quit", "exit"):
                break
            move = parse_move(text)
            if move is None or move not in root.possibleMoves:
                print("Illegal move")
                continue
            game.step(root.possibleMoves.index(move))
        else:
            for _ in range(args.sims):
                game.perform_iteration()
            idx = game.select(0)
            value = root.possibleMovesEvalSum[idx] / root.possibleMovesVisitCount[idx]
            print(f"Engine plays {move_name(root.possibleMoves[idx])} (engine eval {value:+.2f})")
            game.step(idx)
    if game.is_finished():
        game.transpositionTable[game.rootnode].gameState.visualize_board(show_A=False)
        result = game.game_result()
        human_result = result if human_cross else -result
        print({1: "You won!", 0: "Draw", -1: "Engine won"}[human_result])
