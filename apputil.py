import time

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from IPython.display import clear_output


def update_board(current_board):
    # run one step of Conway's Game of Life (edges count as dead cells)
    board = np.asarray(current_board).astype(int)
    rows, cols = board.shape

    # pad with a border of dead cells so edge cells have 8 "neighbors"
    padded = np.pad(board, 1, mode='constant', constant_values=0)

    # count living neighbors by summing the 8 shifted copies of the board
    neighbors = np.zeros_like(board)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            neighbors += padded[1 + dr:1 + dr + rows, 1 + dc:1 + dc + cols]

    # a live cell survives with 2 or 3 neighbors;
    # a dead cell becomes alive with exactly 3 neighbors
    survives = (board == 1) & ((neighbors == 2) | (neighbors == 3))
    born = (board == 0) & (neighbors == 3)
    updated_board = (survives | born).astype(int)

    return updated_board


def play_game(board=None, max_steps=100, step=0, seen=None):
    # recursively play on a random 10 x 10 board until it dies out,
    # repeats a state, or hits max_steps; returns the final board
    if board is None:
        board = np.random.randint(2, size=(10, 10))
    if seen is None:
        seen = set()

    key = board.tobytes()
    if step >= max_steps or not board.any() or key in seen:
        return board
    seen.add(key)

    return play_game(update_board(board), max_steps, step + 1, seen)


def show_game(game_board, n_steps=10, pause=0.5):
    """
    Show `n_steps` of Conway's Game of Life, given the `update_board` function.

    Parameters
    ----------
    game_board : numpy.ndarray
        A binary array representing the initial starting conditions for
        Conway's Game of Life. In this array, 1 represents a "living" cell
        and 0 represents a "dead" cell.
    n_steps : int, optional
        Number of game steps to run through, by default 10
    pause : float, optional
        Number of seconds to wait between steps, by default 0.5
    """
    for step in range(n_steps):
        clear_output(wait=True)

        # update board
        game_board = update_board(game_board)

        # show board
        sns.heatmap(game_board, cmap='tab20c_r',
                    cbar=False, square=True, linewidths=1)
        plt.title(f'Board State at Step {step + 1}')
        plt.show()

        # wait for the next step
        if step + 1 < n_steps:
            time.sleep(pause)
