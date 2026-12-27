"""Regression tests for the MetaMaze start position."""

import jax
import pytest

import gymnax


@pytest.mark.parametrize("maze_size", [3, 5, 7, 9, 11])
@pytest.mark.parametrize("rf_size", [3, 5, 7])
def test_meta_maze_starts_on_a_walkable_cell_at_the_centre(maze_size, rf_size):
    """The start is walkable and at most one cell away from the maze centre."""
    env, params = gymnax.make("MetaMaze-misc", maze_size=maze_size, rf_size=rf_size)

    _, state = env.reset(jax.random.key(0), params)

    row, col = state.pos.tolist()
    centre = env.env_map.shape[0] // 2
    assert bool(env.env_map[row, col])
    assert abs(row - centre) <= 1
    assert abs(col - centre) <= 1


def test_meta_maze_default_start_is_unchanged():
    """The registered 9 x 9 maze still starts in its exact centre."""
    env, params = gymnax.make("MetaMaze-misc")

    _, state = env.reset(jax.random.key(0), params)

    assert state.pos.tolist() == [5, 5]
