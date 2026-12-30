"""Tests for the Pong-misc ball dynamics."""

import jax
import jax.numpy as jnp
import pytest

import gymnax


@pytest.mark.parametrize(
    ("row", "row_velocity", "expected_row", "expected_row_velocity"),
    [
        (0.0, -1, 1.0, 1),
        (1.0, -3, 2.0, 3),
        (2.0, -2, 0.0, -2),
        (29.0, 1, 28.0, -1),
        (28.0, 3, 27.0, -3),
        (27.0, 2, 29.0, 2),
    ],
)
def test_pong_ball_bounces_off_both_walls(
    row, row_velocity, expected_row, expected_row_velocity
):
    """The ball is mirrored at row 0 and at the last row, as in batch_pong_poc."""
    env, params = gymnax.make("Pong-misc")
    key = jax.random.key(0)
    _, state = env.reset(key, params)
    state = state.replace(
        ball_position=jnp.array([row, 20.0]),
        ball_velocity=jnp.array([row_velocity, 1]),
    )

    _, next_state, _, _, _, _ = env.step(key, state, 0, params)

    assert next_state.ball_position.tolist() == [expected_row, 21.0]
    assert next_state.ball_velocity.tolist() == [expected_row_velocity, 1]
