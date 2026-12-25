"""Regression tests for the number of joints of the Reacher arm."""

import jax
import jax.numpy as jnp
import pytest

import gymnax


@pytest.mark.parametrize("num_joints", [1, 2, 3, 5])
def test_reacher_supports_any_number_of_joints(num_joints):
    """Observations and states stay inside their spaces for every arm length."""
    key = jax.random.key(0)
    env, params = gymnax.make("Reacher-misc", num_joints=num_joints)
    observation_space = env.observation_space(params)
    state_space = env.state_space(params)

    obs, state = env.reset(key, params)
    assert obs.shape == (3 * num_joints + 2,)
    assert bool(observation_space.contains(obs))
    assert bool(state_space.contains(state))

    action = env.action_space(params).sample(key)
    obs, state, *_ = env.step(key, state, action, params)
    assert obs.shape == (3 * num_joints + 2,)
    assert bool(observation_space.contains(obs))
    assert bool(state_space.contains(state))


def test_reacher_observation_order():
    """Cosines, sines, velocities and goal follow each other in the observation."""
    env, params = gymnax.make("Reacher-misc", num_joints=2)

    obs, state = env.reset(jax.random.key(0), params)

    expected = [
        *jnp.cos(state.angles),
        *jnp.sin(state.angles),
        *state.angle_vels,
        *state.goal_xy,
    ]
    assert jnp.array_equal(obs, jnp.array(expected))
