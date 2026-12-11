"""Regression tests for the GaussianBandit observation space."""

import jax
import jax.numpy as jnp
import pytest

from gymnax.environments.misc.gaussian_bandit import GaussianBandit


@pytest.mark.parametrize("normalize_time", [True, False])
def test_gaussian_bandit_observations_stay_inside_observation_space(normalize_time):
    """Every observation of an episode lies inside the declared Box."""
    env = GaussianBandit()
    params = env.default_params.replace(normalize_time=normalize_time)
    space = env.observation_space(params)
    key = jax.random.key(0)

    key, reset_key = jax.random.split(key)
    observation, state = env.reset(reset_key, params)
    assert bool(space.contains(observation))
    if normalize_time:
        assert float(observation[3]) < 0.0

    saw_negative_reward = False
    for step in range(params.max_steps_in_episode):
        key, step_key = jax.random.split(key)
        observation, state, _, _, truncated, info = env.step(
            step_key, state, step % 2, params
        )
        final_observation = info["final_observation"]
        assert bool(space.contains(observation))
        assert bool(space.contains(final_observation))
        assert bool(truncated) == (step == params.max_steps_in_episode - 1)
        saw_negative_reward = saw_negative_reward or float(final_observation[0]) < 0.0
    assert saw_negative_reward
    assert bool(jnp.isclose(final_observation[3], space.high[3]))


@pytest.mark.parametrize("normalize_time", [True, False])
def test_gaussian_bandit_observation_space_supports_jitted_params(normalize_time):
    """`observation_space` accepts traced `params` inside `jax.jit`."""
    env = GaussianBandit()
    params = env.default_params.replace(
        normalize_time=normalize_time, max_steps_in_episode=200
    )
    key = jax.random.key(0)
    observation, state = env.reset(key, params)
    state = state.replace(time=jnp.array(params.max_steps_in_episode - 1, jnp.float32))
    _, _, _, _, truncated, info = env.step(key, state, 1, params)

    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))
    assert bool(truncated)
    assert bool(contains_jit(params, observation))
    assert bool(contains_jit(params, info["final_observation"]))
