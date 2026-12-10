"""Regression tests for the GaussianBandit observation space."""

import jax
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
    for step in range(params.max_steps_in_episode):
        key, step_key = jax.random.split(key)
        observation, state, _, _, _, _ = env.step(step_key, state, step % 2, params)
        assert bool(space.contains(observation))
