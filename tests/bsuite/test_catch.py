"""Regression tests for the Catch observation contract."""

import jax
import jax.numpy as jnp

import gymnax
from gymnax.wrappers import gym as wrappers


def test_catch_observation_space_declares_the_observation_dtype():
    """The declared Box matches the float observation Catch returns."""
    env, params = gymnax.make("Catch-bsuite")
    space = env.observation_space(params)

    observation, _ = env.reset(jax.random.key(0), params)

    assert observation.dtype == jnp.float32
    assert space.dtype == jnp.float32
    assert bool(space.contains(observation))


def test_catch_observation_stays_inside_the_space_after_a_step():
    """A stepped observation is still inside the declared space."""
    env, params = gymnax.make("Catch-bsuite")
    space = env.observation_space(params)
    key = jax.random.key(1)
    _, state = env.reset(key, params)

    observation, _, _, _, _, _ = env.step(key, state, 1, params)

    assert bool(space.contains(observation))


def test_catch_observation_inside_the_space_through_the_gymnasium_wrapper():
    """Gymnasium's stricter Box.contains accepts the wrapped observation."""
    env, params = gymnax.make("Catch-bsuite")
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)

    observation, _ = wrapped.reset(seed=0)

    assert wrapped.observation_space.contains(observation)
