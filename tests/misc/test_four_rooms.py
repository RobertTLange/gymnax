"""Regression tests for the FourRooms coordinate dtypes."""

import jax
import jax.numpy as jnp

import gymnax
from gymnax.wrappers import gym as wrappers


def test_four_rooms_observation_space_declares_the_coordinate_dtype():
    """The declared Box matches the integer coordinate observation."""
    env, params = gymnax.make("FourRooms-misc")
    space = env.observation_space(params)
    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))

    observation, _ = env.reset(jax.random.key(0), params)

    assert observation.dtype == jnp.int32
    assert space.dtype == jnp.int32
    assert bool(space.contains(observation))
    assert bool(contains_jit(params, observation))


def test_four_rooms_observation_space_contains_sampled_episodes():
    """Every sampled start and goal position stays inside the declared space."""
    env, params = gymnax.make("FourRooms-misc")
    params = params.replace(resample_init_pos=True, resample_goal_pos=True)
    space = env.observation_space(params)

    for seed in range(5):
        observation, _ = env.reset(jax.random.key(seed), params)
        assert bool(space.contains(observation))


def test_four_rooms_observation_inside_the_space_through_the_gymnasium_wrapper():
    """Gymnasium's stricter Box.contains accepts the wrapped observation."""
    env, params = gymnax.make("FourRooms-misc")
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)

    observation, _ = wrapped.reset(seed=0)

    assert wrapped.observation_space.contains(observation)


def test_four_rooms_state_space_declares_the_coordinate_dtype():
    """The state space declares the integer positions it describes."""
    env, params = gymnax.make("FourRooms-misc")
    state_space = env.state_space(params)

    _, state = env.reset(jax.random.key(0), params)

    assert state_space.spaces["pos"].dtype == jnp.int32
    assert state_space.spaces["goal"].dtype == jnp.int32
    assert bool(state_space.contains(state))
