"""Regression tests for environment observation and state space bounds."""

import jax
import jax.numpy as jnp
import pytest

import gymnax
from gymnax.environments import spaces
from gymnax.environments.misc.bernoulli_bandit import BernoulliBandit
from gymnax.environments.misc.meta_maze import MetaMaze
from gymnax.environments.misc.point_robot import PointRobot


@pytest.mark.parametrize("normalize_time", [True, False])
def test_meta_maze_observation_space_covers_rewards_punishments_and_time(
    normalize_time,
):
    """MetaMaze bounds cover goal rewards, negative punishments, and time."""
    env = MetaMaze()
    params = env.default_params.replace(
        reward=10.0,
        punishment=-2.0,
        normalize_time=normalize_time,
        max_steps_in_episode=200,
    )
    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))

    key = jax.random.key(0)
    obs, state = env.reset(key, params)
    assert bool(contains_jit(params, obs))

    # Step directly onto the goal and onto a wall to exercise both reward bounds.
    goal_state = state.replace(pos=state.goal - env.directions[0])
    _, _, reward, _, _, goal_info = env.step(key, goal_state, 0, params)
    assert float(reward) == 10.0
    assert bool(contains_jit(params, goal_info["final_observation"]))

    # Move into an outer wall at max_steps - 1 to exercise punishment and max time.
    wall_pos = jnp.array([env.rf_off, env.rf_off])
    wall_state = state.replace(
        pos=wall_pos, time=jnp.array(params.max_steps_in_episode - 1, dtype=jnp.float32)
    )
    obs, _, wall_reward, _, truncated, wall_info = env.step(key, wall_state, 0, params)
    assert float(wall_reward) == -2.0
    assert bool(truncated)
    assert bool(contains_jit(params, obs))
    assert bool(contains_jit(params, wall_info["final_observation"]))


@pytest.mark.parametrize("normalize_time", [True, False])
def test_bernoulli_bandit_observation_space_scales_with_episode_horizon(normalize_time):
    """BernoulliBandit time bounds match `max_steps_in_episode` beyond `t_max`."""
    env = BernoulliBandit()
    params = env.default_params.replace(
        normalize_time=normalize_time,
        max_steps_in_episode=200.0,
    )
    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))

    key = jax.random.key(0)
    obs, state = env.reset(key, params)
    assert bool(contains_jit(params, obs))

    end_state = state.replace(
        time=jnp.array(params.max_steps_in_episode - 1, dtype=jnp.float32)
    )
    obs, _, _, _, truncated, info = env.step(key, end_state, 1, params)
    assert bool(truncated)
    assert bool(contains_jit(params, obs))
    assert bool(contains_jit(params, info["final_observation"]))


@pytest.mark.parametrize("dense_reward", [True, False])
def test_point_robot_state_space_contains_continuous_states_and_converts(dense_reward):
    """PointRobot state space models continuous actions, rewards, and positions."""
    env = PointRobot()
    params = env.default_params.replace(dense_reward=dense_reward)
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    assert gym_state_space["last_action"].shape == (2,)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    assert bool(jax.jit(state_space.contains)(state))

    for _ in range(10):
        key, action_key, step_key = jax.random.split(key, 3)
        action = env.action_space(params).sample(action_key)
        _, state, _, _, _, _ = env.step(step_key, state, action, params)
        assert bool(jax.jit(state_space.contains)(state))


@pytest.mark.parametrize(
    "env_name",
    [
        "Asterix-MinAtar",
        "Freeway-MinAtar",
        "SpaceInvaders-MinAtar",
        "Pong-misc",
    ],
)
def test_state_spaces_contain_rollout_states_and_convert_to_gym(env_name):
    """Fixed MinAtar and Pong state spaces contain reset and rollout states."""
    env, params = gymnax.make(env_name)
    state_space = env.state_space(params)
    spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    assert bool(contains_jit(state))

    for _ in range(120):
        key, action_key, step_key = jax.random.split(key, 3)
        action = env.action_space(params).sample(action_key)
        _, state, _, _, _, _ = env.step(step_key, state, action, params)
        assert bool(contains_jit(state))
