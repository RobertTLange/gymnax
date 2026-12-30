"""Regression tests for environment observation and state space bounds."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gymnax
from gymnax.environments import spaces
from gymnax.environments.bsuite.umbrella_chain import UmbrellaChain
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
    space = env.observation_space(params)
    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))

    key = jax.random.key(0)
    obs, state = env.reset(key, params)
    assert bool(space.contains(obs))
    assert bool(contains_jit(params, obs))

    # Step directly onto the goal and onto a wall to exercise both reward bounds.
    goal_state = state.replace(pos=state.goal - env.directions[0])
    _, _, reward, _, _, goal_info = env.step(key, goal_state, 0, params)
    assert float(reward) == 10.0
    assert bool(space.contains(goal_info["final_observation"]))
    assert bool(contains_jit(params, goal_info["final_observation"]))

    # Move into an outer wall at max_steps - 1 to exercise punishment and max time.
    wall_pos = jnp.array([env.rf_off, env.rf_off])
    wall_state = state.replace(
        pos=wall_pos, time=jnp.array(params.max_steps_in_episode - 1, dtype=jnp.float32)
    )
    obs, _, wall_reward, _, truncated, wall_info = env.step(key, wall_state, 0, params)
    assert float(wall_reward) == -2.0
    assert bool(truncated)
    assert bool(space.contains(obs))
    assert bool(space.contains(wall_info["final_observation"]))
    assert bool(contains_jit(params, obs))
    assert bool(contains_jit(params, wall_info["final_observation"]))


@pytest.mark.parametrize("normalize_time", [True, False])
@pytest.mark.parametrize("max_steps", [30.0, 200.0])
def test_bernoulli_bandit_observation_space_scales_with_episode_horizon(
    normalize_time, max_steps
):
    """BernoulliBandit time bounds match float32 observations eagerly and under jit."""
    env = BernoulliBandit()
    params = env.default_params.replace(
        normalize_time=normalize_time,
        max_steps_in_episode=max_steps,
    )
    space = env.observation_space(params)
    contains_jit = jax.jit(lambda p, o: env.observation_space(p).contains(o))

    key = jax.random.key(0)
    obs, state = env.reset(key, params)
    assert bool(space.contains(obs))
    assert bool(contains_jit(params, obs))

    end_state = state.replace(
        time=jnp.array(params.max_steps_in_episode - 1, dtype=jnp.float32)
    )
    obs, _, _, _, truncated, info = env.step(key, end_state, 1, params)
    assert bool(truncated)
    assert bool(space.contains(obs))
    assert bool(space.contains(info["final_observation"]))
    assert bool(contains_jit(params, obs))
    assert bool(contains_jit(params, info["final_observation"]))


@pytest.mark.parametrize("pass_params", [False, True])
def test_umbrella_chain_terminal_final_observation_stays_inside_box(pass_params):
    """UmbrellaChain's terminal time feature does not underflow below 0 under XLA."""
    env = UmbrellaChain()
    params = env.default_params
    space = env.observation_space(params)
    gym_space = spaces.gymnax_space_to_gym_space(space)

    key = jax.random.key(0)
    obs, state = env.reset(key, params if pass_params else None)
    assert bool(space.contains(obs))

    for step_idx in range(params.chain_length):
        key, step_key = jax.random.split(key)
        obs, state, _, terminated, _, info = env.step(
            step_key, state, 0, params if pass_params else None
        )
        final_obs = info["final_observation"]
        assert bool(space.contains(obs))
        assert bool(space.contains(final_obs))
        assert gym_space.contains(np.asarray(final_obs))
        assert bool(terminated) == (step_idx == params.chain_length - 1)
    assert float(final_obs[2]) == 0.0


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
    assert gym_state_space["last_action"].contains(np.asarray(state.last_action))

    for _ in range(10):
        key, action_key, step_key = jax.random.split(key, 3)
        action = env.action_space(params).sample(action_key)
        _, state, _, _, _, _ = env.step(step_key, state, action, params)
        assert bool(jax.jit(state_space.contains)(state))
        assert gym_state_space["last_action"].contains(np.asarray(state.last_action))
        assert gym_state_space["pos"].contains(np.asarray(state.pos))
        assert gym_state_space["goal"].contains(np.asarray(state.goal))


def test_asterix_state_space_covers_entities_and_negative_ramp_timer():
    """Asterix state space contains multi-column entities and `ramp_timer == -1`."""
    env, params = gymnax.make("Asterix-MinAtar")
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    # Trigger ramp_timer 0 -> -1 and spawn an entity on the next step.
    state = state.replace(ramp_timer=0, spawn_timer=0)
    _, state, _, _, _, _ = env.step(key, state, 0, params)

    assert int(state.ramp_timer) == -1
    assert bool(contains_jit(state))
    assert gym_state_space["ramp_timer"].contains(np.asarray(state.ramp_timer))
    assert gym_state_space["entities"].contains(np.asarray(state.entities))


def test_freeway_state_space_covers_cars_shape_and_move_timer():
    """Freeway state space declares `(8, 4)` signed car bounds and inclusive timer."""
    env, params = gymnax.make("Freeway-MinAtar")
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    assert gym_state_space["cars"].shape == (8, 4)
    assert int(state.move_timer) == params.player_speed
    assert bool(contains_jit(state))
    assert gym_state_space["cars"].contains(np.asarray(state.cars))
    assert gym_state_space["move_timer"].contains(int(state.move_timer))

    for _ in range(20):
        key, action_key, step_key = jax.random.split(key, 3)
        action = env.action_space(params).sample(action_key)
        _, state, _, _, _, _ = env.step(step_key, state, action, params)
        assert bool(contains_jit(state))
        assert gym_state_space["cars"].contains(np.asarray(state.cars))


def test_space_invaders_state_space_covers_timers_and_multi_wave_ramping():
    """SpaceInvaders state space covers initial timers and `ramp_index >= 2`."""
    env, params = gymnax.make("SpaceInvaders-MinAtar")
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    assert bool(contains_jit(state))
    assert gym_state_space["enemy_move_interval"].contains(
        int(state.enemy_move_interval)
    )
    assert gym_state_space["alien_move_timer"].contains(int(state.alien_move_timer))
    assert gym_state_space["alien_shot_timer"].contains(int(state.alien_shot_timer))

    # Clear the final alien on a second wave so ramp_index advances from 1 to 2.
    cleared = state.replace(
        alien_map=jnp.zeros((10, 10)),
        ramp_index=1,
        enemy_move_interval=11,
    )
    _, ramped, _, _, _, _ = env.step(key, cleared, 0, params)
    assert int(ramped.ramp_index) == 2
    assert bool(contains_jit(ramped))
    assert gym_state_space["ramp_index"].contains(int(ramped.ramp_index))


def test_pong_state_space_covers_width_and_vertical_velocity():
    """Pong state space matches int32 velocity, width bounds, and row bounds."""
    env, params = gymnax.make("Pong-misc")
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    key = jax.random.key(0)
    _, state = env.reset(key, params)
    assert bool(contains_jit(state))
    assert gym_state_space["ball_velocity"].contains(np.asarray(state.ball_velocity))

    # Move ball up-right from row 0 so it bounces off the wall at col > height.
    angled_state = state.replace(
        ball_position=jnp.array([0.0, float(env.height + 2)], dtype=jnp.float32),
        last_ball_position=jnp.array([1.0, float(env.height + 1)], dtype=jnp.float32),
        ball_velocity=jnp.array([-2, 1], dtype=jnp.int32),
    )
    _, next_state, _, _, _, _ = env.step(key, angled_state, 0, params)
    assert float(next_state.ball_position[0]) == 2.0
    assert float(next_state.ball_position[1]) > env.height
    assert int(next_state.ball_velocity[0]) == 2
    assert bool(contains_jit(next_state))
    assert not bool(
        contains_jit(
            next_state.replace(ball_position=next_state.ball_position.at[0].set(-1.0))
        )
    )
    assert gym_state_space["ball_position"].contains(
        np.asarray(next_state.ball_position)
    )
    assert gym_state_space["ball_velocity"].contains(
        np.asarray(next_state.ball_velocity)
    )


@pytest.mark.parametrize(
    ("env_name", "field_name", "expected_shape"),
    [
        ("BernoulliBandit-misc", "exp_reward_best", ()),
        ("Swimmer-misc", "urchin_xys", (5, 2)),
        ("Reacher-misc", "angle_vels", (2,)),
    ],
)
def test_misc_state_spaces_match_actual_shapes_and_convert(
    env_name, field_name, expected_shape
):
    """Misc state spaces match runtime shapes under jit and Gymnasium conversion."""
    env, params = gymnax.make(env_name)
    state_space = env.state_space(params)
    gym_state_space = spaces.gymnax_space_to_gym_space(state_space)
    contains_jit = jax.jit(state_space.contains)

    assert state_space.spaces[field_name].shape == expected_shape
    assert gym_state_space[field_name].shape == expected_shape

    key, reset_key, action_key, step_key = jax.random.split(jax.random.key(0), 4)
    _, state = env.reset(reset_key, params)
    assert bool(contains_jit(state))
    assert gym_state_space[field_name].contains(np.asarray(getattr(state, field_name)))

    action = env.action_space(params).sample(action_key)
    _, next_state, _, _, _, _ = env.step(step_key, state, action, params)
    assert bool(contains_jit(next_state))
    assert gym_state_space[field_name].contains(
        np.asarray(getattr(next_state, field_name))
    )
