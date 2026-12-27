"""Tests for the Asterix environment."""

import asterix_helpers
import jax
import jax.numpy as jnp
from minatar import environment

import gymnax
from gymnax.environments.minatar import asterix
from tests import helpers, state_translate

num_episodes, num_steps, tolerance = 5, 10, 1e-04
env_name_gym, env_name_jax = "asterix", "Asterix-MinAtar"


def test_sub_steps():
    """Test a step transition for the env."""
    key = jax.random.key(0)
    env_gym = environment.Environment(env_name_gym, sticky_action_prob=0.0)
    env_gymnax, env_params = gymnax.make(env_name_jax)

    # Loop over test episodes
    for _ in range(num_episodes):
        _ = env_gym.reset()
        # Loop over test episode steps
        for _ in range(num_steps):
            key, _, key_action = jax.random.split(key, 3)
            state = state_translate.np_state_to_jax(env_gym, env_name_jax, get_jax=True)
            action = env_gymnax.action_space(env_params).sample(key_action)
            action_gym = helpers.minatar_action_map(action, env_name_jax)

            asterix_helpers.step_agent_numpy(env_gym, action_gym)
            state_jax_a = asterix.step_agent(state, action_gym)
            helpers.assert_correct_state(env_gym, env_name_jax, state_jax_a, tolerance)

            r = asterix_helpers.step_entities_numpy(env_gym)
            state_jax_b, reward, _ = asterix.step_entities(state_jax_a)
            assert r == reward
            helpers.assert_correct_state(env_gym, env_name_jax, state_jax_b, tolerance)

            asterix_helpers.step_timers_numpy(env_gym)
            state_jax_c = asterix.step_timers(state_jax_b, env_params)
            helpers.assert_correct_state(env_gym, env_name_jax, state_jax_c, tolerance)
            if env_gym.env.terminal:
                break


def test_reset():
    """Test reset obs/state is in space of NumPy version."""
    # env_gym = Environment(env_name_gym, sticky_action_prob=0.0)
    key = jax.random.key(0)
    env_gymnax, env_params = gymnax.make(env_name_jax)
    for _ in range(num_episodes):
        key, key_input = jax.random.split(key)
        obs, state = env_gymnax.reset(key_input, env_params)
        # Check state and observation space
        assert bool(env_gymnax.state_space(env_params).contains(state))
        assert bool(env_gymnax.observation_space(env_params).contains(obs))


def test_get_obs():
    """Test observation function."""
    key = jax.random.key(0)
    env_gym = environment.Environment(env_name_gym, sticky_action_prob=0.0)
    env_gymnax, env_params = gymnax.make(env_name_jax)

    # Loop over test episodes
    for _ in range(num_episodes):
        env_gym.reset()
        # Loop over test episode steps
        for _ in range(num_steps):
            key, _, key_action = jax.random.split(key, 3)
            action = env_gymnax.action_space(env_params).sample(key_action)
            action_gym = helpers.minatar_action_map(action, env_name_jax)
            # Step gym environment get state and trafo in jax dict
            _ = env_gym.act(action_gym)
            obs_gym = env_gym.state()
            state = state_translate.np_state_to_jax(env_gym, env_name_jax, get_jax=True)
            obs_jax = jax.jit(env_gymnax.get_obs)(state)
            # Check for correctness of observations
            assert (obs_gym == obs_jax).all()
            done_gym = env_gym.env.terminal
            # Start a new episode if the previous one has terminated
            if done_gym:
                break


def test_spawn_keeps_entities_when_all_slots_are_filled():
    """Test that a spawn on a full board leaves every entity in place."""
    env_gymnax, env_params = gymnax.make(env_name_jax)
    _, state = env_gymnax.reset(jax.random.key(0), env_params)
    # One enemy per row at column 0, moving right; the player is at (5, 5)
    entities = jnp.array([[0, i + 1, 1, 0, 1] for i in range(8)], dtype=jnp.int32)
    state = state.replace(entities=entities, spawn_timer=0, move_timer=3)
    for seed in range(8):
        _, next_state, _, _, _ = env_gymnax.step_env(
            jax.random.key(seed), state, 0, env_params
        )
        # MinAtar skips the spawn when no slot is free
        assert (next_state.entities == entities).all()
        assert next_state.spawn_timer == state.spawn_speed - 1


def test_while_sample_slots_finds_single_free_slot():
    """Test that the slot sampler checks every slot."""
    key = jax.random.key(1)
    for free_slot in range(8):
        filled = jnp.ones(8, dtype=jnp.int32).at[free_slot].set(0)
        slot, free = asterix.while_sample_slots(key, filled)
        assert slot == free_slot
        assert free == 1
    _, free = asterix.while_sample_slots(key, jnp.ones(8, dtype=jnp.int32))
    assert free == 0


def test_ramping_stops_at_a_move_interval_of_one():
    """Test that the ramp never lowers move_speed below 1, like MinAtar."""
    env_gymnax, env_params = gymnax.make(env_name_jax)
    _, state = env_gymnax.reset(jax.random.key(0), env_params)
    # A ramp on an odd index is the one that speeds up the entities
    state = state.replace(move_speed=1, ramp_timer=-1, ramp_index=1)
    next_state = asterix.step_timers(state, env_params)
    assert next_state.move_speed == 1
    assert next_state.spawn_speed == state.spawn_speed - 1
