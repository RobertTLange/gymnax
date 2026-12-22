"""Tests for the GymnaxToGymWrapper and GymnaxToVectorGymWrapper."""

import copy
import warnings
from types import MappingProxyType

import chex
import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import gymnax
from gymnax.wrappers import gym as wrappers


def test_gym_wrapper():
    """Test the GymnaxToGymWrapper."""
    env, env_params = gymnax.make("FourRooms-misc")
    e = wrappers.GymnaxToGymWrapper(env, env_params, 0)
    a_space, _ = e.action_space, e.observation_space
    o, _ = e.reset()
    next_keys = jax.random.split(jax.random.key(0), 2)
    o_env, env_state = env.reset(next_keys[1], env_params)
    chex.assert_trees_all_close(o, o_env)
    chex.assert_trees_all_close(env_state.__dict__, e.env_state.__dict__)
    chex.assert_trees_all_close(
        jax.random.key_data(next_keys[0]), jax.random.key_data(e.key)
    )
    e.reset(seed=5)
    next_keys = jax.random.split(jax.random.key(5), 2)
    chex.assert_trees_all_close(
        jax.random.key_data(next_keys[0]), jax.random.key_data(e.key)
    )
    _, _, _, _, _ = e.step(a_space.sample())
    e.render()


def test_gym_vector_wrapper():
    """Test the GymnaxToVectorGymWrapper."""
    env, env_params = gymnax.make("FourRooms-misc")
    b = 16  # 16 parallel envs
    e = wrappers.GymnaxToVectorGymWrapper(env, b, env_params, 0)
    a_space, o_space = e.action_space, e.observation_space
    assert isinstance(a_space, gym.spaces.MultiDiscrete)
    assert isinstance(o_space, gym.spaces.Box)
    single_a_space, single_o_space = (
        e.single_action_space,
        e.single_observation_space,
    )
    assert isinstance(single_a_space, gym.spaces.Discrete)
    assert isinstance(single_o_space, gym.spaces.Box)
    keys = jax.random.split(jax.random.key(0), b)
    chex.assert_trees_all_close(jax.random.key_data(e.key), jax.random.key_data(keys))
    o, _ = e.reset()
    env_reset = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))
    _ = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
    o_env, _ = env_reset(keys, env_params)
    chex.assert_trees_all_equal_shapes(o_env, o)
    _, _, _, _, _ = e.step(e.action_space.sample())
    e.render()


def test_gym_wrapper_forwards_time_limit_metadata():
    """The Gymnasium adapter separates a Gymnax time limit from termination."""
    env, params = gymnax.make("Pendulum-v1")
    params = params.replace(max_steps_in_episode=1)
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)
    wrapped.reset()

    observation, _, terminated, truncated, info = wrapped.step(jnp.zeros((1,)))

    assert not terminated
    assert truncated
    assert "final_observation" in info
    assert info["final_observation"].shape == observation.shape


def test_gym_wrapper_forwards_natural_termination_metadata():
    """The Gymnasium adapter preserves a CartPole natural termination."""
    env, params = gymnax.make("CartPole-v1")
    params = params.replace(max_steps_in_episode=2)
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)
    wrapped.reset()
    wrapped.env_state = wrapped.env_state.replace(
        theta=params.theta_threshold_radians * 2
    )

    _, _, terminated, truncated, _ = wrapped.step(jnp.int32(0))

    assert terminated
    assert not truncated


def test_vector_gym_wrapper_forwards_terminal_metadata():
    """The vector adapter forwards a batch of time-limit flags and observations."""
    env, params = gymnax.make("Pendulum-v1")
    params = params.replace(max_steps_in_episode=1)
    wrapped = wrappers.GymnaxToVectorGymWrapper(env, 2, params, 0)
    wrapped.reset()

    observation, _, terminated, truncated, info = wrapped.step(
        jnp.zeros((2, 1), dtype=jnp.float32)
    )

    assert not jnp.any(terminated)
    assert jnp.all(truncated)
    assert info["final_observation"].shape == observation.shape


@pytest.mark.parametrize(
    ("first_name", "second_name"),
    [
        ("CartPole-v1", "Pendulum-v1"),
        ("FrozenLake-misc", "CartPole-v1"),
        ("Pong-misc", "FrozenLake-misc"),
    ],
)
def test_gym_wrapper_metadata_is_independent(first_name, second_name):
    original_metadata = copy.deepcopy(gym.Env.metadata)
    try:
        first = wrappers.GymnaxToGymWrapper(gymnax.make(first_name)[0])
        second = wrappers.GymnaxToGymWrapper(gymnax.make(second_name)[0])

        assert first.metadata["name"] == first_name
        assert second.metadata["name"] == second_name
        assert first.metadata is not second.metadata
        assert gym.Env.metadata == original_metadata

        first.metadata["render_modes"].append("custom")
        assert "custom" not in second.metadata["render_modes"]
        assert gym.Env.metadata == original_metadata
    finally:
        gym.Env.metadata.clear()
        gym.Env.metadata.update(original_metadata)


@pytest.mark.parametrize("renderable", [False, True])
def test_gym_wrapper_preserves_inherited_metadata(renderable):
    settings = MappingProxyType({"values": (1,)})

    class CustomWrapper(wrappers.GymnaxToGymWrapper):
        metadata = {"render_fps": 25, "custom": settings}

    env = gymnax.make("CartPole-v1")[0]
    if renderable:
        env.render = lambda state, params: None
    original_metadata = CustomWrapper.metadata.copy()
    wrapped = CustomWrapper(env)

    assert wrapped.metadata["render_modes"] == (
        ["human", "rgb_array"] if renderable else []
    )
    assert wrapped.metadata["render_fps"] == 25
    assert wrapped.metadata["custom"] is settings
    assert CustomWrapper.metadata == original_metadata


@pytest.mark.parametrize("name", ["FrozenLake-misc", "CartPole-v1", "Pendulum-v1"])
def test_gym_wrapper_returns_numpy_values_inside_the_spaces(name):
    """Gymnasium spaces and wrappers only accept NumPy observations and rewards."""
    env, params = gymnax.make(name)
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)

    observation, info = wrapped.reset(seed=0)
    assert isinstance(observation, np.ndarray)
    assert wrapped.observation_space.contains(observation)
    assert info == {}

    observation, reward, terminated, truncated, info = wrapped.step(
        wrapped.action_space.sample()
    )
    assert isinstance(observation, np.ndarray)
    assert wrapped.observation_space.contains(observation)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert info
    assert not any(isinstance(value, jax.Array) for value in jax.tree.leaves(info))


@pytest.mark.parametrize("name", ["FrozenLake-misc", "Pendulum-v1"])
def test_vector_gym_wrapper_returns_numpy_values_inside_the_spaces(name):
    """The batched adapter returns NumPy values that its batched spaces contain."""
    env, params = gymnax.make(name)
    wrapped = wrappers.GymnaxToVectorGymWrapper(env, 4, params, 0)

    observation, info = wrapped.reset(seed=0)
    assert isinstance(observation, np.ndarray)
    assert wrapped.observation_space.contains(observation)
    assert info == {}

    observation, reward, terminated, truncated, info = wrapped.step(
        wrapped.action_space.sample()
    )
    assert isinstance(observation, np.ndarray)
    assert wrapped.observation_space.contains(observation)
    assert isinstance(reward, np.ndarray)
    assert reward.shape == (4,)
    assert isinstance(terminated, np.ndarray)
    assert terminated.shape == (4,)
    assert terminated.dtype == np.bool_
    assert isinstance(truncated, np.ndarray)
    assert truncated.shape == (4,)
    assert truncated.dtype == np.bool_
    assert info
    assert not any(isinstance(value, jax.Array) for value in jax.tree.leaves(info))


def test_gym_wrapper_reset_seeds_the_gymnasium_rng():
    """A seeded reset initializes the Gymnasium RNG that `gym.Env.reset` owns."""
    env, params = gymnax.make("CartPole-v1")
    wrapped = wrappers.GymnaxToGymWrapper(env, params, 0)

    wrapped.reset(seed=7)
    assert isinstance(wrapped.np_random, np.random.Generator)
    first_draw = wrapped.np_random.random()

    wrapped.reset(seed=7)
    assert wrapped.np_random.random() == first_draw


@pytest.mark.parametrize("name", ["FrozenLake-misc", "CartPole-v1", "Pendulum-v1"])
def test_gym_wrapper_passes_the_gymnasium_env_checker(name):
    """Gymnasium's own checker accepts the wrapped environment."""
    env, params = gymnax.make(name)
    check_env(wrappers.GymnaxToGymWrapper(env, params), skip_render_check=True)


@pytest.mark.parametrize(
    ("vector", "space_name"),
    [
        (False, "action_space"),
        (False, "observation_space"),
        (True, "action_space"),
        (True, "observation_space"),
        (True, "single_action_space"),
        (True, "single_observation_space"),
    ],
)
def test_gym_wrapper_space_sampling_keeps_its_seed(vector, space_name):
    """Repeated public lookups retain seeded sequences across environment resets."""
    env, params = gymnax.make("CartPole-v1")
    wrapped = (
        wrappers.GymnaxToVectorGymWrapper(env, 2, params)
        if vector
        else wrappers.GymnaxToGymWrapper(env, params)
    )
    space = getattr(wrapped, space_name)
    reference = copy.deepcopy(space)
    reference.seed(123)
    getattr(wrapped, space_name).seed(123)
    assert getattr(wrapped, space_name) is space

    for seed in (None, 7, 21):
        wrapped.reset(seed=seed)
        assert getattr(wrapped, space_name) is space
        actual = [getattr(wrapped, space_name).sample() for _ in range(8)]
        expected = [reference.sample() for _ in range(8)]
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(AttributeError):
        setattr(wrapped, space_name, reference)


@pytest.mark.parametrize("vector", [False, True])
def test_gym_wrapper_spaces_are_independent_and_mutable(vector):
    """Wrappers sharing input parameters keep separate mutable spaces and RNGs."""
    env, params = gymnax.make("Pendulum-v1")
    if vector:
        first = wrappers.GymnaxToVectorGymWrapper(env, 2, params)
        second = wrappers.GymnaxToVectorGymWrapper(env, 2, params)
    else:
        first = wrappers.GymnaxToGymWrapper(env, params)
        second = wrappers.GymnaxToGymWrapper(env, params)
    first_space = first.action_space
    second_space = second.action_space
    reference = copy.deepcopy(first_space)
    assert first_space is not second_space
    assert first.action_space is first_space
    assert second.action_space is second_space
    for space in (first_space, second_space, reference):
        space.seed(42)

    first_space.sample()
    first_space.sample()
    np.testing.assert_array_equal(second.action_space.sample(), reference.sample())

    second_low = second_space.low.copy()
    second_high = second_space.high.copy()
    first_space.low[:] = 0
    first_space.high[:] = 0
    np.testing.assert_array_equal(
        first.action_space.sample(), np.zeros(first_space.shape)
    )
    np.testing.assert_array_equal(second.action_space.low, second_low)
    np.testing.assert_array_equal(second.action_space.high, second_high)


@pytest.mark.parametrize("vector", [False, True])
@pytest.mark.parametrize("update", ["reset", "assignment"])
def test_gym_wrapper_spaces_follow_replaced_parameters(vector, update):
    """Replacing immutable parameters refreshes bounds without mutating old spaces."""
    env, params = gymnax.make("Pendulum-v1")
    wrapped = (
        wrappers.GymnaxToVectorGymWrapper(env, 2, params)
        if vector
        else wrappers.GymnaxToGymWrapper(env, params)
    )
    old_action = wrapped.action_space
    old_observation = wrapped.observation_space
    replacement = params.replace(max_torque=0.5, max_speed=3.0)
    if update == "reset":
        wrapped.reset(seed=11, options={"env_params": replacement})
    else:
        wrapped.env_params = replacement

    np.testing.assert_array_equal(
        wrapped.action_space.low, np.full_like(old_action.low, -0.5)
    )
    np.testing.assert_array_equal(
        wrapped.action_space.high, np.full_like(old_action.high, 0.5)
    )
    np.testing.assert_array_equal(
        wrapped.observation_space.high[..., -1],
        np.full_like(old_observation.high[..., -1], 3.0),
    )
    np.testing.assert_array_equal(old_action.high, np.full_like(old_action.high, 2.0))
    np.testing.assert_array_equal(
        old_observation.high[..., -1],
        np.full_like(old_observation.high[..., -1], 8.0),
    )


@pytest.mark.parametrize("vector", [False, True])
def test_gym_wrapper_space_seed_with_default_parameter_override(vector):
    """A first lookup after a None parameter override creates a seedable space."""
    env, params = gymnax.make("CartPole-v1")
    wrapped = (
        wrappers.GymnaxToVectorGymWrapper(env, 2, params)
        if vector
        else wrappers.GymnaxToGymWrapper(env, params)
    )
    wrapped.reset(seed=7, options={"env_params": None})
    space = wrapped.action_space
    reference = copy.deepcopy(space)
    reference.seed(123)
    wrapped.action_space.seed(123)

    assert wrapped.action_space is space
    np.testing.assert_array_equal(
        [wrapped.action_space.sample() for _ in range(24)],
        [reference.sample() for _ in range(24)],
    )


def test_vector_gym_wrapper_declares_same_step_autoreset():
    """The wrapped envs reset inside the terminating step, so metadata must say so."""
    env, env_params = gymnax.make("CartPole-v1")
    wrapped = wrappers.GymnaxToVectorGymWrapper(env, 2, env_params, 0)

    assert wrapped.metadata["autoreset_mode"] == gym.vector.AutoresetMode.SAME_STEP
    assert "autoreset_mode" not in gym.vector.VectorEnv.metadata


def test_vector_gym_wrapper_autoreset_metadata_reaches_gymnasium_wrappers():
    """Gymnasium wrappers read the mode instead of assuming next-step autoreset."""
    env, env_params = gymnax.make("CartPole-v1")
    wrapped = wrappers.GymnaxToVectorGymWrapper(env, 2, env_params, 0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stats = gym.wrappers.vector.RecordEpisodeStatistics(wrapped)

    assert not [w for w in caught if "autoreset_mode" in str(w.message)]
    assert stats._autoreset_mode == gym.vector.AutoresetMode.SAME_STEP

    stats.reset(seed=0)
    returns = np.zeros(2)
    actions = np.zeros(2, dtype=np.int32)
    for _ in range(200):
        _, reward, terminated, truncated, info = stats.step(actions)
        returns += reward
        done = np.logical_or(terminated, truncated)
        if done.any():
            np.testing.assert_allclose(info["episode"]["r"][done], returns[done])
            return
    pytest.fail("no episode ended within 200 steps")
