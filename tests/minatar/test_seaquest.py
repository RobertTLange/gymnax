"""Tests for the JAX Seaquest MinAtar environment."""

import jax
import jax.numpy as jnp
import numpy as np
import seaquest_helpers
from minatar import environment as minatar_environment

import gymnax
from tests import helpers, state_translate

ENV_NAME_GYM = "seaquest"
ENV_NAME_JAX = "Seaquest-MinAtar"
TOLERANCE = 1e-4


def test_seaquest_is_registered_and_resets():
    """Seaquest exposes the standard Gymnax environment contract."""
    environment, params = gymnax.make(ENV_NAME_JAX)

    observation, state = environment.reset(jax.random.key(0), params)

    assert environment.name == ENV_NAME_JAX
    assert environment.num_actions == 6
    assert observation.shape == (10, 10, 10)
    assert observation.dtype == jnp.float32
    assert int(state.oxygen) == params.max_oxygen
    assert int(state.sub_x) == 5
    assert int(state.sub_y) == 0
    assert bool(environment.state_space(params).contains(state))
    assert bool(environment.observation_space(params).contains(observation))


def test_seaquest_reset_matches_numpy():
    """Initial state and observation match the MinAtar reference."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    environment, params = gymnax.make(ENV_NAME_JAX)

    observation, state = environment.reset(jax.random.key(0), params)

    assert np.array_equal(observation, reference.state())
    helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)


def test_seaquest_spawn_entities_respects_bounds_and_opposing_row_block():
    """Spawners place entities on rows 1..8 edges and block opposing-direction rows."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    spawn_ready = state.replace(
        e_spawn_timer=jnp.array(0, dtype=jnp.int32),
        d_spawn_timer=jnp.array(0, dtype=jnp.int32),
    )
    keys = jax.random.split(jax.random.key(11), 64)
    spawn_batch = jax.jit(
        jax.vmap(
            lambda k, s: environment._spawn_entities(*jax.random.split(k), s, params),
            in_axes=(0, None),
        )
    )

    out = spawn_batch(keys, spawn_ready)
    assert jnp.all((out.e_subs_count + out.e_fish_count) == 1)
    assert jnp.all(out.divers_count == 1)
    assert jnp.all(out.e_spawn_timer == state.e_spawn_speed)
    assert jnp.all(out.d_spawn_timer == params.diver_spawn_speed)

    enemy_x = jnp.where(out.e_subs_count == 1, out.e_subs[:, 0, 0], out.e_fish[:, 0, 0])
    enemy_y = jnp.where(out.e_subs_count == 1, out.e_subs[:, 0, 1], out.e_fish[:, 0, 1])
    enemy_dir = jnp.where(
        out.e_subs_count == 1, out.e_subs[:, 0, 2], out.e_fish[:, 0, 2]
    )
    assert jnp.all((enemy_y >= 1) & (enemy_y <= 8))
    assert jnp.all(enemy_x == jnp.where(enemy_dir == 1, 0, 9))
    assert jnp.all((out.divers[:, 0, 1] >= 1) & (out.divers[:, 0, 1] <= 8))
    assert jnp.all(out.divers[:, 0, 0] == jnp.where(out.divers[:, 0, 2] == 1, 0, 9))

    # Occupy rows 1..8 with left- and right-moving enemies so all spawns block.
    rows = jnp.arange(1, 9, dtype=jnp.int32)
    right_fish = jnp.stack(
        [jnp.full(8, 4, dtype=jnp.int32), rows, jnp.ones(8, dtype=jnp.int32), rows],
        axis=1,
    )
    left_subs = jnp.stack(
        [
            jnp.full(8, 5, dtype=jnp.int32),
            rows,
            jnp.zeros(8, dtype=jnp.int32),
            rows,
            rows,
        ],
        axis=1,
    )
    blocked_state = spawn_ready.replace(
        e_fish=spawn_ready.e_fish.at[:8].set(right_fish),
        e_fish_count=jnp.array(8, dtype=jnp.int32),
        e_subs=spawn_ready.e_subs.at[:8].set(left_subs),
        e_subs_count=jnp.array(8, dtype=jnp.int32),
    )
    blocked_out = spawn_batch(keys, blocked_state)
    assert jnp.all(blocked_out.e_fish_count == 8)
    assert jnp.all(blocked_out.e_subs_count == 8)
    assert jnp.all(blocked_out.e_spawn_timer == state.e_spawn_speed)


def test_seaquest_firing_creates_and_moves_a_bullet():
    """A fired bullet leaves the right-facing submarine on the next frame."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    state = state.replace(sub_or=jnp.array(True))

    _, next_state, reward, done, _ = environment.step_env(
        jax.random.key(1), state, jnp.array(5), params
    )

    assert int(next_state.f_bullet_count) == 1
    assert jnp.array_equal(next_state.f_bullets[0], jnp.array([6, 0, 1]))
    assert float(reward) == 0.0
    assert not bool(done)


def test_seaquest_step_is_jittable():
    """Seaquest supports compiled functional rollouts."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)

    step = jax.jit(environment.step_env, static_argnums=())
    observation, next_state, _, _, _ = step(
        jax.random.key(2), state, jnp.array(0), params
    )

    assert observation.shape == (10, 10, 10)
    assert int(next_state.time) == 1


def test_seaquest_vmap_and_scan_rollout():
    """Seaquest supports jitted vmap across keys and params and lax.scan rollouts."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    num_envs, num_steps = 8, 60

    reset_batch = jax.jit(jax.vmap(environment.reset, in_axes=(0, None)))
    step_batch = jax.jit(jax.vmap(environment.step, in_axes=(0, 0, 0, None)))

    key = jax.random.key(42)
    key, reset_key = jax.random.split(key)
    obs, state = reset_batch(jax.random.split(reset_key, num_envs), params)
    assert obs.shape == (num_envs, 10, 10, 10)

    def rollout_step(carry, _):
        cur_state, rng = carry
        rng, act_key, step_key = jax.random.split(rng, 3)
        actions = jax.random.randint(
            act_key, (num_envs,), 0, environment.num_actions, dtype=jnp.int32
        )
        next_obs, next_state, reward, terminated, truncated, info = step_batch(
            jax.random.split(step_key, num_envs), cur_state, actions, params
        )
        return (next_state, rng), (
            next_obs,
            reward,
            terminated,
            truncated,
            info["final_observation"],
        )

    (final_state, _), (obs_seq, reward_seq, term_seq, trunc_seq, final_obs_seq) = (
        jax.jit(lambda s, k: jax.lax.scan(rollout_step, (s, k), None, num_steps))(
            state, key
        )
    )

    assert obs_seq.shape == (num_steps, num_envs, 10, 10, 10)
    assert final_obs_seq.shape == (num_steps, num_envs, 10, 10, 10)
    assert reward_seq.shape == (num_steps, num_envs)
    assert term_seq.dtype == jnp.bool_
    assert trunc_seq.dtype == jnp.bool_
    assert jnp.all((obs_seq == 0.0) | (obs_seq == 1.0))
    assert final_state.time.shape == (num_envs,)

    # Verify vmap across different EnvParams as well.
    params_batch = jax.tree.map(
        lambda x: jnp.repeat(jnp.asarray(x)[None], num_envs, axis=0), params
    ).replace(max_oxygen=jnp.linspace(100, 240, num_envs, dtype=jnp.int32))
    obs_p, state_p = jax.jit(jax.vmap(environment.reset, in_axes=(0, 0)))(
        jax.random.split(jax.random.key(7), num_envs), params_batch
    )
    assert obs_p.shape == (num_envs, 10, 10, 10)
    assert jnp.array_equal(state_p.oxygen, params_batch.max_oxygen)
    next_obs_p, _, _, _, _, _ = jax.jit(
        jax.vmap(environment.step, in_axes=(0, 0, 0, 0))
    )(
        jax.random.split(jax.random.key(8), num_envs),
        state_p,
        jnp.full((num_envs,), 4, dtype=jnp.int32),
        params_batch,
    )
    assert next_obs_p.shape == (num_envs, 10, 10, 10)


def test_seaquest_truncation_separates_from_termination():
    """Reaching max_steps_in_episode truncates without setting terminated."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    short_params = params.replace(max_steps_in_episode=5)
    key = jax.random.key(0)
    _, state = environment.reset(key, short_params)

    for step_idx in range(5):
        key, step_key = jax.random.split(key)
        _, state, _, terminated, truncated, _ = environment.step(
            step_key, state, jnp.array(0), short_params
        )
        assert not bool(terminated)
        if step_idx < 4:
            assert not bool(truncated)
        else:
            assert bool(truncated)
            assert int(state.time) == 0


def test_seaquest_keeps_extra_divers_when_rescue_capacity_is_full():
    """Only the final available diver slot is consumed in reverse buffer order."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    divers = state.divers.at[0].set(jnp.array([5, 0, 1, 5], dtype=jnp.int32))
    divers = divers.at[1].set(jnp.array([5, 0, 0, 3], dtype=jnp.int32))
    state = state.replace(
        diver_count=jnp.array(5, dtype=jnp.int32),
        divers=divers,
        divers_count=jnp.array(2, dtype=jnp.int32),
    )

    next_state = environment._step_divers(state, params)

    assert int(next_state.diver_count) == 6
    assert int(next_state.divers_count) == 1
    # Upstream iterates reversed(divers), so diver[1] is rescued and diver[0] stays.
    assert jnp.array_equal(next_state.divers[0], jnp.array([5, 0, 1, 4]))


def test_seaquest_diver_pickup_reverse_order_with_moving_diver_matches_numpy():
    """A moving later-index diver is rescued before an earlier stationary diver."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    reference.env.sub_x = 5
    reference.env.sub_y = 2
    reference.env.diver_count = 5
    reference.env.divers = [[5, 2, 1, 3], [4, 2, 1, 0]]

    environment, params = gymnax.make(ENV_NAME_JAX)
    state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)

    seaquest_helpers.step_divers_numpy(reference)
    next_state = environment._step_divers(state, params)

    helpers.assert_correct_state(reference, ENV_NAME_JAX, next_state, TOLERANCE)


def test_seaquest_full_rescue_matches_reference_diver_counter():
    """The upstream full-rescue transition leaves its historical -1 counter."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    state = state.replace(
        diver_count=jnp.array(6, dtype=jnp.int32),
        surface=jnp.array(False),
        oxygen=jnp.array(180, dtype=jnp.int32),
    )

    next_state, reward, done = environment._step_timers(state, params)

    assert int(next_state.diver_count) == -1
    assert float(reward) == 9.0
    assert not bool(done)


def test_seaquest_surfacing_with_divers_and_ramping_matches_numpy():
    """Surfacing with divers refills oxygen, updates diver_count, and ramps speed."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    environment, params = gymnax.make(ENV_NAME_JAX)

    for diver_count, oxygen in ((2, 150), (1, 110), (6, 180)):
        reference.env.sub_x = 5
        reference.env.sub_y = 0
        reference.env.surface = False
        reference.env.diver_count = diver_count
        reference.env.oxygen = oxygen

        state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)
        ref_reward, ref_done = seaquest_helpers.step_timers_numpy(reference)
        next_state, reward, done = environment._step_timers(state, params)

        assert float(reward) == ref_reward
        assert bool(done) == bool(ref_done)
        helpers.assert_correct_state(reference, ENV_NAME_JAX, next_state, TOLERANCE)
        assert np.array_equal(
            environment.get_obs(next_state, params), reference.state()
        )


def test_seaquest_surfacing_without_divers_does_not_refill_or_ramp():
    """Surfacing with zero divers terminates without running _surface()."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    reference.env.sub_x = 5
    reference.env.sub_y = 0
    reference.env.surface = False
    reference.env.oxygen = 120
    reference.env.diver_count = 0

    environment, params = gymnax.make(ENV_NAME_JAX)
    state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)

    ref_reward, ref_done = seaquest_helpers.step_timers_numpy(reference)
    next_state, reward, done = environment._step_timers(state, params)

    assert float(reward) == ref_reward == 0.0
    assert bool(done) == bool(ref_done) is True
    assert int(next_state.oxygen) == 120
    assert int(next_state.diver_count) == 0
    assert not bool(next_state.surface)
    assert int(next_state.ramp_index) == 0
    assert int(next_state.e_spawn_speed) == params.init_spawn_speed
    helpers.assert_correct_state(reference, ENV_NAME_JAX, next_state, TOLERANCE)
    assert np.array_equal(environment.get_obs(next_state, params), reference.state())


def test_seaquest_bullet_collision_removes_exactly_one_enemy():
    """A friendly bullet scores once and removes the colliding fish."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    state = state.replace(
        f_bullets=state.f_bullets.at[0].set(jnp.array([4, 1, 1], dtype=jnp.int32)),
        f_bullet_count=jnp.array(1, dtype=jnp.int32),
        e_fish=state.e_fish.at[0].set(jnp.array([5, 1, 1, 5], dtype=jnp.int32)),
        e_fish_count=jnp.array(1, dtype=jnp.int32),
    )

    next_state, reward = environment._step_friendly_bullets(state)

    assert float(reward) == 1.0
    assert int(next_state.f_bullet_count) == 0
    assert int(next_state.e_fish_count) == 0


def test_seaquest_multiple_bullets_and_targets_same_cell_matches_numpy():
    """Multiple bullets and targets landing on the same cell pair off 1-to-1."""
    environment, _ = gymnax.make(ENV_NAME_JAX)

    for e_fish, e_subs in (
        ([[5, 3, True, 2], [5, 3, True, 4]], []),
        ([[5, 3, True, 2]], [[5, 3, False, 2, 7]]),
    ):
        reference = minatar_environment.Environment(
            ENV_NAME_GYM, sticky_action_prob=0.0
        )
        reference.reset()
        reference.env.f_bullets = [[4, 3, True], [6, 3, False]]
        reference.env.e_fish = [list(fish) for fish in e_fish]
        reference.env.e_subs = [list(sub) for sub in e_subs]

        state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)
        ref_reward = seaquest_helpers.step_bullets_numpy(reference)
        next_state, reward = environment._step_friendly_bullets(state)

        assert float(reward) == ref_reward == 2.0
        helpers.assert_correct_state(reference, ENV_NAME_JAX, next_state, TOLERANCE)


def test_seaquest_stationary_enemies_skip_bullet_collision_matches_numpy():
    """Enemy subs and fish only check friendly bullets on steps when they move."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    reference.env.sub_x = 5
    reference.env.sub_y = 5
    reference.env.f_bullets = [[3, 2, True], [7, 4, False]]
    reference.env.e_subs = [[3, 2, True, 2, 4]]
    reference.env.e_fish = [[7, 4, False, 3]]

    environment, params = gymnax.make(ENV_NAME_JAX)
    state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)

    ref_sub_r, ref_sub_done = seaquest_helpers.step_e_subs_numpy(reference)
    state_a, sub_r, sub_done = environment._step_enemy_subs(state, params)
    assert float(sub_r) == ref_sub_r == 0.0
    assert bool(sub_done) == bool(ref_sub_done)
    helpers.assert_correct_state(reference, ENV_NAME_JAX, state_a, TOLERANCE)

    ref_fish_r, ref_fish_done = seaquest_helpers.step_e_fish_numpy(reference)
    state_b, fish_r, fish_done = environment._step_enemy_fish(state_a)
    assert float(fish_r) == ref_fish_r == 0.0
    assert bool(fish_done) == bool(ref_fish_done)
    helpers.assert_correct_state(reference, ENV_NAME_JAX, state_b, TOLERANCE)


def test_seaquest_enemy_sub_fires_in_reverse_order_and_on_kill_frame():
    """Enemy subs append bullets in reverse order and fire even if killed that step."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    reference.reset()
    reference.env.sub_x = 5
    reference.env.sub_y = 0
    reference.env.f_bullets = [[4, 3, True]]
    reference.env.e_subs = [[2, 2, True, 1, 0], [3, 3, True, 0, 0]]

    environment, params = gymnax.make(ENV_NAME_JAX)
    state = state_translate.np_state_to_jax(reference, ENV_NAME_JAX, get_jax=True)

    ref_r, ref_done = seaquest_helpers.step_e_subs_numpy(reference)
    next_state, reward, done = environment._step_enemy_subs(state, params)

    assert float(reward) == ref_r == 1.0
    assert bool(done) == bool(ref_done)
    helpers.assert_correct_state(reference, ENV_NAME_JAX, next_state, TOLERANCE)


def test_seaquest_oxygen_depletion_terminates_the_frame():
    """Seaquest follows the reference's oxygen termination ordering."""
    environment, params = gymnax.make(ENV_NAME_JAX)
    _, state = environment.reset(jax.random.key(0), params)
    state = state.replace(
        oxygen=jnp.array(0, dtype=jnp.int32), sub_y=jnp.array(1, dtype=jnp.int32)
    )

    _, _, done = environment._step_timers(state, params)

    assert bool(done)


def test_seaquest_matches_reference_before_random_spawns():
    """Deterministic early frames retain MinAtar's action and bullet semantics."""
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    environment, params = gymnax.make(ENV_NAME_JAX)
    key = jax.random.key(3)
    reference.reset()
    _, state = environment.reset(key, params)

    for action in (3, 5, 0, 0, 1, 5, 0, 2, 4, 0):
        reference_reward, reference_done = reference.act(action)
        key, step_key = jax.random.split(key)
        observation, state, reward, done, _ = environment.step_env(
            step_key, state, jnp.array(action), params
        )

        assert np.array_equal(observation, reference.state())
        assert float(reward) == reference_reward
        assert bool(done) == reference_done


def test_seaquest_get_obs_matches_numpy_across_rollouts():
    """Rendered observations match MinAtar across full post-spawn episodes."""
    key = jax.random.key(0)
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    environment, params = gymnax.make(ENV_NAME_JAX)
    get_obs_jit = jax.jit(environment.get_obs)

    for episode in range(5):
        reference.env.random = np.random.RandomState(episode)
        reference.reset()
        for _ in range(120):
            key, key_action = jax.random.split(key)
            action = int(environment.action_space(params).sample(key_action))
            action_gym = helpers.minatar_action_map(action, ENV_NAME_JAX)
            reference.act(action_gym)

            state = state_translate.np_state_to_jax(
                reference, ENV_NAME_JAX, get_jax=True
            )
            obs_jax = get_obs_jit(state, params)
            assert np.array_equal(obs_jax, reference.state())
            if reference.env.terminal:
                break


def test_seaquest_sub_steps_match_numpy():
    """Every deterministic sub-step matches upstream MinAtar across full episodes."""
    key = jax.random.key(1)
    reference = minatar_environment.Environment(ENV_NAME_GYM, sticky_action_prob=0.0)
    environment, params = gymnax.make(ENV_NAME_JAX)

    step_agent = jax.jit(environment._step_agent)
    step_friendly_bullets = jax.jit(environment._step_friendly_bullets)
    step_divers = jax.jit(environment._step_divers)
    step_enemy_subs = jax.jit(environment._step_enemy_subs)
    step_enemy_bullets = jax.jit(environment._step_enemy_bullets)
    step_enemy_fish = jax.jit(environment._step_enemy_fish)
    step_timers = jax.jit(environment._step_timers)
    get_obs = jax.jit(environment.get_obs)

    for episode in range(5):
        reference.env.random = np.random.RandomState(100 + episode)
        reference.reset()
        for _ in range(150):
            # Advance reference's stochastic spawners first, then sync state into JAX.
            if reference.env.e_spawn_timer == 0:
                reference.env._spawn_enemy()
                reference.env.e_spawn_timer = reference.env.e_spawn_speed
            if reference.env.d_spawn_timer == 0:
                reference.env._spawn_diver()
                reference.env.d_spawn_timer = params.diver_spawn_speed

            key, key_action = jax.random.split(key)
            action = int(environment.action_space(params).sample(key_action))
            action_gym = helpers.minatar_action_map(action, ENV_NAME_JAX)
            state = state_translate.np_state_to_jax(
                reference, ENV_NAME_JAX, get_jax=True
            )

            seaquest_helpers.step_agent_numpy(reference, action_gym)
            state = step_agent(state, jnp.array(action_gym, dtype=jnp.int32), params)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            ref_r = seaquest_helpers.step_bullets_numpy(reference)
            state, jax_r = step_friendly_bullets(state)
            assert float(jax_r) == ref_r
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            seaquest_helpers.step_divers_numpy(reference)
            state = step_divers(state, params)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            ref_r, ref_done = seaquest_helpers.step_e_subs_numpy(reference)
            state, jax_r, sub_done = step_enemy_subs(state, params)
            assert float(jax_r) == ref_r
            assert bool(sub_done) == bool(ref_done)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            ref_done = seaquest_helpers.step_e_bullets_numpy(reference)
            state, bullet_done = step_enemy_bullets(state)
            assert bool(sub_done | bullet_done) == bool(ref_done)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            ref_r, ref_done = seaquest_helpers.step_e_fish_numpy(reference)
            state, jax_r, fish_done = step_enemy_fish(state)
            assert float(jax_r) == ref_r
            assert bool(sub_done | bullet_done | fish_done) == bool(ref_done)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)

            ref_r, ref_done = seaquest_helpers.step_timers_numpy(reference)
            state, jax_r, timer_done = step_timers(state, params)
            assert float(jax_r) == ref_r
            done = bool(sub_done | bullet_done | fish_done | timer_done)
            assert done == bool(ref_done)
            helpers.assert_correct_state(reference, ENV_NAME_JAX, state, TOLERANCE)
            assert np.array_equal(get_obs(state, params), reference.state())

            if reference.env.terminal:
                break
