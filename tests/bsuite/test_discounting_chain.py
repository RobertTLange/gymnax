"""Tests for the bsuite DiscountingChain environment."""

import jax
import jax.numpy as jnp
import pytest

import gymnax


@pytest.mark.parametrize("mapping_seed", [0, 4, 5, 7, 19])
def test_mapping_seed_selects_bonus_chain_modulo_n_actions(mapping_seed):
    """Every bsuite sweep seed (0 to 19) marks exactly one chain with the bonus."""
    env, params = gymnax.make("DiscountingChain-bsuite", mapping_seed=mapping_seed)
    _, state = env.reset(jax.random.key(0), params)

    expected = jnp.ones(env.num_actions).at[mapping_seed % env.num_actions].set(1.1)
    assert jnp.array_equal(state.rewards, expected)


def test_wrapped_mapping_seed_pays_optimal_return_on_selected_chain():
    """Wrapped mapping seeds pay the bonus reward during an episode rollout."""
    env, params = gymnax.make("DiscountingChain-bsuite", n_actions=3, mapping_seed=5)
    params = params.replace(
        reward_timestep=jnp.array([1, 2, 3]),
        max_steps_in_episode=3,
    )
    optimal_action = 5 % env.num_actions

    returns = []
    for action in range(env.num_actions):
        key = jax.random.key(action)
        _, state = env.reset(key, params)
        total = 0.0
        for step in range(params.max_steps_in_episode):
            key, step_key = jax.random.split(key)
            _, state, reward, _, _, _ = env.step(
                step_key, state, action if step == 0 else 0, params
            )
            total += float(reward)
        returns.append(total)

    expected = [
        params.optimal_return if action == optimal_action else 1.0
        for action in range(env.num_actions)
    ]
    assert returns == pytest.approx(expected)
