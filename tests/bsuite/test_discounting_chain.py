import jax
import jax.numpy as jnp
import pytest

import gymnax


@pytest.mark.parametrize("mapping_seed", [0, 4, 5, 7, 19])
def test_mapping_seed_selects_bonus_chain_modulo_n_actions(mapping_seed):
    """Every bsuite sweep seed (0 to 19) marks exactly one chain with the bonus."""
    env, params = gymnax.make("DiscountingChain-bsuite", mapping_seed=mapping_seed)
    _, state = env.reset(jax.random.key(0), params)

    expected = jnp.ones(env.num_actions).at[mapping_seed % 5].set(1.1)
    assert jnp.array_equal(state.rewards, expected)
