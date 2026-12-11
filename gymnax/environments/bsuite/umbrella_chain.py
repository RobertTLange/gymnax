"""JAX implementation of the bsuite UmbrellaChain environment."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from gymnax.environments import environment, spaces


@struct.dataclass
class EnvState(environment.EnvState):
    """State of the UmbrellaChain environment.

    Attributes:
        need_umbrella: Whether the umbrella is needed at the end of the chain, 0 or
            1.
        has_umbrella: Whether the agent carries the umbrella, 0 or 1. Sampled at
            reset and overwritten by the first action of the episode.
        total_regret: Regret of the current episode. A wrong umbrella choice adds 2
            on the last step.
        time: Number of steps taken in the current episode.
    """

    need_umbrella: int
    has_umbrella: int
    total_regret: int
    time: int


@struct.dataclass
class EnvParams(environment.EnvParams):
    """Parameters of the UmbrellaChain environment.

    Attributes:
        chain_length: Number of steps in an episode.
        max_steps_in_episode: Number of steps after which the episode is truncated.
    """

    chain_length: int = 10
    max_steps_in_episode: int = 100


class UmbrellaChain(environment.Environment[EnvState, EnvParams]):
    """Decide at the first step whether to take an umbrella needed at the last.

    JAX port of the bsuite UmbrellaChain environment, a test of credit assignment.
    Only the first action of an episode matters: it sets whether the agent carries
    the umbrella. The reward that depends on it arrives at the end of the chain,
    after random rewards that are unrelated to the actions. Each reset samples
    `need_umbrella` and the initial `has_umbrella` with probability 0.5 each.

    - Observation: `Box` of shape `(3 + n_distractor,)` with `need_umbrella`,
      `has_umbrella`, the remaining time `1 - time / params.chain_length` and
      `n_distractor` random bits that are resampled at every step.
    - Actions: `Discrete(2)`. The first action of the episode sets `has_umbrella`,
      later actions are ignored.
    - Reward: on the last step, 1 if `has_umbrella` equals `need_umbrella` and -1
      otherwise. On all other steps, 1 or -1 with equal probability.
    - Termination: after `params.chain_length` steps (10 by default).
    - Truncation: after `params.max_steps_in_episode` steps (100 by default).

    Args:
        n_distractor: Number of random distractor bits appended to the observation.

    References:
        - [Osband et al. (2020)](https://arxiv.org/abs/1908.03568)
        - [bsuite implementation](https://github.com/google-deepmind/bsuite/blob/main/bsuite/environments/umbrella_chain.py)
    """

    def __init__(self, n_distractor: int = 0):
        super().__init__()
        self.n_distractor = n_distractor

    @property
    def default_params(self) -> EnvParams:
        """Default environment parameters for UmbrellaChain-bsuite."""
        return EnvParams()

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        """Perform single timestep state transition."""
        has_umbrella = jax.lax.select(state.time + 1 == 1, action, state.has_umbrella)
        reward = 0
        # Check if chain is full/up
        chain_full = state.time + 1 == params.chain_length
        has_need = has_umbrella == state.need_umbrella
        reward += jnp.logical_and(chain_full, has_need)
        reward -= jnp.logical_and(chain_full, 1 - has_need)
        total_regret = state.total_regret + 2 * jnp.logical_and(
            chain_full, 1 - has_need
        )

        # If chain is not full/up add random rewards
        key_reward, key_distractor = jax.random.split(key)
        random_rew = 2 * jax.random.bernoulli(key_reward, p=0.5, shape=()) - 1
        reward += (1 - chain_full) * random_rew

        state = EnvState(
            need_umbrella=jnp.int32(state.need_umbrella),
            has_umbrella=jnp.int32(has_umbrella),
            total_regret=jnp.int32(total_regret),
            time=state.time + 1,
        )
        # Check game condition & no. steps for termination condition
        done = self.is_terminal(state, params)
        info = {"discount": self.discount(state, params)}
        return (
            jax.lax.stop_gradient(
                self.get_obs(state=state, key=key_distractor, params=params)
            ),
            jax.lax.stop_gradient(state),
            reward,
            done,
            info,
        )

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState]:
        """Reset environment state by sampling the umbrella need and possession."""
        key_need, key_has, key_distractor = jax.random.split(key, 3)
        need_umbrella = jnp.int32(jax.random.bernoulli(key_need, p=0.5, shape=()))
        has_umbrella = jnp.int32(jax.random.bernoulli(key_has, p=0.5, shape=()))
        state = EnvState(
            need_umbrella=need_umbrella,
            has_umbrella=has_umbrella,
            total_regret=0,
            time=0,
        )
        return self.get_obs(state=state, key=key_distractor, params=params), state

    def get_obs(self, state: EnvState, key: jax.Array, params: EnvParams) -> jax.Array:
        """Return observation from raw state trafo."""
        obs = jnp.zeros(shape=(3 + self.n_distractor,), dtype=jnp.float32)
        obs = obs.at[0].set(state.need_umbrella)
        obs = obs.at[1].set(state.has_umbrella)
        obs = obs.at[2].set(jnp.clip(1.0 - state.time / params.chain_length, 0.0, 1.0))
        obs = obs.at[3:].set(
            jax.random.bernoulli(key, p=0.5, shape=(self.n_distractor,)),
        )
        return obs

    def is_terminated(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Check whether state is terminal."""
        done_chain = state.time == params.chain_length
        return done_chain

    @property
    def name(self) -> str:
        """Environment name."""
        return "UmbrellaChain-bsuite"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 2

    def action_space(self, params: EnvParams | None = None) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Discrete(2)

    def observation_space(self, params: EnvParams) -> spaces.Box:
        """Observation space of the environment."""
        return spaces.Box(0, 1, (3 + self.n_distractor,))

    def state_space(self, params: EnvParams) -> spaces.Dict:
        """State space of the environment."""
        return spaces.Dict(
            {
                "need_umbrella": spaces.Discrete(2),
                "has_umbrella": spaces.Discrete(2),
                "total_regret": spaces.Discrete(1000),
                "time": spaces.Discrete(params.max_steps_in_episode),
            }
        )
