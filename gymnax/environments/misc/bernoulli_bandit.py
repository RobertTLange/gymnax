"""JAX implementation of a two-armed Bernoulli bandit for meta-learning."""

from typing import Any

import jax
import jax.numpy as jnp
from flax import struct

from gymnax.environments import environment, spaces


@struct.dataclass
class EnvState(environment.EnvState):
    """State of the BernoulliBandit environment.

    Attributes:
        last_action: Arm pulled in the previous step (0 after a reset).
        last_reward: Reward received in the previous step (0 after a reset).
        exp_reward_best: Reward probability of the better arm.
        reward_probs: Array of shape `(2,)` with the reward probability of each
            arm.
        time: Number of steps taken in the current episode.
    """

    last_action: jax.Array
    last_reward: jax.Array
    exp_reward_best: jax.Array
    reward_probs: jax.Array
    time: float


@struct.dataclass
class EnvParams(environment.EnvParams):
    """Parameters of the BernoulliBandit environment.

    Attributes:
        reward_prob: Reward probability of one arm. The other arm pays out with
            probability `1 - reward_prob`.
        normalize_time: Whether the time step in the observation is rescaled to
            `[min_lim, max_lim]` instead of given as a raw step count.
        max_steps_in_episode: Number of steps after which the episode is truncated.
        min_lim: Normalized time value at step 0.
        max_lim: Normalized time value at step `t_max`.
        t_max: Step count that is mapped to `max_lim` by the time normalization.
    """

    reward_prob: float = 0.1
    normalize_time: bool = True
    max_steps_in_episode: float = 100.0
    min_lim: float = -1.0
    max_lim: float = 1.0
    t_max: int = 100


class BernoulliBandit(environment.Environment[EnvState, EnvParams]):
    """Find and exploit the better of two Bernoulli arms within an episode.

    Two-armed Bernoulli bandit for meta-learning as in Wang et al. (2017). At every
    reset one arm is assigned the reward probability `params.reward_prob` and the
    other `1 - params.reward_prob`, with the assignment chosen uniformly at random.
    The probabilities stay fixed for the whole episode.

    - Observation: `Box` of shape `(4,)` with the last reward, the one-hot encoded
      last action and the time step (normalized if `params.normalize_time`).
    - Actions: `Discrete(2)`. The index of the arm to pull.
    - Reward: 1 with the reward probability of the pulled arm, otherwise 0.
    - Termination: never.
    - Truncation: after `params.max_steps_in_episode` steps (100 by default).

    References:
        - [Wang et al. (2017)](https://arxiv.org/abs/1611.05763)
    """

    @property
    def default_params(self) -> EnvParams:
        """Default environment parameters for BernoulliBandit-misc."""
        return EnvParams()

    def step_env(
        self,
        key: jax.Array,
        state: EnvState,
        action: int | float | jax.Array,
        params: EnvParams,
    ) -> tuple[jax.Array, EnvState, jax.Array, jax.Array, dict[Any, Any]]:
        """Sample bernoulli reward, increase counter, construct input."""
        reward = jax.random.bernoulli(key, state.reward_probs[action]).astype(jnp.int32)
        state = EnvState(
            last_action=action,
            last_reward=reward,
            exp_reward_best=state.exp_reward_best,
            reward_probs=state.reward_probs,
            time=state.time + 1,
        )
        done = self.is_terminal(state, params)
        return (
            jax.lax.stop_gradient(self.get_obs(state, params)),
            jax.lax.stop_gradient(state),
            reward,
            done,
            {"discount": self.discount(state, params)},
        )

    def reset_env(
        self, key: jax.Array, params: EnvParams
    ) -> tuple[jax.Array, EnvState]:
        """Reset environment state by sampling the arm reward probabilities."""
        # Sample reward function + construct state as concat with timestamp
        p1 = jax.random.choice(
            key,
            jnp.array([params.reward_prob, 1 - params.reward_prob]),
            shape=(1,),
        ).squeeze()

        state = EnvState(
            last_action=jnp.array(0),
            last_reward=jnp.array(0),
            exp_reward_best=jax.lax.select(p1 > 0.5, p1, 1 - p1),
            reward_probs=jnp.array([p1, 1 - p1]),
            time=0.0,
        )
        return self.get_obs(state, params), state

    def get_obs(self, state: EnvState, params: EnvParams, key=None) -> jax.Array:
        """Concatenate reward, one-hot action and time stamp."""
        action_one_hot = jax.nn.one_hot(state.last_action, 2).squeeze()
        time_rep = jax.lax.select(
            params.normalize_time,
            time_normalization(
                state.time, params.min_lim, params.max_lim, params.t_max
            ),
            state.time,
        )
        return jnp.hstack([state.last_reward, action_one_hot, time_rep])

    def is_terminated(self, state: EnvState, params: EnvParams) -> jax.Array:
        """Check whether state is terminal."""
        return jnp.array(False)

    @property
    def name(self) -> str:
        """Environment name."""
        return "BernoulliBandit-misc"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return 2

    def action_space(self, params: EnvParams | None = None) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Discrete(self.num_actions)

    def observation_space(self, params: EnvParams) -> spaces.Box:
        """Observation space of the environment."""
        t_start = jnp.asarray(0.0, dtype=jnp.float32)
        t_end = jnp.asarray(params.max_steps_in_episode, dtype=jnp.float32)
        min_lim = jnp.asarray(params.min_lim, dtype=jnp.float32)
        max_lim = jnp.asarray(params.max_lim, dtype=jnp.float32)
        t_max = jnp.asarray(params.t_max, dtype=jnp.float32)
        norm_start = time_normalization(t_start, min_lim, max_lim, t_max)
        norm_end = time_normalization(t_end, min_lim, max_lim, t_max)
        min_time = jnp.where(
            params.normalize_time, jnp.minimum(norm_start, norm_end), t_start
        )
        max_time = jnp.where(
            params.normalize_time, jnp.maximum(norm_start, norm_end), t_end
        )
        low = jnp.array([0.0, 0.0, 0.0, min_time], dtype=jnp.float32)
        high = jnp.array([1.0, 1.0, 1.0, max_time], dtype=jnp.float32)
        return spaces.Box(low, high, (4,), jnp.float32)

    def state_space(self, params: EnvParams) -> spaces.Dict:
        """State space of the environment."""
        return spaces.Dict(
            {
                "last_action": spaces.Discrete(self.num_actions),
                "last_reward": spaces.Discrete(2),
                "exp_reward_best": spaces.Box(0, 1, (2,), jnp.float32),
                "reward_probs": spaces.Box(0, 1, (2,), jnp.float32),
                "time": spaces.Discrete(int(params.max_steps_in_episode)),
            }
        )


def time_normalization(
    t: float,
    min_lim: float = -1.0,
    max_lim: float = 1.0,
    t_max: int = 100,
) -> float:
    """Linearly rescale `t` so that 0 maps to `min_lim` and `t_max` to `max_lim`."""
    return (max_lim - min_lim) * t / t_max + min_lim
