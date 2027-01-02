"""Jittable spaces describing actions, observations and states."""

import collections
from collections.abc import Mapping, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gymnasium import spaces as gspc


class Space:
    """Abstract base class of all spaces."""

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample a random element of the space.

        Args:
            key: PRNG key.

        Returns:
            A random element of the space.
        """
        raise NotImplementedError

    def contains(self, x: jax.Array) -> Any:
        """Check whether `x` is an element of the space.

        Args:
            x: Candidate element.

        Returns:
            A boolean scalar array.
        """
        raise NotImplementedError


class Discrete(Space):
    """Space of the integers `0, ..., num_categories - 1`.

    Args:
        num_categories: Number of integer values in the space.
        dtype: Integer dtype of sampled elements. `int32` by default; `int64` is
            available when JAX x64 mode is enabled.

    Attributes:
        n: Number of integer values in the space.
        shape: Shape of an element, always `()`.
        dtype: Integer dtype of sampled elements.
    """

    def __init__(self, num_categories: int, *, dtype: Any = jnp.int32):
        assert num_categories >= 0
        try:
            dtype = jnp.dtype(dtype)
        except TypeError as error:
            raise ValueError("Discrete dtype must be int32 or int64") from error
        if dtype == jnp.dtype(jnp.int64) and not jax.config.read("jax_enable_x64"):
            raise ValueError("Discrete(dtype=int64) requires JAX x64 mode")
        if dtype not in (jnp.dtype(jnp.int32), jnp.dtype(jnp.int64)):
            raise ValueError("Discrete dtype must be int32 or int64")

        self.n = num_categories
        self.shape = ()
        self.dtype = dtype

    def __repr__(self) -> str:
        """Return a concise representation for interactive inspection."""
        return f"Discrete({self.n}, dtype={self.dtype.name})"

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample an integer uniformly from the space."""
        return jax.random.randint(
            key,
            shape=self.shape,
            minval=0,
            maxval=self.n,
            dtype=self.dtype,
        )

    def contains(self, x: jax.Array) -> jax.Array:
        """Check whether `x` lies in `[0, n)` after casting it to the space dtype."""
        x = jnp.asarray(x, dtype=self.dtype)
        # type_cond = isinstance(x, self.dtype)
        # shape_cond = (x.shape == self.shape)
        range_cond = jnp.logical_and(
            x >= jnp.asarray(0, dtype=self.dtype),
            x < jnp.asarray(self.n, dtype=self.dtype),
        )
        return range_cond


class Box(Space):
    """Space of arrays with elementwise lower and upper bounds.

    Args:
        low: Lower bound, a scalar or an array broadcastable to `shape`.
        high: Upper bound, a scalar or an array broadcastable to `shape`.
        shape: Shape of an element.
        dtype: Dtype of sampled elements.
    """

    def __init__(
        self,
        low: jnp.ndarray | float,
        high: jnp.ndarray | float,
        shape: Any,  # Tuple[int],
        dtype: jnp.dtype = jnp.float32,
    ):
        self.low = low
        self.high = high
        self.shape = tuple(shape)
        self.dtype = dtype

    def __repr__(self) -> str:
        """Return the configured bounds, shape, and dtype."""
        return (
            f"Box(low={_format_bound(self.low)}, high={_format_bound(self.high)}, "
            f"shape={self.shape}, dtype={np.dtype(self.dtype).name})"
        )

    def sample(self, key: jax.Array) -> jax.Array:
        """Sample an array uniformly between `low` and `high`.

        For integer and boolean dtypes every value in `[low, high]` is equally
        likely, including both bounds.
        """
        if jnp.issubdtype(self.dtype, jnp.integer) or jnp.issubdtype(
            self.dtype, jnp.bool_
        ):
            # The bounds are inclusive: draw from [low, high + 1) and round down.
            # Work in float so that `high + 1` cannot wrap around for bounds given
            # in the space's own integer dtype, such as `np.uint8(255)`.
            low = jnp.ceil(jnp.asarray(self.low, dtype=float))
            high = jnp.floor(jnp.asarray(self.high, dtype=float))
            sample = jax.random.uniform(
                key, shape=self.shape, minval=low, maxval=high + 1
            )
            return jnp.clip(jnp.floor(sample), low, high).astype(self.dtype)
        return jax.random.uniform(
            key, shape=self.shape, minval=self.low, maxval=self.high
        ).astype(self.dtype)

    def contains(self, x: jax.Array) -> jax.Array:
        """Check one element's shape and bounds. Use vmap for a batch."""
        x = jnp.asarray(x)
        # Check before comparing: broadcasting can hide an extra batch axis
        # or raise when a candidate is incompatible with array bounds.
        if x.shape != self.shape:
            return jnp.asarray(False)
        return jnp.logical_and(jnp.all(x >= self.low), jnp.all(x <= self.high))


class Dict(Space):
    """Space of dictionaries whose values come from named subspaces.

    Args:
        spaces: Mapping from key to subspace.
    """

    def __init__(self, spaces: Any):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def __repr__(self) -> str:
        """Return the representations of the keyed child spaces."""
        return f"Dict({self.spaces!r})"

    def sample(self, key: jax.Array) -> Any:
        """Sample every subspace and return the samples as an ordered dictionary."""
        key_split = jax.random.split(key, self.num_spaces)
        return collections.OrderedDict(
            [
                (k, self.spaces[k].sample(key_split[i]))
                for i, k in enumerate(self.spaces)
            ]
        )

    def contains(self, x: jax.Array) -> bool:
        """Check whether every entry of `x` lies in its subspace.

        `x` may be a mapping or an object with one attribute per key, such as an
        environment state.
        """
        # type_cond = isinstance(x, Dict)
        # num_space_cond = len(x) != len(self.spaces)
        # Check for each space individually
        out_of_space = 0
        for k, space in self.spaces.items():
            value = x[k] if isinstance(x, Mapping) else getattr(x, k)
            out_of_space += 1 - space.contains(value).astype(jnp.int32)
        return out_of_space == 0


class Tuple(Space):
    """Space of tuples whose entries come from a sequence of subspaces.

    Args:
        spaces: Subspaces, one per tuple entry.
    """

    def __init__(self, spaces: Sequence[Space]):
        self.spaces = spaces
        self.num_spaces = len(spaces)

    def __repr__(self) -> str:
        """Return the representations of the child spaces."""
        return f"Tuple({tuple(self.spaces)!r})"

    def sample(self, key: jax.Array) -> Any:
        """Sample every subspace and return the samples as a tuple."""
        key_split = jax.random.split(key, self.num_spaces)
        return tuple([s.sample(key_split[i]) for i, s in enumerate(self.spaces)])

    def contains(self, x: jax.Array) -> bool:
        """Check whether every entry of `x` lies in its subspace."""
        # type_cond = isinstance(x, tuple)
        # num_space_cond = len(x) != len(self.spaces)
        # Check for each space individually
        out_of_space = 0
        for i, space in enumerate(self.spaces):
            out_of_space += 1 - space.contains(x[i])
        return out_of_space == 0


def gymnax_space_to_gym_space(space: Space) -> gspc.Space:
    """Convert a Gymnax space to the equivalent Gymnasium space.

    Args:
        space: Gymnax space; `Dict` and `Tuple` spaces are converted recursively.

    Returns:
        The equivalent `gymnasium.spaces` space.

    Raises:
        NotImplementedError: If the space type has no Gymnasium equivalent.
    """
    if isinstance(space, Discrete):
        return gspc.Discrete(space.n)
    elif isinstance(space, Box):
        low = _normalize_box_bound(space.low, space.shape)
        high = _normalize_box_bound(space.high, space.shape)
        return gspc.Box(low, high, space.shape, space.dtype)
    elif isinstance(space, Dict):
        return gspc.Dict(
            {
                key: gymnax_space_to_gym_space(value)
                for key, value in space.spaces.items()
            }
        )
    elif isinstance(space, Tuple):
        children = tuple(gymnax_space_to_gym_space(child) for child in space.spaces)
        return gspc.Tuple(children)
    else:
        raise NotImplementedError(
            f"Conversion of {space.__class__.__name__} not supported"
        )


def _normalize_box_bound(bound: Any, shape: Any) -> Any:
    # Gymnasium may normalize array bounds in place for integer spaces.
    array = np.array(bound)
    if array.size != 1:
        return np.broadcast_to(array, shape).copy()
    value = array.item()
    # Gymnasium rejects Python bool bounds, including for boolean spaces.
    return int(value) if isinstance(value, bool) else value


def _format_bound(value: jax.Array | float) -> str:
    """Format scalar and array bounds without JAX device details."""
    if isinstance(value, jax.core.Tracer):
        # Traced bounds (e.g. inside jit or grad) have no concrete values to
        # print, and a tracer's own repr can expose every primal value.
        shape = ",".join(str(dim) for dim in value.shape)
        return f"<traced {np.dtype(value.dtype).name}[{shape}]>"
    array = np.asarray(value)
    if array.ndim == 0:
        return repr(array.item())
    return np.array2string(array, threshold=6)
