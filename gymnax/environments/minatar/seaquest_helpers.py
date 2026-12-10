"""Fixed-buffer array operations shared by Seaquest transitions and rendering."""

import jax
import jax.numpy as jnp

BOARD_SIZE = 10
MAX_ENTITIES = 100


def active_mask(count: jax.Array) -> jax.Array:
    """Return a fixed-size mask for the active prefix of an entity buffer."""
    return jnp.arange(MAX_ENTITIES) < count


def compact(entities: jax.Array, keep: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Keep the rows selected by `keep`, packed to the front in their old order."""
    destinations = jnp.maximum(jnp.cumsum(keep.astype(jnp.int32)) - 1, 0)
    values = jnp.where(keep[:, None], entities, 0)
    compacted = jnp.zeros_like(entities).at[destinations].add(values)
    return compacted, jnp.sum(keep, dtype=jnp.int32)


def append(
    entities: jax.Array, count: jax.Array, entity: jax.Array, enabled: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Append one entity if `enabled` and fixed capacity remains."""
    can_append = jnp.logical_and(enabled, count < MAX_ENTITIES)
    safe_index = jnp.minimum(count, MAX_ENTITIES - 1)
    typed_entity = jnp.asarray(entity, dtype=entities.dtype)
    updated = jnp.where(can_append, typed_entity, entities[safe_index])
    return entities.at[safe_index].set(updated), count + can_append.astype(jnp.int32)


def append_many(
    entities: jax.Array, count: jax.Array, new_entities: jax.Array, enabled: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Append the `enabled` rows of `new_entities` in row order, up to capacity."""
    available = jnp.maximum(MAX_ENTITIES - count, 0)
    ranks = jnp.cumsum(enabled.astype(jnp.int32)) - 1
    add_mask = jnp.logical_and(enabled, ranks < available)
    destinations = jnp.minimum(count + jnp.maximum(ranks, 0), MAX_ENTITIES - 1)
    typed_entities = jnp.asarray(new_entities, dtype=entities.dtype)
    values = jnp.where(add_mask[:, None], typed_entities, 0)
    return entities.at[destinations].add(values), count + jnp.sum(
        add_mask, dtype=jnp.int32
    )


def advance_entities(
    entities: jax.Array, count: jax.Array, move_speed: jax.Array | int
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Advance move timers and positions without dropping out-of-bounds rows."""
    active = active_mask(count)
    moved = active & (entities[:, 3] == 0)
    direction = jnp.where(entities[:, 2] != 0, 1, -1).astype(entities.dtype)
    next_x = jnp.where(moved, entities[:, 0] + direction, entities[:, 0])
    next_timer = jnp.where(
        moved,
        jnp.asarray(move_speed, dtype=entities.dtype),
        jnp.maximum(entities[:, 3] - 1, 0),
    )
    updated = entities.at[:, 0].set(next_x).at[:, 3].set(next_timer)
    in_bounds = (next_x >= 0) & (next_x < BOARD_SIZE)
    return updated, moved, in_bounds


def move_entities(
    entities: jax.Array, count: jax.Array, move_speed: jax.Array | int
) -> tuple[jax.Array, jax.Array]:
    """Advance fish, subs, or divers whose move timer is zero; drop those leaving."""
    updated, _, in_bounds = advance_entities(entities, count, move_speed)
    return compact(updated, active_mask(count) & in_bounds)


def move_bullets(entities: jax.Array, count: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Move bullets and discard bullets leaving the board."""
    active = active_mask(count)
    step = jnp.where(entities[:, 2] != 0, 1, -1).astype(entities.dtype)
    next_x = entities[:, 0] + step
    entities = entities.at[:, 0].set(next_x)
    return compact(entities, active & (next_x >= 0) & (next_x < BOARD_SIZE))


def match_collisions(
    primary: jax.Array,
    primary_active: jax.Array,
    secondary: jax.Array,
    secondary_active: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pair primary (reverse order) with secondary (forward order) rows per cell."""
    indices = jnp.arange(MAX_ENTITIES)
    same_ps = (
        jnp.all(primary[:, None, :2] == secondary[None, :, :2], axis=-1)
        & primary_active[:, None]
        & secondary_active[None, :]
    )
    same_pp = (
        jnp.all(primary[:, None, :2] == primary[None, :, :2], axis=-1)
        & primary_active[:, None]
        & primary_active[None, :]
    )
    same_ss = (
        jnp.all(secondary[:, None, :2] == secondary[None, :, :2], axis=-1)
        & secondary_active[:, None]
        & secondary_active[None, :]
    )
    primary_rev_rank = jnp.sum(same_pp & (indices[None, :] > indices[:, None]), axis=1)
    secondary_fwd_rank = jnp.sum(
        same_ss & (indices[None, :] < indices[:, None]), axis=1
    )
    secondary_count_at_primary = jnp.sum(same_ps, axis=1)
    primary_count_at_secondary = jnp.sum(same_ps, axis=0)
    primary_hit = primary_active & (primary_rev_rank < secondary_count_at_primary)
    secondary_hit = secondary_active & (secondary_fwd_rank < primary_count_at_secondary)
    return primary_hit, secondary_hit, jnp.sum(primary_hit, dtype=jnp.float32)


def collide_bullets(
    bullets: jax.Array,
    bullet_count: jax.Array,
    targets: jax.Array,
    target_count: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Remove colliding bullets and targets, returning the number of targets hit."""
    bullet_active = active_mask(bullet_count)
    target_active = active_mask(target_count)
    bullet_hit, target_hit, reward = match_collisions(
        bullets, bullet_active, targets, target_active
    )
    bullets, bullet_count = compact(bullets, bullet_active & ~bullet_hit)
    targets, target_count = compact(targets, target_active & ~target_hit)
    return bullets, bullet_count, targets, target_count, reward


def draw_entities(
    observation: jax.Array,
    entities: jax.Array,
    count: jax.Array,
    channel: int,
    trail: bool,
) -> jax.Array:
    """Draw active entity positions and optional direction trails."""
    active = active_mask(count)
    x = jnp.clip(entities[:, 0], 0, BOARD_SIZE - 1)
    y = jnp.clip(entities[:, 1], 0, BOARD_SIZE - 1)
    observation = observation.at[y, x, channel].max(active.astype(jnp.float32))
    if not trail:
        return observation
    back_x = entities[:, 0] + jnp.where(entities[:, 2] != 0, -1, 1)
    in_bounds = (back_x >= 0) & (back_x < BOARD_SIZE)
    return observation.at[y, jnp.clip(back_x, 0, BOARD_SIZE - 1), 3].max(
        (active & in_bounds).astype(jnp.float32)
    )
