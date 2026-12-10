"""NumPy sub-step helpers mirroring upstream MinAtar Seaquest."""

shot_cool_down = 5
diver_move_interval = 5
enemy_shot_interval = 10
max_oxygen = 200


def step_agent_numpy(env, action):
    """Apply player movement or firing to the MinAtar Seaquest environment."""
    a = env.env.action_map[action]
    if a == "f" and env.env.shot_timer == 0:
        env.env.f_bullets += [[env.env.sub_x, env.env.sub_y, env.env.sub_or]]
        env.env.shot_timer = shot_cool_down
    elif a == "l":
        env.env.sub_x = max(0, env.env.sub_x - 1)
        env.env.sub_or = False
    elif a == "r":
        env.env.sub_x = min(9, env.env.sub_x + 1)
        env.env.sub_or = True
    elif a == "u":
        env.env.sub_y = max(0, env.env.sub_y - 1)
    elif a == "d":
        env.env.sub_y = min(8, env.env.sub_y + 1)


def step_bullets_numpy(env):
    """Update friendly bullets and resolve hits on fish and enemy subs."""
    r = 0
    for bullet in reversed(env.env.f_bullets):
        bullet[0] += 1 if bullet[2] else -1
        if bullet[0] < 0 or bullet[0] > 9:
            env.env.f_bullets.remove(bullet)
        else:
            removed = False
            for x in env.env.e_fish:
                if bullet[0:2] == x[0:2]:
                    env.env.e_fish.remove(x)
                    env.env.f_bullets.remove(bullet)
                    r += 1
                    removed = True
                    break
            if not removed:
                for x in env.env.e_subs:
                    if bullet[0:2] == x[0:2]:
                        env.env.e_subs.remove(x)
                        env.env.f_bullets.remove(bullet)
                        r += 1
                        break
    return r


def step_divers_numpy(env):
    """Update divers and rescue those colliding with the player's submarine."""
    for diver in reversed(env.env.divers):
        if diver[0:2] == [env.env.sub_x, env.env.sub_y] and env.env.diver_count < 6:
            env.env.divers.remove(diver)
            env.env.diver_count += 1
        else:
            if diver[3] == 0:
                diver[3] = diver_move_interval
                diver[0] += 1 if diver[2] else -1
                if diver[0] < 0 or diver[0] > 9:
                    env.env.divers.remove(diver)
                elif (
                    diver[0:2] == [env.env.sub_x, env.env.sub_y]
                    and env.env.diver_count < 6
                ):
                    env.env.divers.remove(diver)
                    env.env.diver_count += 1
            else:
                diver[3] -= 1


def step_e_subs_numpy(env):
    """Update enemy submarines, their collisions, and their shots."""
    r = 0
    for sub in reversed(env.env.e_subs):
        if sub[0:2] == [env.env.sub_x, env.env.sub_y]:
            env.env.terminal = True
        if sub[3] == 0:
            sub[3] = env.env.move_speed
            sub[0] += 1 if sub[2] else -1
            if sub[0] < 0 or sub[0] > 9:
                env.env.e_subs.remove(sub)
            elif sub[0:2] == [env.env.sub_x, env.env.sub_y]:
                env.env.terminal = True
            else:
                for x in env.env.f_bullets:
                    if sub[0:2] == x[0:2]:
                        env.env.e_subs.remove(sub)
                        env.env.f_bullets.remove(x)
                        r += 1
                        break
        else:
            sub[3] -= 1
        if sub[4] == 0:
            sub[4] = enemy_shot_interval
            env.env.e_bullets += [[sub[0], sub[1], sub[2]]]
        else:
            sub[4] -= 1
    return r, env.env.terminal


def step_e_bullets_numpy(env):
    """Update enemy bullets and check collisions with the player's submarine."""
    for bullet in reversed(env.env.e_bullets):
        if bullet[0:2] == [env.env.sub_x, env.env.sub_y]:
            env.env.terminal = True
        bullet[0] += 1 if bullet[2] else -1
        if bullet[0] < 0 or bullet[0] > 9:
            env.env.e_bullets.remove(bullet)
        else:
            if bullet[0:2] == [env.env.sub_x, env.env.sub_y]:
                env.env.terminal = True
    return env.env.terminal


def step_e_fish_numpy(env):
    """Update enemy fish and resolve bullet hits and sub collisions."""
    r = 0
    for fish in reversed(env.env.e_fish):
        if fish[0:2] == [env.env.sub_x, env.env.sub_y]:
            env.env.terminal = True
        if fish[3] == 0:
            fish[3] = env.env.move_speed
            fish[0] += 1 if fish[2] else -1
            if fish[0] < 0 or fish[0] > 9:
                env.env.e_fish.remove(fish)
            elif fish[0:2] == [env.env.sub_x, env.env.sub_y]:
                env.env.terminal = True
            else:
                for x in env.env.f_bullets:
                    if fish[0:2] == x[0:2]:
                        env.env.e_fish.remove(fish)
                        env.env.f_bullets.remove(x)
                        r += 1
                        break
        else:
            fish[3] -= 1
    return r, env.env.terminal


def step_timers_numpy(env):
    """Update spawn/shot timers, oxygen, surfacing, and difficulty ramping."""
    r = 0
    env.env.e_spawn_timer -= env.env.e_spawn_timer > 0
    env.env.d_spawn_timer -= env.env.d_spawn_timer > 0
    env.env.shot_timer -= env.env.shot_timer > 0
    if env.env.oxygen <= 0:
        env.env.terminal = True
    if env.env.sub_y > 0:
        env.env.oxygen -= 1
        env.env.surface = False
    else:
        if not env.env.surface:
            if env.env.diver_count == 0:
                env.env.terminal = True
            else:
                r += env.env._surface()
    return r, env.env.terminal
