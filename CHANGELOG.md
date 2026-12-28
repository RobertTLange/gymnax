### [Unreleased] - TBD

- Fixed `Asterix-MinAtar` difficulty ramping to stop lowering `move_speed` at 1
  like upstream MinAtar, preventing `move_speed` from reaching 0 and freezing
  entity movement under faster `EnvParams` starts (#151). Thanks to
  @hassaanch23!

- Fixed `Box.contains` to reject candidates whose shape does not match the
  space before broadcasting bounds (use `jax.vmap(space.contains)` for batches),
  normalized `Box.shape` to a tuple, coerced sequence inputs, and aligned stale
  `state_space` shapes in `BernoulliBandit-misc`, `Swimmer-misc`, and
  `Reacher-misc` (#149). Thanks to @Sivadheeraj5356!

- Fixed `DiscountingChain-bsuite` to take `mapping_seed` modulo `n_actions` as
  in upstream bsuite, so sweep seeds `>= n_actions` assign `optimal_return`
  instead of being silently dropped by JAX (#150). Thanks to @hassaanch23!

- Fixed `Reacher-misc` to build observations by flat concatenation so any
  `num_joints` works instead of crashing for values other than 2, and fixed the
  `angle_vels` shape tuple in `state_space` (#148). Thanks to @Amadeus415!

- Fixed `MetaMaze-misc` start position calculation so the agent starts at the
  maze center (or the adjacent walkable cell when the exact center is a wall)
  across all odd `maze_size` and `rf_size` values while preserving the default
  9x9 start (#147). Thanks to @Amadeus415!

- Fixed `Asterix-MinAtar` entity spawning so `while_sample_slots` checks all
  eight permuted slots and spawns on a full board no longer overwrite a live
  entity, matching upstream MinAtar (#146). Thanks to @zuraiz-anjum!

- Fixed `MountainCarContinuous-v0` to zero negative velocity at `min_position`
  rather than `goal_position`, matching Gymnasium's left-wall dynamics (#145).
  Thanks to @zuraiz-anjum!

- Sped up `Freeway-MinAtar` rollouts by vectorizing `step_cars` to update all
  eight lanes and check pre- and post-move collisions in a single pass (#144).
  Thanks to @dexhunter!

- Fixed `GymnaxToVectorGymWrapper` to declare `AutoresetMode.SAME_STEP` in
  `metadata["autoreset_mode"]`, matching Gymnax's same-step autoreset behavior.
  Gymnasium wrappers that only support next-step autoreset (such as
  `VectorObservationWrapper` subclasses) now fail loudly instead of silently
  assuming next-step autoreset (#143). Thanks to @Sivadheeraj5356!

- Fixed `GymnaxToGymWrapper` and `GymnaxToVectorGymWrapper` to cache converted
  Gymnasium spaces while `env_params` is unchanged, preserving seeded space
  RNG state across repeated property lookups and environment resets while
  refreshing bounds when `env_params` is replaced (#142). Thanks to @yqia03!

- Enforced `observation_space` and `state_space` containment in the
  registered-environment smoke suite (reset, step, `final_observation`, and
  JIT-traced `params`), fixed missing `assert` statements in legacy environment
  tests, and fixed out-of-bounds declarations and terminal float32 underflow in
  `MetaMaze-misc`, `BernoulliBandit-misc`, `PointRobot-misc`, `Pong-misc`,
  `UmbrellaChain-bsuite`, `Asterix-MinAtar`, `Freeway-MinAtar`, and
  `SpaceInvaders-MinAtar` (#137).

- Fixed `Seaquest-MinAtar` parity with upstream MinAtar: surfacing with zero
  divers now terminates without refilling oxygen or ramping difficulty, diver
  pickup and enemy submarine firing follow upstream's reverse-order iteration,
  enemy bullet collisions only apply to moving enemies, multi-entity same-cell
  bullet collisions pair 1-to-1, and JAX x64 dtype scatter warnings are
  eliminated. Added full NumPy sub-step, observation, `jit`, and `vmap` parity
  tests (#135).

- Fixed `MNISTBandit-bsuite` images being corrupted by the MNIST loader: pixel
  bytes above 127 were read as signed integers and wrapped to negative values,
  so observations fell outside the declared `[0, 1]` observation space (#133).

- Fixed Gymnasium conversion of multidimensional `Box` spaces whose array
  bounds broadcast to the declared shape, such as row or column bounds (#130).

- Fixed Brax PPO network initialization for environments such as
  `PointRobot-misc` by exposing `action_size`, `observation_size`, and `backend`
  as properties and reporting the correct dimensions. Scalar observations
  report size `1` (#129).

- Fixed `GymnaxToGymWrapper` metadata leaking between environments and into
  `gymnasium.Env`. Each instance owns its metadata dictionary and render modes
  while preserving inherited metadata values (#131).

- Fixed `GymnaxToVectorGymWrapper.reset` to accept one seed per environment as a
  list, tuple or array; integer seeds behave as before. A seed sequence whose
  length differs from `num_envs` (including an empty list, previously treated
  as seed 0) now raises `ValueError` (#128).

- Fixed the `MemoryChain-bsuite` observation space lower bound from `0` to `-1`,
  so context bits encoded as `-1` lie inside the declared `Box` (#134).

- Fixed the `GaussianBandit-misc` observation space bounds to allow unbounded
  Gaussian rewards and normalized negative time steps while keeping
  `observation_space(params)` compatible with `jax.jit` (#136).

- Fixed `GymnaxToGymWrapper` and `GymnaxToVectorGymWrapper` to convert
  observations, rewards, flags, and `info` values to NumPy (with plain `float`
  reward and `bool` flags for the single-environment wrapper) at the Gymnasium
  adapter boundary while keeping `env_state` and PRNG keys as JAX arrays (#138).

- Fixed `GymnaxToGymWrapper.reset` to call `super().reset(seed=seed)` so
  Gymnasium's `np_random` generator is initialized on seeded resets and
  `gymnasium.utils.env_checker.check_env` accepts wrapped environments (#139).

- Fixed `Catch-bsuite` to declare `float32` in `observation_space`, matching
  the observations returned by `get_obs` (#140).

- Fixed `FourRooms-misc` to declare `int32` for its coordinate
  `observation_space` and `state_space` boxes while keeping visual observations
  `float32` (#141).

Thanks to @Sivadheeraj5356 for all eleven contributions!

- Fixed `import gymnax` starting JAX's backend. FrozenLake and Snake built their
  direction tables as JAX arrays at module import, after which start-up options
  such as `jax_num_cpu_devices` or XLA flags could no longer be set. The tables
  are now tuples, and `snake.DIRECTIONS` is a tuple of `(row, col)` pairs
  rather than an array (#132). Thanks to @YannBerthelot!

### [v1.1.0] - 22/11/2026

- Added a documentation website at
  [roberttlange.github.io/gymnax](https://roberttlange.github.io/gymnax/) with
  guides, an environment overview and an API reference, built with Zensical and
  deployed to GitHub Pages.
- Documented the public API with Google-style docstrings: the `Environment`
  contract, spaces, wrappers, and the dynamics, constructor arguments,
  parameters and state fields of every built-in environment.
- Fixed `DiscountingChain.name` and `MNISTBandit.name` to return their registered
  IDs (`DiscountingChain-bsuite`, `MNISTBandit-bsuite`).
- Fixed `import gymnax` failing with `ModuleNotFoundError: No module named 'six'`
  when `six` is not installed. The MNIST loader imported `six` and `absl-py`
  without gymnax declaring them; it now uses the standard library instead.
- Added `Snake-misc`, a JAX-native Snake environment with configurable grid sizes,
  three-channel observations, and JIT/vmap support (#119).
- Fixed `Box` representations for traced bounds under JIT and autodiff, using
  concise dtype/shape metadata without exposing primal values.
- Fixed `Dict.contains()` to accept sampled and nested mappings while preserving
  attribute-based environment states (#122).
- Fixed Gymnasium conversion of broadcastable `Box` bounds, preserving boolean
  bounds and caller-owned arrays (#123).
- Fixed `FlattenObservationWrapper` to broadcast and flatten array bounds with
  observations (#124).

Thanks to @AHMETHAKANBEZIR1, @sanepunk, @mayuriphad, and @YannBerthelot for the
contributions!

### [v1.0.1] - 18/10/2026

- Widened the `jax` and `gymnasium` upper bounds (to `<0.12` and `<1.4`) so
  Gymnax can be installed alongside downstream packages requiring newer
  versions, while keeping advertised support bounded to combinations CI
  covers.
- Added Python 3.14 support. Its JAX/Flax window is narrower than the rest --
  jax `>=0.8.1` and flax `>=0.12.3` -- while the visualization extra requires
  gymnasium[classic-control] `>=1.3`; environment markers make unsupported
  combinations fail resolution rather than installation.
- Extended CI over the newly allowed range: the matrix spans 3.10-3.14, with
  extra lanes pinning the jax releases the lock skips (0.7, 0.8, 0.9), the
  declared gymnasium floor (1.1) and the 1.2 series, plus Python 3.14 core and
  visualization lanes installing their exact supported minima.

Thanks to @YannBerthelot and @jadkins99!

- Added a concise Gymnax 1.0 migration summary to the README.
- Added a persistent `LogWrapper` validity signal that distinguishes reset
  placeholders from completed-episode returns and lengths.
- Added opt-in differentiable observations and states for the five built-in
  continuous-action environments while preserving stop-gradient defaults.
- Fixed DeepSea's default episode horizon to follow its grid size, avoiding
  oversized default rollouts.
- Fixed `SpaceInvaders-MinAtar` to match MinAtar: enemy bullets are checked
  against the cannon's position after it moves, and the first wave has 24
  aliens instead of 28. Returns are not comparable with earlier versions.

Thanks to @raashish1601 for the contribution!

### [v1.0.0] - 16/08/2026

- Added Gymnasium-compatible `FrozenLake-misc`, including configurable static
  maps, dynamics, rewards, and episode limits.
- Added public factory-based `gymnax.register` support for runtime custom
  environment registration.
- Added an external-environment path to `RolloutWrapper` for direct environment
  and complete-parameter injection.
- Added readable constructor-style representations for Gymnax space objects.
- Documented pixel-style observation tensors and their renderer distinction.
- Updated release, contribution, citation, and environment-space documentation.
- Modernized Apache-2.0 package metadata for current setuptools builds.
- Removed a public Codecov badge query token from repository documentation.

Thanks to @Dcyaprogrammer!
- **Breaking:** Released the Gymnax 1.0 six-value step API: `terminated` and
  `truncated` replace the legacy `done` result. Automatic reset and
  `info["final_observation"]` remain available for terminal transitions.
- Added PyTree-safe observation autoreset and the keyed `Environment.observe`
  extension point for new custom environments.
- Added opt-in `LegacyStepAPIWrapper` for applications that require the removed
  five-value step return while migrating.
- Updated Gymnasium, Brax, EvoJAX, DM-env, pure-RL, rollout, visualization, and
  tutorial integration paths for the 1.0 terminal contract.
- Published the accepted API and compatibility RFC: a non-breaking terminal
  metadata path for 0.x and the Gymnasium-style 1.0 migration contract.
- Added JIT/vmap-safe `terminated`, `truncated`, and `final_observation`
  metadata to the five-value environment API; Gymnasium adapters now forward
  distinct terminal and time-limit flags.
- Aligned DeepSea action mappings with canonical bsuite behavior, added the
  Seaquest MinAtar environment, and introduced an opt-in sticky-action wrapper.
- Restored Gymnasium classic-control GIF visualization with the modern
  `render_mode="rgb_array"` API and an optional `visualize` dependency extra.
- Fixed Acrobot autoreset state selection under JAX x64 mode.
- Fixed `LogWrapper` reset counter dtypes so wrapped environments work in JIT
  control flow.
- Fixed `Catch-bsuite` reset state dtypes for JAX x64 control flow.
- Fixed `MemoryChain-bsuite` reset and JIT stepping when `num_bits` is greater
  than one.
- Added a keyword-only `dtype` option to `spaces.Discrete`; it defaults to
  `int32` and supports `int64` when JAX x64 mode is enabled.
- Fixed `SimpleBandit` state initialization so `rewards`, `total_regret`, and `time` are assigned to the correct fields.
- Added a regression test covering `SimpleBandit` reset and step state construction.
- Fixed `RolloutWrapper` so `num_env_steps` overrides the default episode length during scans.
- Added a regression test covering non-default `num_env_steps` rollout shapes.

Thanks to @ponseko and @jinPrelude !

### [v0.0.9] - 23/05/2025

- Migrated packaging from `setup.py` to `pyproject.toml` and added a `uv`
  lockfile.
- Updated deprecated JAX tree and random-key APIs.
- Removed direct `gym` and `chex` runtime dependencies.
- Fixed non-JIT-compatible terminal values in the Asterix and Freeway MinAtar
  environments.
- Refreshed tests, examples, and notebooks for the updated package structure.

### [v0.0.8] - 21/04/2024

Fix import errors for `matplotlib` and `seaborn` visualization.

### [v0.0.7] - 04/04/2024

1. Fixed most of the typing issues under pylint --strict.
1.1 This required unifying the interface of `step`, `step_env`, `get_obs`, 'is_terminal` for proper inheritance. 

2. `spaces` now depends on `gymnasium` instead of `gym`, adding an additional dependency. Maybe later on `gym` dependency can be completely removed since it's not maintained anymore? haven't looked into that.
3. Removed `_DeviceArray` from the tests as it's deprecated. Uses jax version `0.4.24`
4. Ran everything in `python 3.10` so technically you could support that too now.
5. In `wrapper/brax.py`, `GymnaxtoBraxWrapper` has two new methods `backend` and `observation_size`, as its required to be defined under newest brax version. Used brax version `0.10.0`.

Thanks to @Aidandos !


### [v0.0.6] - 12/04/2023

##### Added

- Gym, EvoJAX, Brax, DM env wrappers
- Reacher environment inspired by [Lenton et al. (2021)](https://github.com/unifyai/gym/)
- Swimmer environment inspired by [Lenton et al. (2021)](https://github.com/unifyai/gym/)
- Basic Pong environment inspired by [Kirsch (2018)](https://github.com/BlackHC/batch_pong_poc)

##### Fixed

- Fixed Minatar tests for jax arrays.
- Fixed reward setting in `DiscountingChain-v0`
- Fixed `Tuple` space check via enumerate.

##### Changed

- Refactored wrappers into separate sub-directory.

### [v0.0.5] - 24/08/2022
##### Fixed

- Fix deprecated `tree_multimap`.
- Fix device grabbing when using an `jnp.array` to set default in Acrobot env.

### [v0.0.3] - 15/06/2022
##### Fixed

- Fix import structure.

### [v0.0.2] - 15/06/2022

##### Added

- Fully functional API using flax-style `EnvState` and `EnvParams` for calling `env.step`. 
- MinAtar environments are not operational yet.
- Release to ensure that `evosax` 0.0.9 release can work with `GymFitness` backend in `gymnax`.

##### Changed

- Basically everything :)

### [v0.0.1] - 22/11/2021

##### Added
- Adds main `gym`-like infrastructure that is `jit`, `vmap` & `pmap` compatible:
    - Jittable environment base class: `environment.py`
    - Spaces: `Discrete`, `Continuous`, `Box`
    - Translation of numpy state to state dictionary for JAX `step`.
- Adds base set of environments:
    - OpenAI's `classic_control`: `Pendulum-v0`, `CartPole-v0`, `MountainCar-v0`, `ContinuousMountainCar-v0`, `Acrobot-v0`
    - DeepMind's `bsuite`: `Catch-bsuite`, `DeepSea-bsuite`, `DiscountingChain-bsuite`, `MemoryChain-bsuite`, `UmbrellaChain-bsuite`, `MNISTBandit-bsuite`, `SimpleBandit-bsuite`
    - `MinAtar`: `Asterix-MinAtar`, `Breakout-MinAtar`, `Freeway-MinAtar`,  `Seaquest-MinAtar`, `SpaceInvaders-MinAtar`
- Adds `tests` for comparing `gym`/`numpy` `reset` + `step`  with JAX version.
    - `tests/classic_control/test_gym_env.py`
    - `tests/bsuite/test_bsuite_env.py`
- Adds set of `notebooks` walking through the individual environments.
- Adds set of `examples` incorporating `gymnax` into JAX-based RL experiments.
    - Anakin agent - port DM Colab for gymnax
    - CMA-ES policy evolution - port blogpost with experimental minimal agent

##### Todo

- Adds benchmark infrastructure and numbers on different devices (CPU/GPU/TPU):
    - Transitions/Second & Specific rollout types vs Torch setup
        - CPU: Intel Xeon 2.4 GHz
        - GPU: V100, A100, RTX 2080Ti
        - TPU: V2, V3 - `vmap` + `pmap`
- Adds set of `experimental` utilities:
    - `dojos`: Multi-transition rollout wrapper via `lax.scan` + `jit` for sequential `step`.
    - `agents`: Minimal and evaluation agent wrappers.
- Adds miscellaneous environments: `Bandit-misc`, `Rooms-misc`
