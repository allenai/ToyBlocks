# Metrics

ToyBlocks records evaluation metrics at three granularities: **per-step**, **per-episode**, and **across-episode**. All metrics flow through a common pipeline and are saved automatically when any tracking flag is enabled.

## Architecture

```
MetricsTracker          per-step tensors   RecordMetrics         evaluate.py
(utils/metrics.py)  ──────────────────►  (wrappers/             (scripts/
                       dict[str,            record_metrics.py)    evaluate.py)
                       Tensor[num_envs]]        │                     │
                                                ├─► CSV per step      ├─► JSON per episode
                                                └─► episode summaries └─► JSON aggregates
```

### MetricsTracker

`src/toyblocks/utils/metrics.py`

Core per-step metric computation. Instantiated once in `BaseEnv.__init__` when any `track_*` config flag is enabled. Each call to `step()` reads the current simulation state (joint data, EE frame, contact sensor) and returns a flat `dict[str, Tensor[num_envs]]`. All values are scalar-per-environment tensors.

`BaseEnv` merges these tensors into `info["stats"]` via its `evaluate()` method, making them available to downstream wrappers.

### RecordMetrics

`src/toyblocks/wrappers/record_metrics.py`

A `gym.Wrapper` that sits between the environment and `RecordEpisode`. It does two things:

1. **Episode summaries** -- accumulates per-step stats and, when an episode ends, injects `{key}/mean`, `{key}/min`, `{key}/max`, and `{key}/final` into `info["final_info"]["episode"]`.
2. **Per-step CSVs** -- with `--save_step_metrics` (off by default), buffers every step's stats and writes one CSV file per completed episode to `<output_dir>/step_metrics/`, named `env{idx}_episode_NNNN.csv` where `{idx}` is the sub-environment index and `NNNN` is a per-env episode counter.

### evaluate.py

`scripts/evaluate.py`

The CLI evaluation script. After all episodes complete, it collects the episode summaries and writes:

- **Per-episode arrays** -- the raw value of each episode metric as a JSON list.
- **Across-episode aggregates** -- mean, std, min, max, and count for every metric.

Both are saved to `eval_results.json`.

## Available metrics

### Episode metrics

Always recorded when `record_metrics=True` (the default in `BaseEnvCfg`). These appear in `info["final_info"]["episode"]`.

| Key | Description |
|---|---|
| `return` | Cumulative reward over the episode |
| `episode_len` | Number of steps in the episode |
| `reward` | Mean reward per step (`return / episode_len`) |
| `success_once` | Whether the task succeeded at any point during the episode |
| `success_at_end` | Whether the task was in a success state at the final step |
| `fail_once` | Whether a failure state was reached at any point |
| `fail_at_end` | Whether the task was in a failure state at the final step |
| `hl_done` | Learned-HL runs only: whether the HL model emitted its `done` token during the episode |
| `oracle_done` | Oracle-HL runs only: whether oracle plan completion ended the episode |
| `oracle_success_backstop` | Oracle-HL runs only: whether 10 consecutive successful steps ended the episode instead |

On learned-HL runs (`--policy molmo2_maniflow`) the HL model owns termination: its `done` token ends the episode, and an episode without a `done` runs out `episode_length_s` instead of stopping on goal-success. So `success_once && !hl_done` identifies episodes where the goal was reached but the HL model failed to call it. Oracle-HL runs end on oracle plan completion or, when `--terminate_on_success` is enabled, after success holds for 10 consecutive steps. Plain LL, checkpoint, random, and replay paths retain instant goal-success termination.

### Joint metrics

Enabled by `--track_joint_metrics` or `--track_metrics`.

| Key | Description |
|---|---|
| `joint_pos_norm` | L2 norm of the joint position vector |
| `joint_vel_norm` | L2 norm of the joint velocity vector |
| `joint_accel_norm` | L2 norm of the joint acceleration vector (finite-differenced from velocity) |
| `joint_effort_norm` | L2 norm of applied torques (when available) |
| `joint_pos/{name}` | Position of individual joint (one column per joint, e.g. `joint_pos/panda_joint1`) |
| `joint_vel/{name}` | Velocity of individual joint |
| `joint_accel/{name}` | Acceleration of individual joint |
| `joint_effort/{name}` | Applied torque on individual joint |

### End-effector metrics

Enabled by `--track_ee_metrics` or `--track_metrics`. Requires a `FrameTransformer` sensor for the EE (configured automatically for supported robots).

| Key | Description |
|---|---|
| `ee_pos_x`, `ee_pos_y`, `ee_pos_z` | World-frame EE position components |
| `ee_quat_w`, `ee_quat_x`, `ee_quat_y`, `ee_quat_z` | World-frame EE orientation as a quaternion (w, x, y, z) |
| `ee_vel_norm` | L2 norm of EE linear velocity (finite-differenced from position) |
| `ee_accel_norm` | L2 norm of EE linear acceleration |

### Collision metrics

Enabled by `--track_collisions`. Adds an Isaac Lab `ContactSensor` to every robot body, which increases VRAM usage.

| Key | Description |
|---|---|
| `contact_force_norm` | Sum of per-body contact force norms across all robot bodies |
| `bodies_in_contact` | Number of robot bodies with contact force above the sensor threshold |
| `env_collision_count` | Cumulative count of body-in-contact events over the episode |
| `self_collision_count` | Cumulative count of self/filter-pair contacts (requires filter paths) |
| `contact_force/{body}/x,y,z` | Per-body 3D net contact force in world frame (e.g. `contact_force/panda_link3/x`) |
| `contact_pair/{body}/{filter}/x,y,z` | Per (body, filter-object) pair 3D force. Only available when `--collision_filter_prim_paths` is set. Filter name is the last path segment (e.g. `contact_pair/panda_link7/Block/z`). |

### Task-specific metrics

Individual tasks add their own metrics by overriding `evaluate()`. These appear under `stats/` in `eval_results.json`. For example, the **Lift** task adds:

| Key | Description |
|---|---|
| `object_to_goal_dist` | L2 distance from the object to the goal position |
| `object_to_tcp_dist` | L2 distance from the object to the end-effector |

## Output format

The output directory has this structure (`step_metrics/` only with `--save_step_metrics`):

```
runs/<run_name>/
├── eval_results.json
└── step_metrics/
    ├── env0_episode_0000.csv
    ├── env0_episode_0001.csv
    ├── env1_episode_0000.csv
    └── ...
```

### eval_results.json

```text
{
  "args": { ... },
  "num_episodes": 10,
  "elapsed_seconds": 42.3,
  "per_episode": {
    "return": [1.2, 0.8, ...],
    "success_once": [1.0, 0.0, ...],
    "stats/ee_pos_x/mean": [0.61, 0.59, ...],
    ...
  },
  "metrics": {
    "return": { "mean": 0.95, "std": 0.21, "min": 0.3, "max": 1.5, "count": 10 },
    "stats/joint_vel_norm/mean": { "mean": 0.12, "std": 0.03, ... },
    ...
  }
}
```

- `per_episode` -- one list per metric key, where element *i* is the value for episode *i*.
- `metrics` -- across-episode aggregates (mean, std, min, max, count) for every metric key.

Episode-level stat keys are prefixed with `stats/` and suffixed with the aggregation (`/mean`, `/min`, `/max`, `/final`). For example, `stats/ee_pos_x/mean` is the mean of `ee_pos_x` over all steps in a single episode.

### Per-step CSVs

Each CSV has one row per simulation step and one column per metric. The first column is `step` (0-indexed). All values are raw floats from that step.

```
step,joint_pos_norm,joint_vel_norm,...,ee_pos_x,ee_pos_y,...,contact_force_norm,...
0,3.118,1.039,...,1.612,-1.001,...,0.0,...
1,3.143,1.310,...,1.607,-1.005,...,0.0,...
```

When running with `num_envs > 1`, each sub-environment gets its own set of CSVs named `env{idx}_episode_NNNN.csv`, where `{idx}` is the env index and `NNNN` is a per-env episode counter that increments each time that env finishes an episode. If the evaluation ends mid-episode, partial files are saved with a `_partial` suffix.

## CLI flags

| Flag | Description |
|---|---|
| `--track_metrics` | Enable both joint and EE metrics (equivalent to `--track_joint_metrics --track_ee_metrics`) |
| `--track_joint_metrics` | Track per-step joint position, velocity, acceleration, and effort |
| `--track_ee_metrics` | Track per-step end-effector position, orientation, velocity, and acceleration |
| `--track_collisions` | Track per-step collision forces and counts. Adds a `ContactSensor` to the scene (increases VRAM) |
| `--collision_filter_prim_paths` | Prim path expressions for collision filter targets (e.g. `'{ENV_REGEX_NS}/Block'`). Only used with `--track_collisions` |
| `--collision_filter_body_names` | Robot body names to create per-body filter sensors for (e.g. `panda_link7 panda_link8`). Required together with `--collision_filter_prim_paths` to get `contact_pair/` metrics. Each listed body gets a lightweight single-body contact sensor |

Example with zero actions (no policy server needed, useful for sanity-checking metrics collection):

```bash
python scripts/evaluate.py \
    --task ToyBlocks-Lift-v0 \
    --track_metrics \
    --track_collisions \
    --collision_filter_prim_paths '{ENV_REGEX_NS}/Block' \
    --collision_filter_body_names panda_link7 panda_link8 \
    --num_envs 4 --num_eval_steps 200 --save_step_metrics --headless
```

`--track_metrics`, `--track_joint_metrics` and `--track_ee_metrics` are on by default; turn
them off with `--no-track_metrics`. `--save_step_metrics` writes the per-step CSVs described
above.

## How to extend

### Add a task-specific metric

Override `evaluate()` in your task environment. Call `super().evaluate()` first so that `MetricsTracker` stats are included, then add your own entries to the `stats` sub-dict.

```python
def evaluate(self) -> dict:
    result = super().evaluate()
    stats = result.setdefault("stats", {})
    stats["my_distance"] = torch.linalg.norm(
        self.object.data.root_pos_w - self.target_pos, dim=-1
    )
    return result
```

The value must be a `[num_envs]` tensor. It will automatically appear in the per-step CSVs and episode summaries.

### Add a new MetricsTracker category

1. Add a boolean flag to `BaseEnvCfg` (in `src/toyblocks/tasks/base_env_cfg.py`):

```python
track_my_sensor: bool = False
```

2. Add a corresponding `--track_my_sensor` field to the `Args` dataclass in `scripts/evaluate.py` and wire it through `_make_env`.

3. In `MetricsTracker.__init__`, initialize any buffers gated on the new flag.

4. Add a `_compute_my_sensor_metrics()` method that returns `dict[str, Tensor[num_envs]]`.

5. Call it from `MetricsTracker.step()`:

```python
if self._track_my_sensor:
    stats.update(self._compute_my_sensor_metrics())
```

6. If the sensor needs setup during scene creation, add the initialization logic to `BaseEnv._setup_scene()` (similar to how `ContactSensor` is added when `track_collisions` is `True`).
