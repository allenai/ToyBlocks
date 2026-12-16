# Replay — `scripts/evaluate.py --replay`

Replay plays each queue episode's recorded actions back through the same
eval loop a policy runs in, and measures how far the simulation drifts from
the recording. Use it to check a dataset and the eval scene together, without
a policy: a recording that does not succeed under replay will not succeed
under a policy that imitates it perfectly either.

Code: [`toyblocks.eval.replay.ReplayPolicy`](https://github.com/allenai/toyblocks/blob/main/src/toyblocks/eval/replay.py),
wired into the loop in [`run_eval.py`](https://github.com/allenai/toyblocks/blob/main/src/toyblocks/eval/run_eval.py).

## How it fits the queue-driven eval

Replay is an action source of the queue-driven eval, like a policy server:

1. `scripts/generate_task_from_dataset.py` builds the gym task from the
   LeRobot dataset (`pddl_goal` and `observation.state.object_pose.*`).
2. `scripts/serve_episode_queue.py` serves the dataset's episodes as setups.
3. Each reset applies the next setup (`apply_setup` in `TemplateEnv._reset_idx`),
   which restores the recorded frame-0 scene: robot joints (and the recorded
   frame-0 joint velocity), block poses, and, with `--use_render_params`, the
   recorded cameras and lighting.
4. `ReplayPolicy` loads that episode's parquet rows and, each step, returns
   the recorded action instead of a policy prediction.
5. After the last recorded action the episode ends, and its divergence
   metrics are added to the episode's results.

## Run it with `launch_eval.py`

`launch_eval.py --replay` starts no policy server; every eval worker runs
`evaluate.py --replay` against the queue:

```bash
python scripts/launch_eval.py --replay \
    --dataset-path data/datasets/merged/train/<dataset> \
    --episode-indices 0-7
```

- `--num-envs` defaults to 1 and must stay 1 (see [Limits](#limits)). Use
  `--num-eval-gpus` to run episodes in parallel.
- A dataset with several block sizes is replayed one size at a time: each size
  gets its own task (`<task>_s<k>`) and run, and the runs are merged into
  `runs/<task>-v0/replay/<out_subdir>/<problem_id>/<time>_replay_all`.
- Output goes to `runs/<task>-v0/replay/<out_subdir>/...`.
- `--model-path`, `--hl-model-path`, `--oracle-comparison`,
  `--replicate-noise` and `--init-after-hl-action` are rejected;
  `--use-oracle` is ignored.
- `--save-lerobot` is on by default, so every replayed episode is recorded.

## Run it by hand

For episodes that all have one block size:

```bash
DS=<record dir>/blocks_success
N=$(python -c "import json;print(json.load(open('$DS/meta/info.json'))['total_episodes'])")
IDX=$(seq -s, 0 $((N-1)))

python scripts/generate_task_from_dataset.py --dataset-path $DS \
    --domain-path src/toyblocks/tamp/blocks --output-dir src/toyblocks/tasks/autogen \
    --task-name my_replay --episode-indices $IDX --headless

python scripts/serve_episode_queue.py --dataset-path $DS --episode-indices $IDX \
    --limit $N --port 8001 &

python scripts/evaluate.py --task my_replay-v0 --seed 1 --replay \
    --queue_url http://localhost:8001/next --dataset_path $DS --output_dir runs/my_replay \
    --env-cfg.episode-length-s 200 --expert_timeout_scale 2.0 --env-cfg.num-rerenders-on-reset 4 \
    --control_mode arm_joint_gripper_position --obs_mode rgb+state --num_envs 1 \
    --track_metrics --save_lerobot --headless --device cuda:0
```

The `success_at_end` line in the log is the replay success rate.

`generate_task_from_dataset.py` picks the block assets for the camera renderer:
`train_blocks_large_no_transparency` for the Newton Warp rasterizer that `evaluate.py` uses by
default (Warp does not draw `train_blocks_large`'s decals), and `train_blocks_large` when
`TOYBLOCKS_CAMERA_RENDERER=isaac_rtx` is set or the dataset records glyph swaps. Pass
`--usd-library` to choose. If you give `evaluate.py` `--env-cfg.camera-renderer isaac_rtx`,
export `TOYBLOCKS_CAMERA_RENDERER=isaac_rtx` before generating the task as well.

## Flags

| Flag | Default | Description |
|---|---|---|
| `--replay` | `False` | Replay the queue episodes' recorded actions instead of querying a policy. Needs `--queue_url` and `--dataset_path`, and `--num_envs 1`. Cannot be combined with `--checkpoint`, `--policy_host` or `--random_actions`. |
| `--delta_actions` | `False` | Replay `action[:7]` as deltas from the current sim joint state instead of the recorded absolute `action.joint_target`. Unrecorded ticks are not replayed in this mode (see below). |
| `--replay_clip_stats` | `None` | A `stats.json` (for example a ManiFlow run's) whose `action.joint_target` q01/q99 band every replayed arm target is clamped to. Tests whether a policy trained on labels clipped to that band could still succeed. Launcher: `--replay-clip-stats`. |
| `--use_render_params` | `False` | Reproduce each episode's recorded cameras and lighting (rerendered datasets). Needs `--no-use-calibrated-cameras`. |
| `--replay_block_identity` | `True` | On glyph/colour-rerendered datasets, paint the recorded block letters and colours at reset. |
| `--control_mode` | from the dataset | Absolute joint control. With `arm_joint_gripper_position` (picked when the dataset records `action.gripper_raw`), the recorded `finger_joint` target is replayed; with `arm_joint_gripper_binary` (otherwise), the binary command is. |

What `--replay` sets for you:

- `--episode_end horizon`, so every recording plays to its last frame.
- `env_cfg.episode_length_s` is raised, if needed, to 1.1 × the longest
  episode in `--dataset_path` plus 1 s, so the global timeout never cuts a
  recording short.
- On env configs with a `replay_gripper_close_target` field (Isaac Lab 2), the
  Robotiq close target is set to `0.72`. Isaac Lab 3 configs have no such field.

## What each step does

The action is 9-dimensional: 7 absolute joint targets, the gripper command,
and the recorded `action.pd_mode`. The PD-mode channel goes to the same
`PDModeController` a policy's prediction would, so a recorded gain switch
runs the same settle hold. The recording must have a usable
`action.pd_mode` column; replay raises an error otherwise.

Older (TAMP) datagen sometimes stepped the sim without recording the tick
(for example the stiffness-settle on a hand-off). Replay detects those gaps from
the recorded joint motion and velocities, and holds the previous row's action
for the missing ticks before running the next row. The count is reported as
`replay_unrecorded_ticks`.

The terminal row (no recorded action) is not replayed.

## Divergence metrics

After action row `t`, the sim state is compared to recorded state row `t + 1`.
Each episode gets these metrics, prefixed `replay_`, in `eval_results.json`,
`eval_episodes.json` and the W&B episode table:

| Metric | Meaning |
|---|---|
| `replay_num_frames` | Recorded frames in the episode. |
| `replay_profile_switch_frame` | First frame whose PD mode (or arm stiffness) changes; `NaN` if none. |
| `replay_unrecorded_ticks` | Ticks the recording skipped that replay filled with holds (absolute replay only). |
| `replay_joint_pos_error_{mean,max,final}` | L2 norm (rad) between sim and recorded arm joint positions. |
| `replay_pre_switch_joint_pos_error_*`, `replay_post_switch_joint_pos_error_*` | The same, split at the PD switch. |
| `replay_object_<name>_pos_error_*` | L2 distance (m) between sim and recorded position of each object. |
| `replay_object_<name>_quat_error_*` | `1 − |q_sim · q_rec|` (0 = same orientation, 1 = 180°). Also split pre/post switch. |
| `replay_clipped_frames`, `replay_clip_max_rad` | With `--replay_clip_stats`: frames the clamp touched, and the largest clamp in radians. |

Metrics with no data are `NaN` and are left out of the aggregates. The usual
task metrics (`success_once`, `success_at_end`, collisions) are reported as
for any eval.

## Outputs

Everything is written under the run's output directory, as for a policy
eval:

- `eval_results.json` and `eval_episodes.json`, with the `replay_*` metrics.
- `lerobot_dataset/` with `--save_lerobot`: the replayed rollout, one MP4
  stream per camera.
- `step_metrics/` with `--track_metrics`.

`scripts/plot_diagnostics_from_eval_run.py <eval_dir>` draws the run's
control-diagnostic plots offline, against the source dataset's recorded
values.

## Limits

- `--num_envs 1` only. `ReplayPolicy` advances every env's recording on each
  step and cannot hold one env through a PD-switch settle while the others
  step. If the task package bakes several cube-scale slots,
  `reconcile_num_envs_with_task` may raise `num_envs` above 1: restrict
  `--episode-indices` to episodes of one cube scale, or use a task whose
  package has one slot.
- No `--init-after-hl-action`: replay starts every episode at frame 0.
- Small physics differences remain at PD-mode and gripper transitions, so
  object errors grow after contacts even on a good recording.

## Server-side replay (`--reset_from_dataset`)

`--reset_from_dataset <episode>/blocks` resets the robot and objects to that
recording's frame-0 state before the loop starts, for use with a separate
policy server that plays the actions back. It is unrelated to `--replay`.
