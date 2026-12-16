# Evaluation — `scripts/evaluate.py`

Reference for the unified evaluation entry point. Covers all action sources,
common flags, observation transforms, and outputs. For deeper dives into
specific topics:

- Replay: [docs/replay.md](replay.md)
- Metrics: [docs/metrics.md](metrics.md)
- LeRobot dataset recording (the recorder datagen and eval share): [LeRobot dataset recording](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/datagen/dataset_fields.html)
- The queue-driven pipeline: [Eval pipeline reference](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/evals/launch_eval.html) (`launch_eval.py` reference) and [Evaluation](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/isaac6/evaluation.html) in the user guide

## Action sources

`scripts/evaluate.py` selects an action source from CLI flags. Exactly one of
the following five paths runs per invocation:

| Source | Selecting flag(s) | Where it runs |
|---|---|---|
| Remote policy server | `--policy_host` (+ `--policy_port`, default `8000`) | WebSocket round-trip per step (or per chunk if `--action_horizon > 0`) |
| Local checkpoint | `--checkpoint /path/to/model.pt` | In-process MLP / `BigMLP` / attention agent (`--agent_type`) |
| Random | `--random_actions` | `Uniform[-1, 1]` over the env action space |
| Zero | (none of the above) | Zero-action sanity check |
| Dataset replay | `--replay` (+ `--queue_url`, `--dataset_path`) | Replays each queue episode's recorded actions through `env.step()` |

The remote-policy path supports batched parallel envs via `--num_envs`
(replay needs `--num_envs 1`); the random / zero paths follow the env's action-space shape;
the local-checkpoint path requires `--obs_mode state`.

`--checkpoint`, `--policy_host`, `--random_actions`, and `--replay` are
mutually exclusive — passing more than one raises a `ValueError` at startup.

## Common flags

| Flag | Default | Description |
|---|---|---|
| `--task` | `ToyBlocks-Lift-v0` | Gymnasium task id (any registered ToyBlocks task). |
| `--num_envs` | `4` | Parallel envs to spawn. |
| `--num_eval_steps` | `200` | Hard cap on total env steps; whichever ends first wins against `--num_episodes`. |
| `--num_episodes` | `None` | Stop after this many episodes complete across all envs. Optional. |
| `--seed` | `None` | Random seed for `random` / `numpy` / `torch`; no fixed seed when unset. |
| `--obs_mode` | `state` | `state`, `rgb`, or `rgb+state`. `rgb*` modes auto-set `--enable_cameras`. |
| `--control_mode` | `None` | Unset: picked from the served checkpoint's gripper action or the replayed dataset, else the env default. Pass one to override (e.g. `arm_joint_gripper_binary`). |
| `--device` | `cuda:0` | Torch device for the action tensor. |
| `--output_dir` | `runs/<run_name>` | Where outputs land (videos, metrics, JSON). Auto-named if omitted. |
| `--track_metrics` | `True` | Joint + EE metrics (no extra GPU cost). See [docs/metrics.md](metrics.md). |
| `--save_step_metrics` | `False` | Also write every control step's tracked stats to per-episode CSVs. |
| `--track_collisions` | `False` | Add a `ContactSensor`. Pair with `--collision_filter_prim_paths` / `--collision_filter_body_names` for per-pair forces. Significant VRAM cost. |
| `--save_rendering_video` | `False` | MP4 from `env.render()` (or first available camera fallback). |
| `--video_env_ids` | `(0,)` | Which sub-envs to record. |
| `--save_trajectory` | `False` | HDF5 trajectory dump via `RecordEpisode`. |
| `--save_lerobot` | `False` | LeRobot-format dataset (richer scene + raw actions). See [LeRobot dataset recording](https://allenai.github.io/ToyBlocks/docs/user_guide/workflows/datagen/dataset_fields.html) for the writers and `--num_shards`. |
| `--enable_viewer` | `False` | Launch the viser-based 3D viewer (keeps the script alive after the loop ends). |

## Action source: remote policy server

The primary workflow for evaluating VLA / diffusion / flow policies. The
model is served over WebSocket in a separate process; `evaluate.py` is the
client.

### Flags

| Flag | Default | Description |
|---|---|---|
| `--policy_host` | `None` | Host of the policy WebSocket server. |
| `--policy_port` | `8000` | Port of the WebSocket server. |
| `--action_key` | `actions` | Key in the server response dict that holds the action ndarray. |
| `--unbatched` | `False` | Call `infer` once per env, for servers that add their own batch dimension. When unset, send one batched `infer` per step with a leading `num_envs` axis. |
| `--obs_transform` | `none` | Registered transform name: `none`, `maniflow`, or `maniflow_blocks_table`. |
| `--action_horizon` | `0` | Action chunk horizon. `> 0` triggers `ActionChunkBroker` (or `PerEnvActionChunkBroker` with `--unbatched`). |
| `--sync_action_chunks` | `False` | Batched chunked evals: one shared chunk boundary for all envs, so the server is queried once per horizon. The pipeline always sets it. |
| `--use_oracle` | `False` | Drive `task_name` and `target_heatmap` from the client-side symbolic oracle instead of a learned high-level model. Needs `--policy_host`, a ManiFlow transform and a PDDL problem per episode (from the queue, or `--pddl_problem_file`). |

### Running against a ManiFlow server by hand

Running the server and the eval worker in two terminals is the easiest way to debug either
side with breakpoints. `launch_eval.py` runs the same steps for you (see the user
guide's Evaluation page).

**1. Start a policy server** (terminal 1),
[`serve_maniflow_policy`](https://github.com/allenai/toyblocks/blob/main/src/toyblocks/serving/serve_maniflow_policy.py).
`--hl oracle` serves the ManiFlow LL alone (the client supplies the high-level commands);
`--hl model` serves Molmo2 + ManiFlow:

```bash
# ManiFlow, with the high-level oracle on the client
python -m toyblocks.serving.serve_maniflow_policy --port 8000 --hl oracle \
    --checkpoint <run>/checkpoints/steps_100000_model.safetensors \
    --config <run>/config.yaml \
    --train_config maniflow-tb/examples/Franka/train_maniflow_multimodal.yaml

# Molmo2 high level + ManiFlow low level
python -m toyblocks.serving.serve_maniflow_policy --port 8000 --hl model \
    --checkpoint <run>/checkpoints/steps_100000_model.safetensors \
    --hl_checkpoint <molmo2 checkpoint> \
    --config <run>/config.yaml \
    --train_config maniflow-tb/examples/Franka/train_maniflow_multimodal.yaml
```

**2. Run the eval worker** (terminal 2). Per-episode setups and prompts come from the
episode queue (`--queue_url`, started with
`python scripts/serve_episode_queue.py --dataset-path <root> --port 8001`) and the dataset
(`--dataset_path`). Generate the task first with `scripts/generate_task_from_dataset.py`
(see [docs/replay.md](replay.md#run-it-by-hand)):

```bash
python scripts/evaluate.py \
    --task <task-slug>-v0 \
    --policy_host localhost --policy_port 8000 \
    --queue_url http://localhost:8001/next --dataset_path <root> \
    --obs_mode rgb+state --obs_transform maniflow_blocks_table \
    --action_horizon 25 --sync_action_chunks --num_envs 2 \
    --use_oracle --save_lerobot --headless
```

Drop `--use_oracle` against the `--hl model` server; `launch_eval.py` passes
`--hl_from_model` there instead.

`scripts/eval/serve_local_server.sh` (terminal 1) and `scripts/eval/serve_local_client.sh`
(terminal 2) wrap these steps with `launch_eval.py`'s ManiFlow and Molmo2 inputs, in the
foreground, so a `breakpoint()` in the server, the eval client or an obs transform is hit
interactively. Their settings live in `scripts/eval/_common.sh`; override any variable inline.
Before it starts, the server script stops a process of yours still listening on `POLICY_PORT`
(default 8000) from a previous run, and nothing else; a server of someone else's on that port
makes it fail, so pick another `POLICY_PORT` (and pass the same one to the client):

```bash
# Terminal 1: policy server (POLICY_NAME=maniflow serves --hl oracle)
MODEL_PATH=<run>/checkpoints/steps_100000_model.safetensors HL_MODEL_PATH=<molmo2 checkpoint> \
    bash scripts/eval/serve_local_server.sh

# Terminal 2: task generation + episode queue + evaluate.py
DATASET_PATH=<root> EPISODE_INDICES=0,3 bash scripts/eval/serve_local_client.sh
```

A policy that returns 9-dim actions (7 arm joints, gripper, `pd_mode`) switches the
controller gains through its trailing `pd_mode` channel; no flag is needed. The channel
drives the same PD-mode controller as replay, and is stripped before `env.step`. Depth
images are added to the observations automatically when the served checkpoint expects
them.


### Observation transforms

Registered in `src/toyblocks/serving/obs_transforms/__init__.py`:

| Name | Class | Use for |
|---|---|---|
| `maniflow` | `ManiflowObsTransform` | ManiFlow Franka policy. Forwards raw `agent_pos`; postprocesses 9-D actions. |
| `maniflow_blocks_table` | `ManiflowBlocksTableObsTransform` | Same as `maniflow` but maps the blocks-table preset's camera names (`front_camera`, `gripper_camera`) onto the policy's expected `front_rgb` / `gripper_rgb`. |

The `agent_pos` width is the served checkpoint's, not a flag: the server
advertises `state_dim` in its metadata and the client configures the state blocks
from `STATE_DIM_LAYOUTS` (`obs_transforms/maniflow.py`) — 8 (7 arm + 1 gripper),
9 (+ `pd_mode`), or 19 (+ 7 joint velocities and 3 EE xyz). Absent metadata
defaults to 19; a width outside those three raises rather than assembling a state
the checkpoint was not trained on.

Each transform maps the ToyBlocks observation dict to the keys the policy
expects. To add a new one: subclass `BaseObsTransform`, override
`transform`, and register it in `_lazy_registry`. Transforms can also override
`action_postprocess` (called by `ObsTransformPolicy`) to rewrite the response
before the action chunk broker — e.g. ManiFlow uses this to slice/forward the
`pd_mode` channel.

### Setting up a new policy server

Subclass `BasePolicy` in your model package:

```python
from toyblocks.serving import BasePolicy

class MyPolicy(BasePolicy):
    def __init__(self):
        self.model = load_my_model()

    def infer(self, obs: dict) -> dict:
        action = self.model.predict(obs)
        return {"actions": action}  # np.ndarray, shape (action_dim,) or (T, action_dim)
```

Serve with `toyblocks.serving.PolicyServer` directly, or use
`scripts/serve_policy.py --policy_cls my_package.MyPolicy`. Any extra ndarray
keys returned alongside `"actions"` are surfaced to the eval loop on
`PolicyClientAdapter.last_aux` after each `act()` call.

## Action source: local checkpoint

```bash
python scripts/evaluate.py \
    --task ToyBlocks-Lift-v0 \
    --checkpoint runs/my_exp/model.pt \
    --num_episodes 10 \
    --track_metrics
```

Loads a state-dict for the agent class chosen by `--agent_type` (`mlp` /
`big_mlp` / `attention`) and runs deterministic inference. State-only
observations only (`--obs_mode state`).

## Action source: random / zero

```bash
python scripts/evaluate.py --task ToyBlocks-Lift-v0 \
    --random_actions --num_envs 4 --num_eval_steps 200
```

`--random_actions` samples uniformly from `[-1, 1]` over the env action space.
With no policy / checkpoint / random flag, every step receives a zero action.
Both are sanity-check paths: handy for confirming a task spawns correctly and
the recording / metrics machinery works end-to-end before plugging in a
policy.

## Action source: dataset replay

`--replay` plays each queue episode's recorded actions back through the eval
loop instead of querying a policy, and reports per-episode divergence from
the recording as `replay_*` metrics. It needs `--queue_url`, `--dataset_path`
and `--num_envs 1`, and forces `--episode_end horizon`. `launch_eval.py --replay`
replays a whole dataset. See [docs/replay.md](replay.md) for the full guide.

| Flag | Description |
|---|---|
| `--replay` | Use the recorded actions as the action source. |
| `--delta_actions` | Replay `action[:7]` as deltas from the current sim joint state. |
| `--replay_clip_stats` | Clamp replayed arm targets to a `stats.json`'s `action.joint_target` q01/q99 band. |
| `--reset_from_dataset` | Unrelated to `--replay`: reset robot and objects to a recorded `blocks/` episode's frame 0 before the loop, for a separate replay policy server. |

## Outputs

Everything is written under `--output_dir` (defaulting to
`runs/<auto-generated-name>`):

| Path | When written | Source |
|---|---|---|
| `eval_results.json` | Every run | `_save_results` — args + per-episode lists + aggregated metrics. |
| `step_metrics/env{idx}_episode_NNNN.csv` | `--save_step_metrics` | Per-step CSV. See [docs/metrics.md](metrics.md). |
| `env_rendering_videos/...` | `--save_rendering_video` | `env.render()` MP4. |
| `*.h5` | `--save_trajectory` | `RecordEpisode` HDF5 dumps. |
| LeRobot dataset | `--save_lerobot` | Full rollout incl. raw policy actions. Name from `--lerobot_dataset_name` or run name. |

Aggregated results are also pretty-printed at the end of every run:

```text
============================================================
  Evaluation complete  |  episodes: 50  |  time: 312.4s
============================================================
metric                     mean       std       min       max    count
------------------------------------------------------------
return                   0.7854    0.4108    0.0000    1.0000       50
success_once             0.7800    0.4143    0.0000    1.0000       50
...
```
