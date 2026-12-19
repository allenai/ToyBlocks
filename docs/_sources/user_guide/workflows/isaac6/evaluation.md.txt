# Evaluation

Evaluation measures a policy in closed loop in simulation, on the scenes and goals of a recorded
dataset. Each episode starts from the recorded scene of one dataset episode (robot pose, block
poses and sizes, table height, goal), and the policy has to reach the episode's goal from there.

The pipeline runs on one machine:

1. `scripts/launch_eval.py` builds the run's settings and runs
   `scripts/eval/run_eval_pipeline.sh` with them.
2. The pipeline starts the policy server on GPU 0
   (`src/toyblocks/serving/serve_maniflow_policy.py`), generates the gym task from the dataset
   (`scripts/generate_task_from_dataset.py`), and starts an episode queue that hands out the
   dataset's episodes as setups (`scripts/serve_episode_queue.py`).
3. `scripts/evaluate.py` workers, one per eval GPU, run many envs each and pull episodes from
   the queue until it is empty. On a machine with fewer GPUs than the run asks for, the workers
   share GPUs round-robin, the first one with the policy server.

Policy evals need the `maniflow` extra and the `maniflow-tb` and `molmo2` submodules
(`git submodule update --init maniflow-tb molmo2`, see [Installation](installation.md)). The
pipeline stops with an error when either submodule is missing, or when `maniflow-tb` is not at
the commit the repository pins. Replay needs neither.

## Evaluate a ManiFlow checkpoint

This evaluates a ManiFlow low-level policy with the high-level oracle, on the first 64 episodes
of a merged dataset:

```bash
python scripts/launch_eval.py --policy maniflow \
    --dataset-path data/datasets/merged/train/<dataset> \
    --model-path <run>/checkpoints/steps_100000_model.safetensors \
    --episode-indices 0-63 --queue-limit 64 --num-envs 64 \
    --action-mode absolute --expert-timeout-scale 2.0 --collision penalize \
    --save-hl-overlay-video
```

The oracle plans each episode's goal with FF and gives the policy the next high-level command
(which block to act on, and how) with its target point, so this measures the low-level policy on
its own. Results and a LeRobot recording of the rollouts go under
`runs/<task>-v0/maniflow/`. It uses one eval GPU by default; `--num-eval-gpus N` runs N
workers. Add `--dry-run` to print the pipeline invocation instead of running it, and `--wandb` to
log to Weights & Biases.

| Flag | Why |
|------|-----|
| `--control-mode arm_joint_gripper_position` | Picked automatically when unset. ToyBlocks datasets record the raw `finger_joint` target (`action.gripper_raw`); checkpoints trained on them declare it, and eval then sends it to the gripper as is. Checkpoints trained on the binary `action.gripper_position` (pi, pi05, older ManiFlow) get `arm_joint_gripper_binary`, and a replay follows its dataset. Pass the flag only to override; `evaluate.py` refuses a checkpoint whose gripper action does not match. |
| `--action-mode absolute` | The checkpoints predict absolute joint targets. Without it, the mode is read from the checkpoint config. |
| `--expert-timeout-scale 2.0` | Each episode times out at 2 × the length of its expert demonstration. |
| `--collision penalize` | A block that was not supposed to move counts as a collision and fails the episode. |
| `--reset-settle-steps` (default 100; 0 under `--replay`) | Not in the command above because it is on by default. Each env holds its reset pose for 100 unrecorded steps before the policy acts, so the blocks settle and RTX drops the previous episode's blocks (the high-level model pointed at those "ghost" blocks). Pass `0` to turn it off. |

`--stats-path`, `--config-path` and `--train-config-path` default to the files next to the
checkpoint and the `maniflow-tb` training config.

## Block assets and the camera renderer

Eval cameras use the Newton Warp rasterizer unless you pass `--camera-renderer isaac_rtx`. Warp
does not draw the alpha-tested letter decals of the `train_blocks_large` blocks, so with Warp the
eval spawns `train_blocks_large_no_transparency`: the same blocks, with the letters baked into one
opaque mesh. `get-toyblocks-assets` downloads both sets. Both spawn the same 4.2 cm collider
scaled to the recorded block size, so the physics matches data generation either way.

| Cameras | Default `--usd-library` |
|---------|-------------------------|
| Newton Warp (default) | `train_blocks_large_no_transparency` |
| `--camera-renderer isaac_rtx`, or `TOYBLOCKS_PHYSICS=physx` | `train_blocks_large` |
| Any renderer, on a rendered dataset that records glyph swaps | `train_blocks_large`: eval paints each episode's recorded letters through the decals, which the opaque set does not have |

`--usd-library` overrides the choice.

## Molmo2 high level with ManiFlow

`--policy molmo2_maniflow` (the launcher's default) serves a Molmo2 high-level model in front of
the ManiFlow policy. No Isaac 6 Molmo2 high-level checkpoint is released: this path is for your
own, trained with the code in the `molmo2` submodule. `<your molmo2 checkpoint>` below is its
path:

```bash
python scripts/launch_eval.py \
    --dataset-path data/datasets/merged/train/<dataset> \
    --model-path <run>/checkpoints/steps_100000_model.safetensors \
    --hl-model-path <your molmo2 checkpoint> \
    --episode-indices 0-63 --queue-limit 64 --num-envs 64
```

`--ll-oracle` replaces the served low-level policy with the vecgen skills (cuRobo v2), so the
run measures the high-level model on its own. The Molmo2 + ManiFlow server accepts one eval
worker, so it scales through envs, not GPUs.

## pi05 subtask policy

`--policy pi05_subtask` serves a pi05 checkpoint trained with the code in `maniflow-tb/pi05/`.
From the task prompt ("Stack D 3 S") the model predicts its next subtask ("pick at 405, 203")
and the actions for it, so it runs with no separate high-level model.

openpi needs a different `transformers` than ManiFlow, so the server runs from its own venv. Set
it up once as in `maniflow-tb/pi05/README.md` (Setup), in `maniflow-tb/pi05/.venv`, or point
`PI05_PYTHON` at another venv's `python`. Then:

```bash
python scripts/launch_eval.py --policy pi05_subtask \
    --dataset-path data/datasets/merged/train/<dataset> \
    --model-path <run>/<step> --pi05-delta \
    --episode-indices 0-24 --queue-limit 25 --num-envs 32 --num-eval-gpus 4 \
    --expert-timeout-scale 4.0 --collision penalize --success-skip-gripper-open \
    --replay-gripper-close-target 0.9 --camera-renderer isaac_rtx --save-hl-overlay-video
```

`--model-path` is the checkpoint's step directory (`model.safetensors` and `assets/`, which holds
the norm stats under `assets/toyblocks_stack3/`; a checkpoint trained before the ToyBlocks rename
has them under `assets/blocksuite_stack3/`, so copy that folder to the new name). Leave `--control-mode` unset: pi05 is trained on
the binary `action.gripper_position`, and `evaluate.py` picks `arm_joint_gripper_binary` for it.
The HL overlay video shows the predicted subtask and its point.

| Flag | What it does |
|------|--------------|
| `--pi05-delta` | The checkpoint was trained with `--use-delta-joint-actions`; the server adds the joint state back to the predicted deltas. |
| `--pi05-chunk N` | The checkpoint's training `--action-horizon` (the server's default is 50). `--action-horizon` (default 25) is how many steps of each chunk run. |
| `--pi05-oracle-subtask` | Sends the high-level oracle's command to the model as its subtask instead of letting it predict one, to score the low-level skills on their own. |
| `--pi05-action-only` | For a checkpoint trained with `--action-only`, which has no subtask head. |
| `--success-skip-gripper-open` | Goal success skips the gripper-open check while the current command is a flip, because pi05 does not reopen the gripper after a flip. After a place or a rotate the policy must open the gripper itself. |
| `--goal-ori-yaw-tol-deg` | Yaw tolerance (degrees) of the goal's `ori_of` atoms (default 40). Use the same value for every policy you compare. |

## Replay a dataset

Replaying the recorded actions open loop checks a dataset and the eval scene together, without
a policy. One command replays every episode of a dataset:

```bash
python scripts/launch_eval.py --replay --dataset-path <record dir>/blocks_success \
    --task-name my_replay
```

Replay runs one env, and each env of an eval task has one block size, so a dataset with several
block sizes (8 scene profiles by default) is replayed one size at a time: each size gets its own
task (`my_replay_s<k>`) and run, and the runs are merged into
`runs/my_replay-v0/replay/evals/problem_000000/<time>_replay_all`. The last line reports
`===> replay: <succeeded>/<episodes> episodes succeeded at the end over <N> cube-scale group(s)`.

By hand, for episodes that all have one block size, generate the task from those episodes, start
the episode queue, and run `evaluate.py --replay`:

```bash
DS=<record dir>/blocks_success
# replay runs one env, so a task package holds one cube scale: take one group of episodes
IDX=$(python scripts/eval/episode_groups.py --dataset-path $DS | head -1)
N=$(echo $IDX | tr , '\n' | wc -l)

python scripts/generate_task_from_dataset.py --dataset-path $DS \
    --domain-path src/toyblocks/tamp/blocks --output-dir src/toyblocks/tasks/autogen \
    --task-name my_replay --episode-indices $IDX --headless

python scripts/serve_episode_queue.py --dataset-path $DS --episode-indices $IDX \
    --limit $N --port 8001 &

python scripts/evaluate.py --task my_replay-v0 --seed 1 --replay \
    --queue_url http://localhost:8001/next --dataset_path $DS --output_dir runs/my_replay \
    --env-cfg.episode-length-s 200 --expert_timeout_scale 2.0 --env-cfg.num-rerenders-on-reset 4 \
    --obs_mode rgb+state --num_envs 1 --track_metrics --save_lerobot --headless --device cuda:0
```

`generate_task_from_dataset.py` picks the block assets for the camera renderer (see
[Block assets and the camera renderer](#block-assets-and-the-camera-renderer)):
`train_blocks_large_no_transparency` for the Newton Warp rasterizer that `evaluate.py` uses by
default (Warp does not draw `train_blocks_large`'s decals), and `train_blocks_large` when
`TOYBLOCKS_CAMERA_RENDERER=isaac_rtx` is set or the dataset records glyph swaps. Pass
`--usd-library` to choose. If you give `evaluate.py` `--env-cfg.camera-renderer isaac_rtx`,
export `TOYBLOCKS_CAMERA_RENDERER=isaac_rtx` before generating the task as well.

`episode_groups.py` prints one line of episode indices per cube scale. Replay each line with its
own `--task-name` to cover the whole dataset (the one-command form above does this for you). The
control mode follows the dataset (the raw gripper target when it records `action.gripper_raw`).
The `success_at_end` line in the log is the replay success rate. `docs/replay.md` in the
repository describes the replay metrics and limits.

## Isaac 6 flags of `evaluate.py`

These flags are opt-in. `launch_eval.py` does not forward them, so use them when you run
`evaluate.py` yourself:

| Flag | Default | What it does |
|------|---------|--------------|
| `--max_j7_step RAD` | `0` (off) | Caps each control step's change of the commanded joint-7 (wrist roll) target, for absolute joint control. On Newton, a joint-7 jump of 0.15 rad or more in one step can throw a held block; 0.1 rad or less holds. Demonstrations step less than 0.05 rad per frame. |
| `--j7_armature KGM2` | `0` (the robot's own, as in data generation) | Newton: writes this armature (kg m²) to the wrist-roll joint (`panda_joint7`) of every env. With armature 0, a large joint-7 target jump snaps the wrist within one substep and throws the held block; 0.02 to 0.1 held it in a scripted test without changing 25 Hz tracking. |

`TOYBLOCKS_PHYSICS=physx` switches the eval env to PhysX, as in data generation (see
[Physics backends](index.md#physics-backends)).

## More reference

These pages in the repository's `docs/` directory cover the eval internals:

- `docs/eval_pipeline.md`: every `launch_eval.py` flag, run profiles, the episode queue,
  dataset requirements and scene provenance, rendered datasets, HL latency, and outputs.
- `docs/evaluation.md`: `evaluate.py`'s action sources, flags, observation transforms, a new
  policy server, and outputs.
- `docs/metrics.md`: the metrics `evaluate.py` records and how to add one.
- `docs/replay.md`: dataset replay in detail.
- `docs/lerobot_recording.md`: the LeRobot recorder that datagen and eval share.
- `docs/tamper.md`: capturing the states a policy fails in and planning recovery
  demonstrations from them.
