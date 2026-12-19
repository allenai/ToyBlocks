<p align="center">
  <img src="ToyBlocksLogo_new.svg" alt="ToyBlocks" width="720">
</p>

# ToyBlocks

<h3 align="center">
  <a href="https://allenai.github.io/ToyBlocks">Website</a> &nbsp;|&nbsp;
  <a href="https://allenai.org/blog/toyblocks">Blog post</a> &nbsp;|&nbsp;
  <a href="https://allenai.github.io/ToyBlocks/docs/user_guide/index.html">Docs</a> &nbsp;|&nbsp;
  <a href="https://console.cloud.google.com/storage/browser/toyblocks-data">Data</a> &nbsp;|&nbsp;
  <a href="https://huggingface.co/collections/allenai/toyblocks">Models</a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/pdf/2612.27334v1">Tech report</a>
</h3>

This repo contains ToyBlocks: an open simulation framework based on IsaacSim/IsaacLab, built around
a robot arm manipulating blocks on a tabletop. The setting is deliberately simple, but the robot
must still reason about how the blocks interact and how to arrange them while pushing, flipping,
and stacking.

ToyBlocks automatically and scalably generates demonstration data for policy training, without requiring
time-consuming and expensive teleoperation. Researchers can easily vary these training experiences.
For example, a team could generate more pushing or flipping demonstrations, then evaluate performance
on tasks kept out of training.

The generated datasets are recorded in the LeRobot format and can be used directly to train VLAs
or other policies. ToyBlocks ships with training infrastructure for [ManiFlow](https://maniflow-policy.github.io/), a low-level visuomotor
policy conditioned on language and on a target heatmap, and serves it either on its own or under a
high-level policy (such as [Molmo2](https://allenai.org/blog/molmo2), Astra, Claude) that decides what to do next.

Policies are evaluated in closed loop in simulation, either on freshly generated unseen scenes
and tasks or on the exact initial states of episodes recorded in a dataset. Evaluation is GPU-parallel.
Because every task's goal is expressed in PDDL, ToyBlocks automatically measures success and partial progress,
with no task-specific metric code. Either level of a hierarchical policy can be replaced by an oracle
to isolate where failures come from, and the states where a policy failed can be sent back to data generation
to plan new expert demonstrations and recoveries from them.

The overall goal of ToyBlocks is to provide a controlled world for robot learning and evaluation.
By providing full control over the data generation process, ToyBlocks provides tools for researchers
to trace the outcomes of trained policies back to the training data.

This release runs on Isaac Sim 6.1 / Isaac Lab 3.0 with Newton physics. All docs, including
example commands and workflow details, are in [`docs/source`](docs/source/user_guide/index.md)
and published at https://allenai.github.io/ToyBlocks/docs/.

## Quick start

This guide takes you from a fresh checkout to a small recorded dataset and an evaluation run on
it. Each step is the smallest useful version of a full workflow; the linked docs cover the
full-scale versions.

**Before you begin**, make sure your machine has an NVIDIA GPU with a driver that supports CUDA 13
(580.65 or newer) and [`uv`](https://docs.astral.sh/uv/getting-started/installation/) installed.

### Step 1: Install

Install data generation (`vecgen`), the policy servers (`maniflow`) and Isaac Sim into one
environment, and download the ToyBlocks assets. Isaac Lab 3.0 installs editable from the
`IsaacLab` submodule. For more options, see
[Installation](docs/source/user_guide/workflows/isaac6/installation.md).

```bash
git clone https://github.com/allenai/toyblocks && cd toyblocks
git submodule update --init curobo IsaacLab maniflow-tb molmo2
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -e ".[dev,isaac,vecgen,maniflow]"
export OMNI_KIT_ACCEPT_EULA=YES
get-toyblocks-assets --asset-manifest asset_manifest.json
```

### Step 2: Generate data

`scripts/datagen/run_datagen_pipeline.py` runs task generation, env generation, vecgen
execution, merge and annotation on this machine. The command below creates one problem in which
the robot flips one block of a four-block scene, records eight episodes of it with the scene
cameras, and merges the successful ones into `data/datasets/merged/train/quickstart_flip`.
Block sizes (3-5 cm) and the table height (±5 cm) are randomized per scene profile.

```bash
python scripts/datagen/run_datagen_pipeline.py --experiment-id quickstart_flip \
    --task-gen-script "scripts/task_gen/flip_scene.py --num-targets 1 1 --num-blocks 4 4" \
    --task-gen-count 1 --vecgen-problems-per-env 1 \
    --env-per-problem 8 --num-envs 8 --exec-num-envs 8 \
    --vecgen-record-videos
```

Run it once per experiment id: running it again with the same `--experiment-id` adds another
copy of the problem to the same dataset. To start over, delete
`data/datasets/unmerged/quickstart_flip` and `data/datasets/merged/train/quickstart_flip` first.

Without `--vecgen-record-videos` the run records state only (robot, objects, actions, symbolic
state), which is faster; cameras are then added by rendering the recorded episodes, see
[the datagen pipeline and rendering](docs/source/user_guide/workflows/isaac6/data_generation.md#the-datagen-pipeline-and-rendering).
With no options besides `--experiment-id`, the pipeline runs the full long-horizon stack-3
recipe (1000 problems × 32 episodes) on every visible GPU. See
[Data generation](docs/source/user_guide/workflows/isaac6/data_generation.md).

### Step 3: Evaluate

Replay the recorded actions open loop in the eval scene. This checks the dataset and the
evaluation pipeline together, without a policy:

```bash
python scripts/launch_eval.py --replay \
    --dataset-path data/datasets/merged/train/quickstart_flip
```

Replay runs one block size at a time, so the episodes of each size get their own run (up to
eight here, one per scene profile, each starting its own Isaac process); the 8 quickstart
episodes take about 5 minutes. The last line reports
`===> replay: <succeeded>/<episodes> episodes succeeded at the end over <N> cube-scale group(s);
merged run <dir>`. For a dataset with a single block size there is one run and no such line: read
the `success_at_end` row of its `Evaluation complete` table instead. To evaluate a ManiFlow
checkpoint trained with `maniflow-tb` on ToyBlocks data, with the high-level oracle choosing which
block to act on:

```bash
python scripts/launch_eval.py --policy maniflow \
    --dataset-path data/datasets/merged/train/quickstart_flip \
    --model-path <run>/checkpoints/steps_N_model.safetensors \
    --expert-timeout-scale 2.0 --action-mode absolute --collision penalize \
    --save-hl-overlay-video
```

`--expert-timeout-scale 2.0` gives each episode twice its expert's duration instead of the fixed
30 s, which cuts off longer tasks. As an example result, not a benchmark: an Isaac 6 raw-gripper
ManiFlow checkpoint run this way on a small 8-episode stack-three dataset succeeded on 2 of the 8
episodes (`success_at_end` 0.25).

The policy server and the episode queue listen on `POLICY_PORT` (default 8000) and `QUEUE_PORT`
(default 8001). If something else already uses them, the eval stops at once; pick free ports with
`POLICY_PORT=8100 QUEUE_PORT=8101 python scripts/launch_eval.py ...`.

See [Evaluation](docs/source/user_guide/workflows/isaac6/evaluation.md) for the Molmo2
high-level model, the oracles and the eval flags.

## Documentation

- [ToyBlocks on Isaac Sim 6](docs/source/user_guide/workflows/isaac6/index.md): versions,
  physics backends, measured results, known issues
- [Installation](docs/source/user_guide/workflows/isaac6/installation.md): setup, install
  extras, Docker image, building the docs
- [Data generation](docs/source/user_guide/workflows/isaac6/data_generation.md): vecgen runs,
  RL skills, fast motion, the datagen pipeline
- [Play data](docs/source/user_guide/workflows/isaac6/play_data.md): chained single-goal
  episodes with `run_playdata_pipeline.py`, and the
  [DFA goal strategies](src/toyblocks/playdata/dfa/AUTHORING.md)
- [Evaluation](docs/source/user_guide/workflows/isaac6/evaluation.md): `launch_eval.py`,
  dataset replay, Isaac 6 eval flags
- [Reinforcement learning](docs/source/user_guide/workflows/reinforcement_learning.md): SAC
  training and evaluation of the flip, rotate, push and align skills
- [Sim2real](src/toyblocks/serving/sim2real/README.md): running ManiFlow and Molmo2 checkpoints
  on a real FR3
- Reference pages in [`docs/`](docs): [`launch_eval.py`](docs/eval_pipeline.md),
  [`evaluate.py`](docs/evaluation.md),
  [metrics](docs/metrics.md), [replay](docs/replay.md),
  [LeRobot recording](docs/lerobot_recording.md), [TAMPER](docs/tamper.md)

On Isaac Sim 5.1, use tag [`isaac5.1`](https://github.com/allenai/ToyBlocks/tree/isaac5.1); its docs
are at https://allenai.github.io/ToyBlocks/isaac5.1/docs/. The `agentic_robotics` submodule is pinned
to its Isaac Sim 5.1 version and runs with that tag until it moves to Isaac 6.

## Code organization

The Python package is `toyblocks` (gym ids such as `ToyBlocks-Flip-v0`). All source code is in
`src/toyblocks/` (see the [User Guide](docs/source/user_guide/index.md#code-organization) for the
full list):

- `src/toyblocks/tasks`: hand-written tasks and the base env for generated task packages
- `src/toyblocks/tamp/blocks`: the blocks domain (PDDL domain and problems, env-package
  templates, RL skill checkpoints)
- `src/toyblocks/vecgen`: the data generation engine (FF planning, batched skills, cuRobo
  planner pool, LeRobot recording)
- `src/toyblocks/eval`: the evaluation loop, oracles and replay
- `src/toyblocks/serving`: policy serving (`BasePolicy`, `PolicyServer`, WebSocket client,
  observation transforms) and sim2real
- `src/toyblocks/rl`: SAC agents and environments for the RL skills
- `src/toyblocks/robots`, `src/toyblocks/scenes`: robot and scene configurations

The ManiFlow and Molmo2 policy code is in the `maniflow-tb/` and `molmo2/` submodules.

## License

ToyBlocks is licensed under the [Apache License 2.0](LICENSE).
The `curobo`, `IsaacLab`, `maniflow-tb` and `molmo2` submodules and the downloaded assets (e.g. the HDRI pools) are
distributed under their own licenses.

Third-party code: `src/toyblocks/vecgen/symbolic/ff_planner/` is the FF planner v2.3 (Joerg Hoffmann, University of
Freiburg), licensed under the GNU GPL, version 2 or later (see its [COPYING](src/toyblocks/vecgen/symbolic/ff_planner/COPYING));
ToyBlocks runs it as a separate program. The rest of this repository is licensed under Apache-2.0.
