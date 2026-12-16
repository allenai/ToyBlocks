# ToyBlocks on Isaac Sim 6

ToyBlocks runs on **Isaac Sim 6.1 / Isaac Lab 3.0**, with **Newton** as the default physics
engine. This section covers installation, data generation with the vecgen engine (FF planning,
cuRobo v2 motion planning and the RL flip, rotate, push and align skills), and evaluation of
ManiFlow and Molmo2 policies with the queue-driven eval pipeline. Everything runs on one
machine, from a single-GPU workstation to a multi-GPU node.

On Isaac Sim 5.1, use tag `isaac5.1`; its docs are at
<https://allenai.github.io/ToyBlocks/isaac5.1/docs/>. The `agentic_robotics` submodule is pinned
to its Isaac Sim 5.1 version and runs with that tag until it moves to Isaac 6.

## Versions

| Component | Version |
|-----------|---------|
| Python | 3.12 |
| Isaac Sim | 6.1 (`isaacsim` from `pypi.nvidia.com`) |
| Isaac Lab | 3.0.0 (`namanpshah/IsaacLab` @ `edd34487`, tag `toyblocks-isaac6-v1`, the `IsaacLab` submodule, editable) |
| Physics | Newton 1.6 (default), PhysX with `TOYBLOCKS_PHYSICS=physx` |
| torch | 2.15 (PyPI, CUDA 13.2; NVIDIA driver 580.65+) |
| cuRobo | v2, from the `curobo` submodule |
| ManiFlow | the `maniflow-tb` submodule (installs the `hvla` package) |
| Molmo2 | the `molmo2` submodule (installs `ai2-molmo2`) |
| Data generation | vecgen (`scripts/vecgen/run.py`) |

## What to know about Isaac 6

- **Newton physics by default.** Every env, in data generation and in evaluation, is built
  on Newton unless `TOYBLOCKS_PHYSICS=physx` is set (see [Physics backends](#physics-backends)).
  The robot is `fr3_softer` with a Newton robot USD
  (`src/toyblocks/robots/usd/fr3_model_full_robotiq_2f85_newton.usda`), which gives
  `panda_link7` the FR3 inertia. The inertia in the original asset is about 10⁴ times too small, and
  on Newton a block held in the gripper would slip out of the pads during wrist moves.
- **RL skills.** By default, vecgen runs flips and rotates with SAC policies instead of the
  scripted skills (`--rl-skills flip,rotate`; `push_align` adds the push and align policies).
  The checkpoints are checked in at `src/toyblocks/tamp/blocks/checkpoints/` and need no
  download. The policy takes over while the arm is still moving, 12 to 20 ticks before the
  approach ends (the *moving handoff*, `--rl-handoff-ticks 12 20`). See
  [Reinforcement Learning](../reinforcement_learning.md) for how they are trained.
- **Fast motion.** By default (`--motion b1`) vecgen plans free-space moves near the FR3 joint
  limits. This gives about 1.6× fewer frames per episode than the conservative timing
  (`--motion stock`) at the same success rate (see
  [Fast motion](data_generation.md#fast-motion-b1)).
- **Raw gripper actions.** The recorder reads the gripper from `finger_joint` by name, and
  datasets record the raw `finger_joint` target (`action.gripper_raw`). Policies trained on them
  send that raw target, which is what eval's default `--control-mode arm_joint_gripper_position`
  expects.
- **Quaternions.** Isaac Lab 3 returns quaternions as xyzw. The recorder and the eval code
  convert them to wxyz where they read them, so datasets store wxyz.

## Physics backends

| `TOYBLOCKS_PHYSICS` | What you get |
|----------------------|--------------|
| `newton` (default) | Newton solver, Newton robot USD (FR3 link-7 inertia), Newton gripper tuning |
| `physx` | Isaac Lab 3's PhysX backend, the Isaac Lab 2 robot USD and RTX cameras |

Set it in the shell before `scripts/vecgen/run.py` or an eval command (env generation with
`generate_task_from_pddl.py` or `make_superset_env.py` always samples reset states on Newton):

```bash
export TOYBLOCKS_PHYSICS=physx
```

The value is read when the process starts. With `physx`, vecgen and eval print a `[physics]
TOYBLOCKS_PHYSICS=physx: ...` line when they build the env. Newton runs print none.

## Measured results

These Newton runs use the RI stack-3 recipe (`stack_three.py --train`, seed 6303) as of
Nov 2026: a fixed robot start, 10 cm flip clearance and no reset-state redraws, which are not
the current defaults:

| Run | Setting | Result |
|-----|---------|--------|
| Datagen, 1000 problems × 32 episodes, 50 H100 jobs | stock speed | 31,313 / 32,000 succeeded (97.9%), 54 GPU-h, 75 GB raw |
| Datagen, 1000 problems × 32 episodes, 50 H100 jobs | fast motion (b1) | 31,394 / 32,000 succeeded (98.1%), 47 GPU-h, 47 GB raw |
| Open-loop replay of 61–63 datagen episodes | stock speed | 87% |
| Open-loop replay of 61–63 datagen episodes | fast motion (b1) | 92% |

Replay failures are blocks that drift or end at the wrong orientation after flips and rotates,
not blocks dropped from the gripper.

## Known issues

- **Fast wrist moves can open the gripper on Newton.** A large step in the commanded joint-7
  target can back-drive the Robotiq linkage open and drop the block. In data generation,
  `--carry-j7-max-vel` / `--carry-j7-max-accel` cap the wrist while carrying a block. In
  evaluation, `evaluate.py --max_j7_step` caps each step's change of the joint-7 target. Both are
  opt-in.
- **The RL rotate retract can fail.** Then the next plan reports
  `INVALID_START_STATE_WORLD_COLLISION`. The episode retries or re-plans, and it counts as a
  failure only if those also fail.

```{toctree}
:maxdepth: 1

installation
data_generation
play_data
evaluation
```
