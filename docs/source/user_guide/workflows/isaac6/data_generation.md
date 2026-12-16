# Data Generation (Isaac 6)

Data generation uses the vecgen engine. An FF planner plans each environment, the skills run
batched on a pool of cuRobo v2 solvers, every skill's effects are checked against the
simulation, and episodes are recorded in LeRobot v3 format. This page covers:

- [running vecgen by hand](#a-run-on-one-gpu) (the tested path)
- [the RL flip and rotate skills](#rl-flip-and-rotate-skills)
- [the fast-motion flags](#fast-motion-b1)
- [the datagen pipeline and its render stage](#the-datagen-pipeline-and-rendering)
- [play data](#play-data)

Recording is state only (robot, objects, actions, symbolic state). Cameras are added later by
the render stage, or during the run with `--record-videos --enable_cameras`.

## A run on one GPU

Data generation has three steps:

1. **Write PDDL problems** with a task generator.
2. **Build one env package for a group of problems** with `make_superset_env.py`. The package
   spawns the union of their blocks and samples reset states for each problem.
3. **Run vecgen on the package.** It streams episodes over all the problems in one Isaac
   process.

The defaults of these scripts are the settings of the Dec 2026 long-horizon datasets (RI
stack-3 problems): block size 3-5 cm, table height ±5 cm, a random robot start (position, any
yaw, tilt up to 0.5 rad), the RL flip and rotate skills and the b1 motion profile. Scaled down
to 2 problems:

```bash
R=outputs/ri_small; mkdir -p $R/all_tasks $R/tasks $R/envs
EXCL=push_to_right,push_next_to,move_to_side,move_to_center,push_align_front,push_align_back,push_align_left,push_align_right

# 1. RI stack-3 training problems (seed 6303); file names carry the block count, so the sort
#    picks two 10-block scenes
python scripts/task_gen/stack_three.py --train --count 1000 --out-dir $R/all_tasks --seed 6303
ls $R/all_tasks/*.pddl | sort | head -2 | xargs -I{} cp {} $R/tasks/

# 2. one multi-problem env package: 32 reset states per problem, 8 scene profiles; reset
#    states FF cannot solve without the pushes are redrawn
python scripts/vecgen/make_superset_env.py --pddls $R/tasks/*.pddl --out-dir $R/envs \
    --name ri_small --num-envs 16 --seed 6303 --require-plan-without $EXCL --headless

# 3. vecgen: every reset state once, 64 episodes
python -u scripts/vecgen/run.py --env-path $R/envs/ri_small --exclude-actions $EXCL \
    --num-envs 32 --episodes 64 --reset-states-once --seed 6303 \
    --record $R/data --mark-complete --headless
```

The Nov 2026 RI runs behind the results in [Isaac 6](index.md) used a fixed robot start, 10 cm
flip clearance, no reset-state redraws, and excluded only the two push actions: in step 2 replace
`--require-plan-without $EXCL` with `--fixed-robot-init`, and in step 3 replace
`--exclude-actions $EXCL` with `--exclude-actions push_to_right,push_next_to --flip-clearance 0.10`.
Add `--motion stock` for the stock-speed run, or `--carry-j7-max-vel 1.0 --carry-j7-max-accel 4.0`
for the b1 run.

The run ends with a line such as
`RESULT episodes=64 success=58 wall=...s ticks=... ms_per_tick=... reasons={'flip effect check failed': 6}`.
`reasons` counts why the failed episodes failed. The `--num-envs` of both scripts must be a
multiple of the package's scene-profile count (`make_superset_env.py --num-scene-profiles`,
default 8), or smaller than it. With fewer `run.py` envs than profiles, the reset states of the
profiles that no env spawns never run. Both scripts ignore options they do not recognize, so a
misspelled flag is dropped without an error.

To run on PhysX instead of Newton, export `TOYBLOCKS_PHYSICS=physx` before step 3; its log then
prints a `[physics]` line. Step 2 samples the reset states on Newton either way, and step 3 runs
them on PhysX.

### Output

```
<record dir>/
├── blocks_success/            # LeRobot v3 dataset of the successful episodes (absent if none)
├── blocks_failure/            # failed episodes, kept apart (absent if none)
├── recorded_instances.json    # package reset-state ids of the episodes, in start order
├── .shard_done                # marker: the datasets are finalized
├── results.json               # summary (with --mark-complete)
└── .execution_complete        # marker (with --mark-complete)
```

Each episode's problem, and its reset state within that problem, are in the dataset's
`source_problem` and `instance_id` columns. Use a new `--record` directory for each run: if the
directory is not empty, the dataset goes to a sibling `<record dir>__s001` (then `__s002`, ...),
while `results.json` and `.execution_complete` are still written to `<record dir>`.

To check a dataset, replay its episodes open loop in the eval env (see
[Evaluation](evaluation.md#replay-a-dataset)). `scripts/datagen/merge_datasets.py --input_dirs
<dir> [<dir> ...] --output_dir <merged> --cameras all` merges the `blocks_success` datasets of
several runs into one. Each `<dir>` is a `run.py --record` dir or a folder of them (the pipeline
writes `problem_*` record dirs); `blocks_failure` datasets are never merged. For the run above:

```bash
python scripts/datagen/merge_datasets.py --input_dirs $R/data --output_dir $R/merged --cameras all
```

## RL flip and rotate skills

`--rl-skills flip,rotate` (the default) runs flips and rotates with RL policies in place of the
scripted skills, and `--rl-skills none` runs the scripted skills. The list names every RL skill:
`--rl-skills flip,rotate,push_align` also runs push and align with their RL policies, and any
skill left out runs scripted. The checkpoints are in the repository at
`src/toyblocks/tamp/blocks/checkpoints/{flip,rotate,push,align}/` (`final_ckpt.pt` +
`config.json`), and vecgen loads them from the domain directory. vecgen has no skill for
`push_to_right` and `push_next_to`, so keep them in `--exclude-actions` (as step 3 does), also for
problems with push goals such as `src/toyblocks/tamp/blocks/problems/push_align.pddl`.

The approach to the block is still motion planned. `--rl-handoff-ticks` sets how the policy
takes over:

| Value | Behaviour |
|-------|-----------|
| `12 20` (default) | **Moving handoff.** The policy takes over N ticks before the approach plan ends, with N drawn per episode, uniform in [12, 20]. There is no settle, and the gripper closes over the approach's last ticks. The flip checkpoint was trained with these moving starts (`ToyBlocks-Flip-Moving-v0`), the rotate checkpoint from rest. |
| `N` | The policy always takes over N ticks before the end. |
| `0` | The arm stops before the policy starts. |

## Fast motion (b1)

By default (`--motion b1`), vecgen plans within the FR3's joint limits. `--motion stock` plans
free-space moves conservatively instead. The b1 preset sets these flags, and a value given on
the command line wins:

```bash
--fr3-limits 0.9 --fr3-time-optimal --fr3-velocity-box --interp-profile smooth \
--skill-free-max-accel 9 --skill-free-max-vel 2.0 --release-fraction 0.2 \
--interp-max-accel 4 --interp-max-vel 1.0 --pregrasp-height 0.05
```

`--release-fraction 0.2` is that flag's own default rather than a preset value.
`--fr3-time-optimal` and `--fr3-velocity-box` are on/off switches that b1 cannot turn off: to
drop them, start from `--motion stock` and add the other flags. The `--carry-j7-*` caps in the
table are not part of the preset (the Dec 2026 datasets ran without them).

| Flag | What it does |
|------|--------------|
| `--fr3-limits 0.9` | Plans free-space moves at 0.9 × the FR3 joint limits (per-joint velocity, 10 rad/s², 5000 rad/s³). Slows down any plan that exceeds 0.9 × the position-dependent velocity limits, and sets the simulated arm's velocity limits to the FR3 values. |
| `--fr3-time-optimal` | Speeds each planned segment up uniformly until its binding velocity, acceleration or jerk reaches the limit above. |
| `--fr3-velocity-box` | Also caps joint velocities at Franka's suggested rectangular limits (2.0/1.0/1.5/1.25/3.0/1.5/3.0 rad/s). |
| `--interp-profile smooth` | Times descents, lifts and retreats as minimum-jerk moves with feed-forward (default `linear`). |
| `--interp-max-accel 4`, `--interp-max-vel 1.0` | Peak joint acceleration (rad/s²) and velocity (rad/s) for those moves. |
| `--skill-free-max-accel 9`, `--skill-free-max-vel 2.0` | Times the contact-free parts of the scripted flip / rotate (approach to the edge, retreats) as minimum-jerk moves under these limits. |
| `--release-fraction 0.2` | Keeps the first 20% of each flip / rotate retreat at stock timing, while the block is released. |
| `--pregrasp-height 0.05` | Picks plan to 5 cm above the grasp, then descend straight under the interp limits. |
| `--carry-j7-max-vel 1.0`, `--carry-j7-max-accel 4.0` | Caps joint 7 (wrist roll) while a block is carried. On Newton, a fast wrist back-drives the Robotiq linkage open and drops the block. |

With the RL skills, the last part of the approach before the handoff stays at stock speed, so
the policy starts from speeds it was trained on.

The two settings compare as follows on the Nov 2026 1000 × 32 RI runs above (Newton, H100,
paired problems; b1 with the `--carry-j7-*` caps):

| | Stock | b1 |
|-|-------|----|
| Episodes succeeded | 97.9% | 98.1% |
| Sim ticks per job (640 episodes) | 11.7k | 7.8k |
| Frames per episode (RI64 test) | 1943 | 1197 |
| GPU-hours for 32,000 episodes | 54 | 47 |
| Raw dataset size | 75 GB | 47 GB |
| Open-loop replay success (RI64 test) | 87% | 92% |

## The datagen pipeline and rendering

`scripts/datagen/run_datagen_pipeline.py` runs task generation, env packages, vecgen, rendering,
merge and annotation end to end on this machine, one problem (group) per GPU slot. There is one
slot per GPU in `--local-gpus` (default: every visible GPU), times `--local-gpu-workers`
(default 1). Datasets land under `--output-root` (default `data/`), which is made absolute
because the render staging links use absolute paths. `scripts/datagen/run_playdata_pipeline.py`
has the same render stage for play data.

### Render passes

`--render-pass FLAGS.yaml[:N]` turns the render stage on. It is the only flag that does. Each pass
renders every recorded episode N times (default 1) with one domain-randomization YAML from
`src/toyblocks/domain_randomization/flags/`. Repeat the flag for more looks. For example,
`--render-pass render_flags_allrand_texcache_glyphs_trainsplit_symmetric_polyhaven.yaml:3
--render-pass render_flags_plain.yaml` gives three randomized copies and one plain copy of every
episode. Every pass lands in its own `render/out/job_<pass>` directory, and the merge takes them
all. The YAMLs are checked before anything runs: each must be readable on this machine. The render
supplies the cameras, so `--vecgen-record-videos` is refused together with `--render-pass`.

The folder ships five looks. All but `plain` randomize the scene: backdrop, lights, table
material, exposure and cameras.

| YAML | Blocks |
|---|---|
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand_polyhaven.yaml` | glyph swaps inside the train split, cuboid colours, character colours and face symbols |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand.yaml` | the same, with indoor-2018 backdrops (the dec11_i6 renders); needs `--assets_paths` |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_polyhaven.yaml` | glyph swaps and cuboid colours; characters and faces as authored |
| `render_flags_allrand_texcache_trainsplit_colors_polyhaven.yaml` | cuboid colours only; glyphs, characters and faces as authored |
| `render_flags_plain.yaml` | nothing sampled: one fixed look |

Rendering replays the recorded poses with Isaac RTX. Isaac 6 stacks the envs at 0 m, so the
`env_spacing` key in a pass YAML is ignored (render_params records `env_spacing_built`). Shared
render settings, for every pass:

| Flag | Default | Effect |
|------|---------|--------|
| `--render-skip-cameras` | `left_camera` | Cameras not to render. Pass the flag with no names to render all of them. |
| `--render-skip-failure-episodes` | on | Render only `blocks_success`, which is all the merge keeps. |
| `--render-num-envs` | 8 | Envs per render wave. Must be at least `--num-scene-profiles`. |
| `--render-extra="..."` | none | Extra render.py arguments, appended after the pipeline's own. |
| `--render-stall-timeout` | 3600 | Kill a render that prints nothing for this many seconds. |
| `--merge-allow-missing-problems` | off | Let the stage pass with problems missing from a pass (see below). |

### Scheduling

`--render-schedule` decides how each problem's render is scheduled:

- **`coupled`** (the default) appends the render to that problem's execution job, so both run in
  the same slot.
- **`pipelined`** queues the render as its own item in the shared slot pool as soon as that
  problem's execution finalizes. Renders are served before queued executions. With two slots
  (`--local-gpu-workers 2` on one GPU), a render overlaps the next execution. The log has a
  `[sched] ... start` and a `[sched] ... end` line for every item.

The play pipeline always renders coupled, inside each play job.

Every render runs under `scripts/render/run_local_render.py`. It treats render.py's
`all jobs done` marker as success and then kills the Isaac teardown, which can hang. It kills a
render that prints nothing for `--render-stall-timeout` seconds. A pass writes
`render/out/job_<pass>/<problem>`. The sidecars `--extra_rgb 224 --extra_depth rg8_55_224` are on
by default, with RGB GOP 2 and depth GOP 1000; `--render-extra` overrides them.

The example pass uses only the Poly Haven HDRIs that `get-toyblocks-assets` installs. The
`*_facerand.yaml` it copies also draws backdrops from indoor-2018, which is not distributed; to
use it, add `--render-extra="--assets_paths <dir>"`, where `<dir>` is that set's folder (it has a
`dataset.json`), an `environments` folder holding it, or `~/.toyblocks/environments`.

```bash
python scripts/datagen/run_datagen_pipeline.py \
    --experiment-id dec15_stack3_i6_local --output-root data \
    --task-gen-script "scripts/task_gen/stack_three.py --train" --task-gen-count 2 --task-gen-seed 6303 \
    --randomize-scene --block-size-range 0.03 0.05 --table-height-range -0.05 0.05 --friction-range 0.5 0.5 \
    --vecgen-problems-per-env 1 --env-per-problem 32 --num-envs 32 --num-scene-profiles 8 \
    --exec-num-envs 32 --vecgen-exclude-actions push_to_right,push_next_to --usd-library train_blocks_large \
    --render-pass src/toyblocks/domain_randomization/flags/render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand_polyhaven.yaml \
    --render-schedule pipelined
```

### The render gate

The render stage writes its completion marker only after it checks the output on disk. Each
problem is classified by what the merge will do with it, using the worst result across all
passes:

- **shipped**: it has a `blocks_success` dataset.
- **unrenderable**: it was finalized empty, or has failures only. This is permanent and is only
  reported.
- **missing**: anything else.

The stage fails if a problem the execution stage would have shipped is missing from any pass, or
if nothing was rendered at all. Such a problem counts as missing even when no render report
lists it. Re-run with `--resume` to finish the missing problems, or pass
`--merge-allow-missing-problems` to merge what rendered. The merge refuses to run if a requested
pass has no output on disk, for example after adding a `--render-pass` to a `--resume` whose
render stage had already completed. It also refuses `render/out/job_*` directories that no
requested pass produced, such as a pass dropped from the command. Delete them to merge.

The earlier render flags (`--render`, `--render-flags`, `--render-n` and the `rerender-*`
family) now exit with a message that names their replacement, or says that remote rendering is
not part of this pipeline.

## Play data

Play data records chains of short episodes, one goal each, without a reset in between. It has
its own page: [Play data](play_data.md).
