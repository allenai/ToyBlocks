# Play Data

Play data is a chain of short episodes with one goal each, recorded without a reset in between.
Each reset state starts a chain: a goal policy reads the symbolic state off the simulation and
picks a goal, FF plans it, vecgen runs the plan as one recorded episode, and the next goal starts
from wherever that episode left the blocks. The recording, skills and motion planning are the
same as in [data generation](data_generation.md).

The goal policy is one of:

- **Balanced skills** (the default): goals that keep the executed skills near 1/3
  pick-and-place, 1/3 flips (even over the four directions) and 1/3 rotates (even over cw and
  ccw).
- **Random goals** (`--no-balanced-skills`).
- **A DFA strategy** (`--dfa-spec`): a YAML state machine that picks each goal from the state and
  its own memory, and ends its search with ACCEPT or REJECT (see
  [DFA strategies](#dfa-strategies)).

## A small run

`scripts/datagen/run_playdata_pipeline.py` runs task generation, env packages, play, the optional
render, merge and annotation on this machine, one problem per GPU (`--local-gpus`, default every
visible GPU). One problem, 8 reset states and 3 plans per chain:

```bash
python scripts/datagen/run_playdata_pipeline.py --experiment-id play_small \
    --num-pddls 1 --env-per-pddl 8 --num-envs 8 --play-num-envs 8 --max-plans-per-env 3
```

The scene generator, `scripts/task_gen/play_scene.py`, puts the glyph blocks A, I, 2 and E on the
table at random orientations. The play stage ends with a line such as
`PLAY episodes=24 kept=23 goals_reached=23 missed=1 ... chains=8 ...`, and the merge writes the
goal-reached episodes to `data/datasets/merged/train/play_small`, with a plot of the first episode
in `episode_0.png`. The run takes about a minute on one RTX 5090.

Use a new `--experiment-id` for every run, or `--resume` to continue one: running again under the
same id without `--resume` generates new problems next to the old ones, and the merge takes them
all.

### Cameras

Play records state only by default (robot, objects, actions, symbolic state), and the annotation
stage is skipped. Images come from one of:

- `--play-record-videos`: records the front and gripper cameras (RGB and depth) while playing.
  The small run above then takes about two minutes.
- `--render-pass FLAGS.yaml[:N]`: renders the recorded episodes afterwards with a
  domain-randomization look, as in
  [the datagen pipeline](data_generation.md#the-datagen-pipeline-and-rendering). It also works on
  a finished run: `--experiment-id play_small --resume --render-pass render_flags_plain.yaml`
  renders the small run above, then merges it again and annotates it. The play pipeline always
  renders inside each play job (`--render-schedule pipelined` is refused).

## Options

| Flag | Default | What it does |
|------|---------|--------------|
| `--num-pddls` | 4 | Problems (scenes) to generate. |
| `--task-gen-script` | `scripts/task_gen/play_scene.py` | Scene generator and its flags, quoted as one string, e.g. `"scripts/task_gen/play_scene.py --blocks A B C"`. |
| `--env-per-pddl` | 16 | Reset states per problem. Each one starts one chain. |
| `--num-envs` | 16 | Envs while sampling reset states. `--env-per-pddl` must be a multiple of it. |
| `--play-num-envs` | 8 | Chains played at once per problem. |
| `--max-plans-per-env` | 20 | Plans per chain. |
| `--min-successful-plans-per-env` | none | Also end a chain once this many of its goals were reached. |
| `--no-balanced-skills` | off | Random goals instead of the balanced skill mix. |
| `--dfa-spec`, `--dfa-param KEY=VALUE ...` | none | A DFA strategy picks the goals; `--dfa-param` overrides its `params`. |
| `--allowed-actions`, `--disallowed-actions` | `--disallowed-actions push_to_right push_next_to` | Restrict the high-level actions FF may plan with (those two and `isolate` are never planned in play). |
| `--play-record-videos` | off | Record the cameras while playing. |
| `--render-pass FLAGS.yaml[:N]` | none | Render the cameras after play. |
| `--vecgen-extra="..."` | none | Other `scripts/vecgen/run.py` options, e.g. `--vecgen-extra="--motion stock"`. |
| `--resume` | off | Continue a run: skip finished stages and finished problems. |

A chain ends after `--max-plans-per-env` plans, after `--min-successful-plans-per-env` reached
goals, after 8 plan failures in a row, or when a DFA strategy reaches ACCEPT or REJECT. The env
then moves on to the next unplayed reset state, so a problem records at most `--env-per-pddl` ×
`--max-plans-per-env` episodes. `push_to_right`, `push_next_to` and `isolate` are never planned,
because vecgen has no skill for them. `--num-envs` and `--play-num-envs` must be multiples of
`--num-scene-profiles` (default 8) or smaller; a `--play-num-envs` below it can leave reset states
unplayed.

## Output

```
data/datasets/unmerged/<experiment-id>/
├── tasks/                  # PDDL problems
├── envs/<problem>/         # env package + reset_states.pkl
├── play/<problem>/         # blocks_success/, blocks_failure/, summary.json, results.json
├── render/out/job_<pass>/  # with --render-pass
├── merge_src/              # the problem dirs the merge reads
├── .pipeline_state/        # stage markers read by --resume
└── play_summary.json       # plans, goals reached / missed, executed skill shares
data/datasets/merged/train/<experiment-id>/   # merged goal-reached episodes, episode_0.png
```

Episodes whose goal was reached go to `blocks_success` and the others to `blocks_failure`; the
merge keeps only `blocks_success`. Each problem's `summary.json` has the per-chain counts, and
`policy_accepts` / `policy_rejects` for a DFA strategy.

## DFA strategies

A DFA strategy is a YAML file of states and guarded transitions; each transition can emit one
goal (flip, rotate, stack, ...). `src/toyblocks/playdata/dfa/library/` ships searches
that turn blocks over until a target letter faces the camera. The
[authoring guide](https://github.com/allenai/toyblocks/blob/main/src/toyblocks/playdata/dfa/AUTHORING.md)
covers the grammar, the guards, effects and moves, and how to write a new strategy. To search the
`find_as.py` scenes for three A blocks:

```bash
python scripts/datagen/run_playdata_pipeline.py --experiment-id find_as \
    --task-gen-script scripts/task_gen/find_as.py --num-pddls 2 \
    --dfa-spec src/toyblocks/playdata/dfa/library/find_as.yaml \
    --dfa-param letter=A target_count=3 --max-plans-per-env 120
```

ACCEPT, REJECT or `--max-plans-per-env` ends a chain, and the next reset state starts a fresh
search. Set `--max-plans-per-env` to at least the strategy's own budget (for `find_as.yaml`,
`max_picks` × `moves_per_block` = 120), or long searches stop at the cap without reaching ACCEPT
or REJECT.

## Known limits

- **Problems with different blocks.** The play pipeline ignores `--merge-union-schema`, so the
  merged `meta/info.json` declares the columns of one problem only. When the problems hold
  different blocks (`find_as.py` draws a different distractor set for each), LeRobotDataset cannot
  load the merge; the Parquet files read fine. To load it with LeRobotDataset, merge the staged
  problems again (and run `src/toyblocks/data_annotation/annotate_target_xy.py <merged dir>` on
  the result if it has cameras):

  ```bash
  python scripts/datagen/merge_datasets.py \
      --input_dirs data/datasets/unmerged/<experiment-id>/merge_src/* \
      --output_dir <merged dir> --union_schema
  ```

- **Rendering uses one env per wave.** `play_scene.py` gives every scene profile the same block
  size, so the render puts every episode in the same env and renders one episode per wave while
  the other envs idle (about 8× slower than needed; the output is correct). A size range, as in
  the datagen pipeline, fills the waves:
  `--task-gen-script "scripts/task_gen/play_scene.py --block-size-range 0.03 0.05"`.
- **Scripted flips at friction 0.3.** `play_scene.py` scenes use block friction 0.3 unless given
  `--friction-range`. On Newton the scripted flip (`--vecgen-extra="--rl-skills none"`) mostly
  fails at that friction; the default RL flip does not. With scripted skills, add
  `--friction-range 0.5 0.5` (the datagen pipeline's value) to the `play_scene.py` command.
