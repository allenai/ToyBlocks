# CLAUDE Instructions for ToyBlocks

## Critical Rules for AI Code Changes

1. **Minimize file modifications.** Touch only the files strictly necessary to implement the requested change. Do not refactor, reorganize, or "improve" unrelated code. If a change can be accomplished by editing one file, do not edit two.
2. **Summarize every file change.** After making changes, provide a detailed summary listing each modified file with:
   - The file path
   - What was changed and why
   - Any side effects or dependencies introduced
3. **No speculative edits.** Do not modify files "just in case" or to preemptively fix issues that were not requested. Each file touched must be directly justified by the task.
4. **Preserve existing patterns.** When editing a file, match the surrounding code style, import conventions, and structure already present in that file. Do not introduce new patterns unless explicitly asked.
5. **Scope awareness.** Before editing, consider whether the change belongs in the file you're about to touch or whether it should go in a more appropriate location. Prefer surgical edits over sweeping refactors.
6. **No TAMP.** The TAMP submodule (`tmp3`) is gone: do not import `tmp3` / `evals` / `test_domains` (`tests/tamp/test_no_tamp_submodule.py` enforces it).
7. For all newly generated code, make sure the objects are properly typed.

## Running Commands

Run long-running commands (datagen, renders, merges, training, evals) inside a detached `tmux`
session, not as a background job of the calling process:

```bash
LOG=/path/to/job.log
tmux new-session -d -s <session-name> "<command> > $LOG 2>&1; echo EXIT=\$? >> $LOG; sleep infinity"
```

Always pass `--headless` to Isaac scripts, including for `--help`.

## Project Overview

ToyBlocks (Python package `toyblocks`) generates toy-block manipulation tasks, records expert
demonstrations in simulation, trains the skills with RL, and evaluates policies. It runs on
Isaac Sim 6.1 / Isaac Lab 3.0 with Newton physics by default (`TOYBLOCKS_PHYSICS=physx` for
PhysX). Everything runs on the local machine.

- `src/toyblocks/tasks/`: Isaac Lab gym environments; generated packages go under `tasks/autogen/` (gitignored) and register as `<slug>-v0`.
- `src/toyblocks/tamp/blocks/`: blocks domain: `domain.pddl`, `problems/`, `action_config.yaml`, `pddl_goal_tensor_conversions.py` (batched goal checks), `template/` (env-package codegen), `checkpoints/` (RL skills).
- `src/toyblocks/vecgen/`: datagen engine: FF planning (`symbolic/`, FF vendored in `symbolic/ff_planner/`), batched skills (`skills/`), cuRobo v2 planner pool (`planner/`), LeRobot recorder (`recording/`).
- `src/toyblocks/eval/`: eval loop, HL / LL oracles, replay. `src/toyblocks/serving/`: `BasePolicy`, WebSocket+msgpack server/client, obs transforms (`maniflow`, `maniflow_blocks_table`, `pi05_blocks_table`), ManiFlow / Molmo2 servers, sim2real.
- `src/toyblocks/rl/`, `scripts/rl/`: SAC training and evaluation of the flip / rotate / push / align skills.
- Submodules: `IsaacLab/` (Isaac Lab 3.0, editable), `curobo/` (cuRobo v2), `maniflow-tb/` (ManiFlow, package `hvla`), `molmo2/` (Molmo2, package `olmo`).
- `data/`: default pipeline output root (`--output-root`).

## Workflows

- **Install**: `git submodule update --init curobo IsaacLab maniflow-tb molmo2`, `uv venv --python 3.12`, `uv pip install -e ".[dev,isaac,vecgen,maniflow]"` (add `rl` for SAC training). Not `uv sync`.
- **Datagen**: `scripts/datagen/run_datagen_pipeline.py` (task gen `scripts/task_gen/*.py` -> env `scripts/generate_task_from_pddl.py` or `scripts/vecgen/make_superset_env.py` -> `scripts/vecgen/run.py` -> merge `scripts/datagen/merge_datasets.py` -> annotate), one problem group per GPU slot, `--resume` to continue. Play data: `scripts/datagen/run_playdata_pipeline.py`.
- **Eval**: `scripts/launch_eval.py` runs `scripts/eval/run_eval_pipeline.sh` (policy server, task from dataset, episode queue, `scripts/evaluate.py` workers). `--replay` replays a dataset; `--policy maniflow` uses the HL oracle; `--policy pi05_subtask` serves maniflow-tb `pi05/` from its own venv; the default is Molmo2 HL + ManiFlow LL.
- **Lint / test**: lint only the files you change, never the whole repo: `pre-commit run --files <changed files>`, or `ruff check <paths>` / `ruff format --check <paths>` (the repo as a whole is not ruff-clean, and without paths ruff also lints the submodules). CPU tests as CI runs them: `pytest tests/serving tests/tamp tests/eval tests/render tests/test_recorder_state_action_alignment.py src/toyblocks/domain_randomization`. GPU tests start Isaac Sim: `pytest tests/env_randomization`, `tests/tamp/datagen.sh --mode all --task flip_pnp --record-data --no-ui`. Plain `pytest tests` starts Isaac Sim at collection.

## Conventions

- Call `launch_app()` from `toyblocks.cli.isaac_app` before importing any Isaac Lab module.
- PDDL problem basenames become task slugs (`task_slug_from_pddl_path`, hyphens -> underscores).
- Isaac Lab 3 returns quaternions as xyzw; datasets store wxyz.
- Datasets record the raw gripper target (`action.gripper_raw`); eval defaults to `--control-mode arm_joint_gripper_position`.
- All dataset recording (datagen and eval) uses `IsaacDataRecorderLeRobot` in `toyblocks.vecgen.recording`; see `docs/lerobot_recording.md`.
- Most CLIs use `tyro` or `argparse`; `scripts/vecgen/run.py` and `make_superset_env.py` ignore unknown options, so check flag spellings.

Docs: `docs/source/user_guide/` (Sphinx) and the reference pages in `docs/`.
