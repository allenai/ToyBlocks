![ToyBlocks](../_static/toyblocks_logo.svg)
# User Guide

ToyBlocks generates toy-block manipulation tasks, records expert demonstrations for them in
simulation, and evaluates policies trained on those demonstrations. It runs on Isaac Sim 6.1 /
Isaac Lab 3.0 with Newton physics. Start with [Installation](workflows/isaac6/installation.md).

```{toctree}
:maxdepth: 2

workflows/index
```

## Code organization

All source code is in `src/toyblocks/`:

- `tasks/`: hand-written tasks (flip, rotate, push, align, ...) and the base env that the
  generated task packages build on
- `tamp/blocks/`: the blocks domain: the PDDL domain and problems, action config, goal checks,
  the env-package templates, and the RL skill checkpoints
- `task_gen/`: shared code of the PDDL problem generators in `scripts/task_gen/`
- `vecgen/`: the data generation engine (FF planning, batched skills, cuRobo planner pool,
  LeRobot recording)
- `playdata/`: play-data goal proposal, including the DFA goal policies
- `data_annotation/`: dataset annotation (goal labels and target points)
- `domain_randomization/`: visual domain randomization for rendering recorded episodes
- `eval/`: the evaluation loop, the high-level and low-level oracles, replay and resets
- `serving/`: policy serving (`BasePolicy`, `PolicyServer`, WebSocket client, observation
  transforms), the ManiFlow and Molmo2 servers, and sim2real (`serving/sim2real/`)
- `rl/`: SAC agents and RL environments for the skills
- `robots/`, `scenes/`: robot and scene configurations, including controllers
- `wrappers/`: gym wrappers (recording, metrics, observation flattening)
- `cli/`, `utils/`, `viewer/`: command-line helpers, utilities and the viser viewer

The ManiFlow and Molmo2 policy code is in the `maniflow-tb/` and `molmo2/` submodules. Entry
points are in `scripts/`: `datagen/` (pipelines, merge), `vecgen/`, `task_gen/`, `eval/`,
`rl/` and `sim2real/`, plus `evaluate.py` and `launch_eval.py`.
