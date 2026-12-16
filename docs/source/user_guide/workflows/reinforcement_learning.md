# Reinforcement Learning

The flip, rotate, push and align skills that vecgen runs with `--rl-skills` (see
[Data Generation (Isaac 6)](isaac6/data_generation.md#rl-flip-and-rotate-skills)) are SAC policies
trained in single-skill environments. This page covers training and evaluating them. Install the
`rl` extra first:

```bash
uv pip install -e ".[dev,isaac,vecgen,rl]"
```

## Skills and checkpoints

| Skill | Training env | Checkpoint |
|-------|--------------|------------|
| Flip | `ToyBlocks-Flip-Moving-v0` (moving starts, for the vecgen handoff) | `src/toyblocks/tamp/blocks/checkpoints/flip/` |
| Rotate | `ToyBlocks-Rotate-v0` | `src/toyblocks/tamp/blocks/checkpoints/rotate/` |
| Push | `ToyBlocks-Push-Distractors-v0` | `src/toyblocks/tamp/blocks/checkpoints/push/` |
| Align | `ToyBlocks-Align-v0` | `src/toyblocks/tamp/blocks/checkpoints/align/` |

Each checkpoint directory holds `final_ckpt.pt` and the run's `config.json`. vecgen loads them from
the domain directory; `--push-align-ckpts PUSH ALIGN` picks other names under `checkpoints/` for
the push and align policies.

## Train

`scripts/rl/sac/toyblocks_skills.sh` is the flip recipe: 4096 envs, 1.024 billion steps, state
observations (15 stacked frames), relative joint targets without the gripper, discount 0.95,
logged to Weights & Biases with `WANDB=1` (run `wandb login` first; set `WANDB_ENTITY` to log to a
team instead of your default entity). The shipped checkpoints differ in places: they used a 102.4M-transition
buffer, flip trained on `ToyBlocks-Flip-Moving-v0` with seed 2027, rotate, push and align were
configured for 10.24 billion steps, and push and align used discount 0.98 and 0.99. Each
checkpoint's `config.json` records its exact settings. Set `ENV_ID` (and `GAMMA`) in the script
for the skill and run it from the repository root:

```bash
bash scripts/rl/sac/toyblocks_skills.sh            # ToyBlocks-Flip-Moving-v0, no W&B
WANDB=1 bash scripts/rl/sac/toyblocks_skills.sh    # the same, logged to Weights & Biases
```

The same command, without Weights & Biases and with the outputs under `runs/`:

```bash
python -m scripts.rl.sac.train toyblocks-state \
    --logger.workspace=runs --logger.clear-out --logger.exp_name=sac-flip \
    --seed=2026 --state_stack=15 --pixel_stack=3 --eval_freq=10_240_000 --save_freq=1_024_000 \
    --amp=float16 --env.num_envs=4096 --grad_steps_per_iteration=16 --batch_size=8192 \
    --save_model_backups --env.task=ToyBlocks-Flip-Moving-v0 \
    --env.control_mode=arm_relative_joint_target_no_gripper --sac.gamma=0.95 \
    --total_timesteps=1_024_000_000 --buffer.size=51_200_000 --env.ignore_terminations=True \
    --env.headless
```

Checkpoints land in `runs/sac-flip/models/` (`ckpt_<step>.pt`, `latest.pt`, and `final_ckpt.pt` at
the end) next to the run's `config.json`. To make a run resumable, start it with `--auto_resume`.
Rerunning the same command (same `--logger.workspace` and `--logger.exp_name`) then continues from
`models/latest.pt` instead of clearing the directory. Adding the flag only after an interruption
does not resume, and `--logger.clear-out` then deletes the run directory, checkpoints included. To
use a new policy in vecgen, copy `final_ckpt.pt` and `config.json` into the skill's checkpoint
directory.

## Evaluate

`scripts/rl/evaluate/eval.py` runs a checkpoint in its training env and prints the success
rate (`python -u` streams its progress instead of buffering it):

```bash
python -u -m scripts.rl.evaluate.eval toyblocks-state \
    --logger.workspace=runs --logger.no-clear-out --logger.exp_name=EVAL-flip \
    --seed=2026 --state_stack=15 --pixel_stack=3 \
    --env.task=ToyBlocks-Flip-Moving-v0 --env.num_envs=64 --env.headless \
    --policy_obs_key=state --env.control_mode=arm_relative_joint_target_no_gripper \
    --checkpoint=src/toyblocks/tamp/blocks/checkpoints/flip/final_ckpt.pt
```

The `toyblocks-state` preset turns the cameras on and records one tiled video of all envs to
`runs/EVAL-flip/eval_videos/env_rendering_videos/`. Rendering 64 envs takes about 10 minutes and
close to 20 GB of host RAM; add `--env.no-enable-cameras --env.record-video-path None` to skip it
(the run then takes under a minute). `src/toyblocks/rl/evaluate/toyblocks_skills_eval.sh`
evaluates the checkpoint set in its `ENV_ID` and `CHECKPOINT` (it ships set to rotate, on 16 envs)
and records videos.

The shipped checkpoints with the command above (64 envs, 2026-12-15):

| Skill | `eval/success_at_end` |
|-------|-----------------------|
| Flip | 0.97 |
| Rotate | 0.92 |
| Push | 0.58 |
| Align | 1.00 |

Push alone reaches its target about 58% of the time in its training env; in data generation it
runs together with align after a planned approach, and push-align episodes succeed far more often.
