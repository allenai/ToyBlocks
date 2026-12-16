#!/usr/bin/bash

PROJECT_NAME=toyblocks-rl
# Weights & Biases logging is off unless WANDB=1.
# W&B entity (team); empty logs to your default entity
WANDB_ENTITY=${WANDB_ENTITY:-}

STATE_STACK=15
PIXEL_STACK=3

WORKSPACE="runs"

logger_args=(
    "--logger.workspace=${WORKSPACE}"
    "--logger.clear-out"
)
if [ -n "${WANDB:-}" ]; then
    logger_args+=("--logger.wandb" "--logger.wandb_project=$PROJECT_NAME")
    if [ -n "$WANDB_ENTITY" ]; then logger_args+=("--logger.wandb_entity=$WANDB_ENTITY"); fi
fi

SEED=2026

# The flip training env (the shipped flip checkpoint trained on moving starts); override with ENV_ID=...
ENV_ID=${ENV_ID:-ToyBlocks-Flip-Moving-v0}
# ENV_ID=ToyBlocks-Align-v0
# ENV_ID=ToyBlocks-Push-Distractors-v0
# ENV_ID=ToyBlocks-Flip-v0
# ENV_ID=ToyBlocks-Rotate-v0
BUFFER_SIZE=51_200_000

GAMMA=0.95

default_args=(
    "--seed=${SEED}"
    "--state_stack=${STATE_STACK}"
    "--pixel_stack=${PIXEL_STACK}"
    "--eval_freq=10_240_000"
    "--save_freq=1_024_000"
)
state_args=(
    "--amp=float16"
    "--env.num_envs=4096"
    "--grad_steps_per_iteration=16"
    "--batch_size=8192"
)
online_args=(
    "--save_model_backups"
    "--env.task=${ENV_ID}"
    "--env.control_mode=arm_relative_joint_target_no_gripper"
    "--sac.gamma=${GAMMA}"
    "--total_timesteps=1_024_000_000"
    "--buffer.size=$BUFFER_SIZE"
    #
    "--env.ignore_terminations=True"
    "--env.headless"
)

python -m scripts.rl.sac.train toyblocks-state \
    "${logger_args[@]}" \
    "${default_args[@]}" \
    "${state_args[@]}" \
    "${online_args[@]}" \
    --logger.exp_name="sac-${ENV_ID}/state-${SEED}-newton" \
    --logger.wandb_group="sac-toyblocks_skills"
