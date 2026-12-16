#!/usr/bin/bash

PROJECT_NAME=toyblocks-rl
# W&B entity (team); empty logs to your default entity
WANDB_ENTITY=${WANDB_ENTITY:-}

WORKSPACE="runs"

logger_args=(
    "--logger.workspace=${WORKSPACE}"
    "--logger.no-clear-out"
    # "--logger.wandb_entity=$WANDB_ENTITY"
    # "--logger.wandb"
    # "--logger.wandb_project=$PROJECT_NAME"
)

SEED=2026

# ===== eval the distilled distractor-aware student =====
# ENV_ID=ToyBlocks-Align-Distractors-v0
# ENV_ID=ToyBlocks-Push-Distractors-v0
ENV_ID=ToyBlocks-Rotate-v0
EXP_NAME="sac-${ENV_ID}/state-${SEED}"

# ----- state -----
CONFIG=toyblocks-state
CHECKPOINT="src/toyblocks/tamp/blocks/checkpoints/rotate/final_ckpt.pt"
POLICY_OBS_KEY=state
CONTROL_MODE="arm_relative_joint_target_no_gripper"
STATE_STACK=15
PIXEL_STACK=3

# # ----- state-visual student -----
# CONFIG=toyblocks-state-visual
# CHECKPOINT="runs/dagger-ToyBlocks-Flip-v0/state_visual-2026-nocp2h100_01latency_5050vdr_deltarg_256_256_16384_8_pconv_1up_std001/models/latest.pt"
# CONTROL_MODE="arm_relative_joint_target_no_gripper"
# POLICY_OBS_KEY=state-visual
# STATE_STACK=1
# PIXEL_STACK=1

default_args=(
    "--seed=${SEED}"
    "--state_stack=${STATE_STACK}"
    "--pixel_stack=${PIXEL_STACK}"
)
env_args=(
    "--env.task=${ENV_ID}"
    "--env.num_envs=16"
    "--env.headless"
    "--env.enable_cameras"
    "--env.rendering_mode=balanced"
    # TODO: disabled for now becase the video recorder would also need a refactor,
    # but this might break other systems downstream of rl.
    "--env.record_video_path=eval_videos"
    "--policy_obs_key=$POLICY_OBS_KEY"
    "--env.control_mode=$CONTROL_MODE"
    # "--camera_size=224"
    # # ----- shared rerender domain randomization (toyblocks.domain_randomization) -----
    # "--visual_dr.enabled"
    # # "--visual_dr.flags=src/toyblocks/rl/envs/wrappers/rerendering/scene_hardshadow.yaml"
    # "--visual_dr.flags=src/toyblocks/rl/envs/wrappers/rerendering/scene_hardshadow_robotwild.yaml"
    # "--visual_dr.hdri_root=assets/environments"
    # # ----- image aug (DataAugWrapper on the policy rgb obs; recorded to env_rendering_videos) -----
    # "--image_aug.enabled"
)

python -m scripts.rl.evaluate.eval ${CONFIG} \
    "${logger_args[@]}" \
    "${default_args[@]}" \
    "${env_args[@]}" \
    --checkpoint="${CHECKPOINT}" \
    --logger.exp_name="EVAL--${CHECKPOINT}" \
    --logger.wandb_group="sac-toyblocks_skills-eval"