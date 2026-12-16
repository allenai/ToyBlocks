PIXEL_OBS_KEYS = ("rgb", "depth")  # , "rgbd")
ENV_POLICY_KEYS = {
    "ToyBlocks-Flip-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_quat",
            "state.block_sizes",
            "state.reach_deficit",
            "state.ori_deficit",
            #
            "goal.goal_pos",
            "goal.goal_quat",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
    "ToyBlocks-Rotate-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_quat",
            "state.block_sizes",
            "state.reach_deficit",
            "state.ori_deficit",
            #
            "goal.goal_pos",
            "goal.goal_quat",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
    "ToyBlocks-Align-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_rot6d",
            "state.block_sizes",
            "state.reach_deficit",
            "state.pos_deficit",
            "state.ori_deficit",
            #
            "goal.goal_pos",
            "goal.goal_rot6d",
            "goal.axis_angle_error",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
    "ToyBlocks-Push-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_rot6d",
            "state.block_sizes",
            "state.reach_deficit",
            "state.pos_deficit",
            #
            "goal.goal_pos",
            "goal.goal_rot6d",
            "goal.axis_angle_error",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
    "ToyBlocks-Push-Distractors-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_rot6d",
            "state.block_sizes",
            "state.reach_deficit",
            "state.pos_deficit",
            # distractors
            "state.distractors_pos",
            "state.distractors_rot6d",
            "state.distractors_pos_delta",
            "state.distractors_rot_delta",
            #
            "goal.goal_pos",
            "goal.goal_rot6d",
            "goal.axis_angle_error",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
    "ToyBlocks-Align-Distractors-v0": {
        "state": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            "state.object_pos",
            "state.object_rot6d",
            "state.block_sizes",
            "state.reach_deficit",
            "state.pos_deficit",
            "state.ori_deficit",
            # distractors
            "state.distractors_pos",
            "state.distractors_rot6d",
            "state.distractors_pos_delta",
            "state.distractors_rot_delta",
            #
            "goal.goal_pos",
            "goal.goal_rot6d",
            "goal.axis_angle_error",
        ],
        "state-visual": [
            "agent.joint_pos_arm_noisy",
            "agent.joint_target_action_arm",
            #
            # TODO: add image conditioning
            # goal.image_conditioning_key
            #
            "rgb",
        ],
    },
}

# moving-start variants observe exactly what their base tasks do
ENV_POLICY_KEYS["ToyBlocks-Flip-Moving-v0"] = ENV_POLICY_KEYS["ToyBlocks-Flip-v0"]
ENV_POLICY_KEYS["ToyBlocks-Rotate-Moving-v0"] = ENV_POLICY_KEYS["ToyBlocks-Rotate-v0"]
