from typing import Sequence

import torch
from isaaclab.envs.manager_based_env import ManagerBasedEnv
from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass

class RelativeJointPositionAction(JointAction):
    r"""Joint action term that applies the processed actions to the articulation's joints as relative position commands.

    Unlike :class:`JointPositionAction`, this action term applies the processed actions as relative position commands.
    This means that the processed actions are added to the current joint positions of the articulation's joints
    before being sent as position commands.

    This means that the action applied at every step is:

    .. math::

         \text{applied action} = \text{current joint positions} + \text{processed actions}

    where :math:`\text{current joint positions}` are the current joint positions of the articulation's joints.
    """

    cfg: "RelativeJointPositionActionCfg"
    """The configuration of the action term."""

    def __init__(self, cfg: "RelativeJointPositionActionCfg", env: ManagerBasedEnv):
        # initialize the action term
        super().__init__(cfg, env)
        # use zero offset for relative position
        if cfg.use_zero_offset:
            self._offset = 0.0
        # NOTE: the joint target is computed once per env step in process_actions (from the
        #       observed joint pos or the previous target), clipped to the joint limits, and held
        #       across sim substeps by apply_actions. So the executed target is always
        #       clip(anchor + processed_action) and can be translated exactly to an absolute target.
        self._target = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
        if self.cfg.use_target and self.cfg.max_target_diff_norm is not None:
            self._max_target_diff_norm = torch.tensor(self.cfg.max_target_diff_norm, device=self.device)
            self._apply_max_target_per_joint = not isinstance(self.cfg.max_target_diff_norm, float)
            if self._apply_max_target_per_joint:
                assert len(self.cfg.max_target_diff_norm) == len(self._joint_ids)

    def process_actions(self, actions: torch.Tensor):
        # NOTE: default isaac lab action processing might be backwards, they scale + shift then clip.
        self._raw_actions[:], self._processed_actions = self._clip_and_scale(actions)
        self._target = self._compute_target(self._processed_actions)

    def _compute_target(self, processed_actions: torch.Tensor):
        current_robot_pos = self._asset.data.joint_pos.torch[:, self._joint_ids]
        if self.cfg.use_target:
            target = processed_actions + self._target
            if self.cfg.max_target_diff_norm is not None:
                target_diff = target - current_robot_pos
                if self._apply_max_target_per_joint:
                    clip_mask = target_diff.abs() > self._max_target_diff_norm
                    target[clip_mask] = current_robot_pos[clip_mask] + self._max_target_diff_norm.repeat(self.num_envs, 1)[clip_mask] * torch.sign(target_diff[clip_mask])
                else:
                    target_diff_norm = target_diff.norm(dim=1)
                    clip_mask = target_diff_norm > self._max_target_diff_norm
                    target[clip_mask] = current_robot_pos[clip_mask] + (target_diff[clip_mask] / target_diff_norm[clip_mask].unsqueeze(1)) * self.cfg.max_target_diff_norm
        else:
            target = processed_actions + current_robot_pos
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        return torch.clamp(target, min=limits[..., 0], max=limits[..., 1])

    # NOTE: separated so datagen can process actions without overwriting controller buffers
    def _clip_and_scale(self, actions: torch.Tensor):
        # clip actions
        if self.cfg.clip is not None:
            actions = torch.clamp(actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        # apply the affine transformations
        processed_actions = actions * self._scale + self._offset
        return actions, processed_actions

    def apply_actions(self):
        # set the joint target computed in process_actions (held across sim substeps)
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._target[ids] = self._asset.data.joint_pos.torch[ids][:, self._joint_ids].clone()
        # NOTE: resets write joint_pos but not joint_pos_target, so the `joint_targets` obs would
        #       show the previous episode's target until the first apply. Keep it in sync with _target.
        self._asset.set_joint_position_target_index(
            target=self._target[ids], joint_ids=self._joint_ids, env_ids=env_ids
        )

@configclass
class RelativeJointPositionActionCfg(JointActionCfg):
    """Configuration for the relative joint position action term.

    See :class:`RelativeJointPositionAction` for more details.
    """

    class_type: type[ActionTerm] = RelativeJointPositionAction

    use_zero_offset: bool = True
    """Whether to ignore the offset defined in articulation asset. Defaults to True.

    If True, this flag results in overwriting the values of :attr:`offset` to zero.
    """

    use_target: bool = False
    """Whether actions are applied relative to a virtual target position or the current robot 
    position. Defaults to False meaning applied to current robot position."""

    max_target_diff_norm: Sequence[float] | float | None = None
    """Sets a maximum norm for the difference between the virtual target position and the current robot position. If a sequence of floats
    are provided, the maximum norm is applied to each joint separately.
    
    Let target_diff = virtual_target_position - current_robot_position. Normalize target_diff into target_diff_norm.

    For all robots where `target_diff_norm > max_target_diff_norm`, set the target position to
    `current_robot_position + (target_diff / target_diff_norm) * max_target_diff_norm`.

    If None, no clipping is applied.

    Setting this value helps ensure the robot does not move too fast or set the virtual target position so far to the point it is difficult to recover.
    
    This may also be useful for ensuring better exploration for RL?
    """