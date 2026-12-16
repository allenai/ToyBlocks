import torch
from isaaclab.envs.manager_based_env import ManagerBasedEnv
from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointAction
from isaaclab.managers.action_manager import ActionTerm
from isaaclab.utils import configclass


class NormalizedJointPositionAction(JointAction):
    r"""Joint action term that maps clipped actions onto absolute joint position targets.

    Actions are clipped (default [-1, 1]) and then affinely mapped onto the joints' soft position limits:

    .. math::

         \text{applied action} = \text{clip}(a) \cdot \frac{q_{hi} - q_{lo}}{2} + \frac{q_{hi} + q_{lo}}{2}
    """

    cfg: "NormalizedJointPositionActionCfg"
    """The configuration of the action term."""

    def __init__(self, cfg: "NormalizedJointPositionActionCfg", env: ManagerBasedEnv):
        super().__init__(cfg, env)
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._scale = (limits[..., 1] - limits[..., 0]) / 2
        self._offset = (limits[..., 1] + limits[..., 0]) / 2

    def process_actions(self, actions: torch.Tensor):
        # NOTE: default isaac lab action processing might be backwards, they scale + shift then clip.
        self._raw_actions[:], self._processed_actions = self._clip_and_scale(actions)

    # NOTE: separated so datagen can process actions without overwriting controller buffers
    def _clip_and_scale(self, actions: torch.Tensor):
        if self.cfg.clip is not None:
            actions = torch.clamp(actions, min=self._clip[:, :, 0], max=self._clip[:, :, 1])
        processed_actions = actions * self._scale + self._offset
        return actions, processed_actions

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self.processed_actions, joint_ids=self._joint_ids)


@configclass
class NormalizedJointPositionActionCfg(JointActionCfg):
    """Configuration for the normalized joint position action term.

    See :class:`NormalizedJointPositionAction` for more details.
    """

    class_type: type[ActionTerm] = NormalizedJointPositionAction

    clip: dict[str, tuple] | None = {".*": (-1.0, 1.0)}