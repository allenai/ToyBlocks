"""Observation transform for the pi05 subtask / action-only server (``front_camera`` + ``gripper_camera``).

molmo_flow ``openpi_train.serve_subtask`` expects, per env or batched over B envs:
    - ``observation/image``:       ([B,] H, W, 3) uint8 raw front camera frame
    - ``observation/wrist_image``: ([B,] H, W, 3) uint8 raw gripper camera frame
    - ``observation/state``:       ([B,] 8) float32 – 7 arm joints + gripper
    - ``prompt``:                  str (or B strs) – ``"Stack T purple O"`` (top -> bottom)

A batched request gets ``actions`` (T, B, 9) and ``subtask`` as B strings back.

Under ``--use_oracle`` the oracle's per-env command (``oracle_task_name``, ``action_goal``
format ``"pick 405,203"``) goes out as ``subtask`` in the training text ``"pick at 405, 203"``,
so the model conditions on it instead of predicting its own.

The server does the 224x224 resize and table crop itself, so frames go out at native
resolution. Its response carries ``subtask`` (the text the actions were conditioned on),
which is logged here whenever it changes for an env and handed to the HL overlay video as
``hl_model_text`` + ``hl_model_heatmap`` (a peak at the subtask's ``x, y`` in the 640x360
front frame; all zeros when it has none, e.g. ``done`` or an action-only checkpoint).
"""

from __future__ import annotations

import random
import re
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np

from toyblocks.eval.oracle.parse import parse_oracle_action
from toyblocks.serving.obs_transforms import BaseObsTransform
from toyblocks.utils.prompt_resolver import (
    _stack_block_label,
    pddl_goal_to_stack_prompt,
    policy_goal,
)

SetupSource = Callable[[int], dict | None]

# Subtask x, y are pixels of the 640x360 front frame (training's goal.position).
SUBTASK_FRAME_WH = (640.0, 360.0)
HEATMAP_HW = (90, 160)
# Oracle ``action_goal`` task name: "<verb phrase> <x>,<y>", with flip / rotate's direction
# after the point ("flip 310,195 left"); push_align may append a second x,y.
_ORACLE_TASK_RE = re.compile(
    r"^(?P<lang>.*?)\s+(?P<x>-?\d+),(?P<y>-?\d+)(?:\s+-?\d+,-?\d+)?(?:\s+(?P<dir>[a-z_]+))?$"
)


def oracle_subtask(task_name: str) -> str:
    """Oracle ``"pick 405,203"`` / ``"flip 310,195 left"`` -> the training subtask text
    ``"pick at 405, 203"`` / ``"flip left at 310, 195"`` (``"done"`` as is)."""
    m = _ORACLE_TASK_RE.match(task_name.strip())
    if m is None:
        return task_name.strip()
    lang = f"{m['lang']} {m['dir']}" if m["dir"] else m["lang"]
    return f"{lang} at {int(m['x'])}, {int(m['y'])}"


_ON_RE = re.compile(r"\(\s*on\s+([^\s()]+)\s+([^\s()]+)\s*\)")
_TARGET_RE = re.compile(r"\(\s*(?:on|ori_of|on_table)\s+([^\s()]+)")


def atomic_stack_prompt(goal: str, scene_blocks: list[str], identity: dict | None) -> str:
    """A 3-block ``"Stack A B C"`` (top -> bottom) prompt for an atomic-skill goal, which has
    no tower (the checkpoints only saw stack-3 prompts). ``(on X Y)`` keeps its pair as
    ``Stack X Y R``; a flip / rotate / place-on-table target T goes in the middle,
    ``Stack R1 T R2``. The R blocks are other scene blocks, drawn with a seed from the goal
    and scene so every checkpoint sees the same prompt for an episode.

    Args:
        goal: The episode's PDDL goal (rendered names when ``identity`` is given).
        scene_blocks: The episode's object names (source names; non-blocks are dropped).
        identity: ``BlockIdentity.to_dict()`` to label blocks by glyph / colour, or None.
    """
    to_source: dict[str, str] = (identity or {}).get("to_source") or {}

    def label_source(src: str) -> str:
        glyph = ((identity or {}).get("glyphs") or {}).get(src)
        if glyph:
            return str(glyph).upper()
        color = ((identity or {}).get("colors") or {}).get(src)
        return str(color) if color else _stack_block_label(src, None)

    pair = _ON_RE.search(goal)
    target = _TARGET_RE.search(goal)
    used: list[str] = list(pair.groups()) if pair else [target.group(1)] if target else []
    used_src = {to_source.get(t, t) for t in used}
    others = sorted(b for b in scene_blocks if b.startswith("block_") and b not in used_src)
    rng = random.Random(zlib.crc32(f"{goal}|{','.join(sorted(scene_blocks))}".encode()))
    extra = [label_source(b) for b in rng.sample(others, min(3 - len(used), len(others)))]
    labels = [_stack_block_label(t, identity) for t in used]
    if len(labels) == 2:
        tower = labels + extra
    elif labels:
        tower = extra[:1] + labels + extra[1:]
    else:
        tower = extra
    return "Stack " + " ".join(tower)


_SUBTASK_RE = re.compile(r"^(?P<lang>.*?)\s+at\s+(?P<x>-?\d+),\s*(?P<y>-?\d+)$")


def hl_command_text(subtask: str) -> str:
    """Subtask text ``"pick at 405, 203"`` -> the HL command format ``"pick 405,203"`` (the inverse
    of :func:`oracle_subtask`), which the eval's collision monitor parses; anything else as is."""
    m = _SUBTASK_RE.match(subtask.strip())
    if m is None:
        return subtask.strip()
    return f"{m['lang']} {int(m['x'])},{int(m['y'])}"


def subtask_heatmap(subtask: str, sigma_px: float = 6.0) -> np.ndarray:
    """``HEATMAP_HW`` float32 Gaussian at the subtask's ``x, y``; zeros if it has none."""
    hm = np.zeros(HEATMAP_HW, dtype=np.float32)
    xy = parse_oracle_action(subtask)[1] if subtask else None
    if xy is None:
        return hm
    h, w = HEATMAP_HW
    sx, sy = w / SUBTASK_FRAME_WH[0], h / SUBTASK_FRAME_WH[1]
    cols = (np.arange(w, dtype=np.float32) + 0.5) / sx - 0.5
    rows = (np.arange(h, dtype=np.float32) + 0.5) / sy - 0.5
    d2 = (cols[None, :] - float(xy[0])) ** 2 + (rows[:, None] - float(xy[1])) ** 2
    return np.exp(-d2 / (2.0 * sigma_px**2)).astype(np.float32)


class Pi05BlocksTableObsTransform(BaseObsTransform):
    """pi05 inputs from one env's observation; the prompt is built from that env's queue setup."""

    def __init__(
        self,
        per_env_setup: SetupSource,
        replay_block_identity: bool = True,
        external_cam: str = "front_camera",
        wrist_cam: str = "gripper_camera",
        arm_joints: int = 7,
    ) -> None:
        """
        Args:
            per_env_setup: ``(env_index) -> setup`` (``PromptResolver.setup_for_env``).
            replay_block_identity: Mirrors ``--replay_block_identity``: prompt with the
                recorded (rendered) goal and identities, else the source block names.
            external_cam: ToyBlocks camera feeding ``observation/image``.
            wrist_cam: ToyBlocks camera feeding ``observation/wrist_image``.
            arm_joints: Arm joints in ``joint_pos``; the next joint is the gripper.
        """
        self._per_env_setup = per_env_setup
        self._replay_block_identity = replay_block_identity
        self.external_cam = external_cam
        self.wrist_cam = wrist_cam
        self.arm_joints = arm_joints
        self._env_indices: list[int] = [0]
        self._last_subtask: dict[int, str] = {}

    def _prompt_for_env(self, env_index: int) -> str:
        setup = self._per_env_setup(env_index)
        if setup is None:
            # Unscored filler (no episode for its cube-scale slot, or the queue drained):
            # the eval holds the env still and drops its actions, so any prompt will do.
            return ""
        use_identity = self._replay_block_identity and bool(setup.get("policy_pddl_goal"))
        goal = policy_goal(setup, self._replay_block_identity) or ""
        identity = setup.get("block_identity") if use_identity else None
        if len(_ON_RE.findall(goal)) < 2:  # atomic goal: no 3-block tower to prompt with
            return atomic_stack_prompt(goal, list(setup.get("objects") or {}), identity)
        prompt = pddl_goal_to_stack_prompt(goal, identity)
        if not prompt:
            raise ValueError(f"pi05 prompt: no block tower in env {env_index}'s goal {goal!r}")
        return prompt

    def transform(self, obs: dict[str, Any]) -> dict[str, Any]:
        joint_pos = np.asarray(self.get_joint_pos(obs), dtype=np.float32)
        raw_env = obs.get("hl_env_index")
        env_indices = np.asarray(raw_env).reshape(-1) if raw_env is not None else np.arange(1)
        self._env_indices = [int(i) for i in env_indices]
        state = np.concatenate(
            [
                joint_pos[..., : self.arm_joints],
                joint_pos[..., self.arm_joints : self.arm_joints + 1],
            ],
            axis=-1,
        )
        subtasks = self._oracle_subtasks(obs)
        if joint_pos.ndim == 1:  # one env per request (--unbatched)
            out: dict[str, Any] = {
                "observation/image": self.process_image(*self._native(obs, self.external_cam)),
                "observation/wrist_image": self.process_image(*self._native(obs, self.wrist_cam)),
                "observation/state": state,
                "prompt": self._prompt_for_env(self._env_indices[0]),
            }
            if subtasks is not None:
                out["subtask"] = subtasks[0]
            return out
        out = {
            "observation/image": self._native_batch(obs, self.external_cam),
            "observation/wrist_image": self._native_batch(obs, self.wrist_cam),
            "observation/state": state,
            "prompt": [self._prompt_for_env(i) for i in self._env_indices],
        }
        if subtasks is not None:
            out["subtask"] = subtasks
        return out

    def _oracle_subtasks(self, obs: dict[str, Any]) -> list[str] | None:
        """This request's envs' oracle commands as subtask text, or None without ``--use_oracle``."""
        names = obs.get("oracle_task_name")
        if names is None:
            return None
        names = [str(n) for n in np.asarray(names).reshape(-1)]
        if len(names) != len(self._env_indices):  # all envs' names on a one-env request
            names = [names[i] for i in self._env_indices]
        return [oracle_subtask(n) for n in names]

    def _native_batch(self, obs: dict[str, Any], camera: str) -> np.ndarray:
        """(B, H, W, 3) uint8 frames at native size (``process_image`` per env, RGBA / dtype only)."""
        images = self.get_image(obs, camera)
        size = (int(images.shape[1]), int(images.shape[2]))
        return np.stack([self.process_image(image, size) for image in images])

    def _native(self, obs: dict[str, Any], camera: str) -> tuple[np.ndarray, tuple[int, int]]:
        """The camera frame and its own size, so ``process_image`` only fixes RGBA / dtype."""
        image = self.get_image(obs, camera)
        return image, (int(image.shape[0]), int(image.shape[1]))

    def action_postprocess(self, result: dict[str, Any]) -> dict[str, Any]:
        batched = np.ndim(result["actions"]) == 3  # (T, B, D) from a batched request
        # Gripper (dim 7): pi05 is trained on action.gripper_position (0 open, 1 close); the env's
        # BinaryJointAction closes on a negative command, so binarize like ManiFlow does.
        actions = np.array(result["actions"], dtype=np.float32)
        actions[..., 7] = np.where(np.round(np.clip(actions[..., 7], 0, 1)) > 0.5, -1.0, 1.0)
        # pd_mode (dim 8, if any) is ignored: the eval stays in its one gain profile.
        result["actions"] = actions[..., :8]
        raw = result.get("subtask")
        if isinstance(raw, str):
            subtasks = [raw]
        else:
            subtasks = [str(s) for s in raw] if raw is not None else []
        subtasks += [""] * (len(self._env_indices) - len(subtasks))
        for env_index, subtask in zip(self._env_indices, subtasks):
            if subtask != self._last_subtask.get(env_index):
                self._last_subtask[env_index] = subtask
                print(f"[INFO]: pi05 env {env_index} subtask: {subtask!r}", flush=True)
        # (T, [B,] ...) like the actions, so the chunk broker slices them per step.
        steps = int(np.asarray(result["actions"]).shape[0])
        commands = [hl_command_text(s) for s in subtasks]
        texts = np.asarray(commands if batched else commands[0])
        heatmaps = np.stack([subtask_heatmap(s) for s in subtasks])
        if not batched:
            heatmaps = heatmaps[0]
        result["hl_model_text"] = np.repeat(texts[None], steps, axis=0)
        result["hl_model_heatmap"] = np.repeat(heatmaps[None], steps, axis=0)
        return result

    def reset_envs(self, env_ids: Any) -> None:
        for env_idx in np.asarray(env_ids.cpu() if hasattr(env_ids, "cpu") else env_ids).reshape(
            -1
        ):
            self._last_subtask.pop(int(env_idx), None)
