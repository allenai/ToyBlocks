"""The eval oracle: :class:`~toyblocks.eval.oracle.hl_policy.OracleHighLevelPolicy` with
place->pick recovery, settle-gated step completion and re-planning when the world drifts."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from toyblocks.eval.oracle import live_state as ls
from toyblocks.eval.oracle.hl_policy import (
    _CUBE_SIDE,
    _EVALUABLE_PREDICATES,
    _MIN_CLEARANCE,
    OracleHighLevelPolicy,
    _pixel_to_plane,
)

# Shared with the runtime success gate so the oracle's "settled" notion and
# the PDDL goal success gate agree (see pddl_goal_tensor_conversions.py).
from toyblocks.tamp.blocks.pddl_goal_tensor_conversions import _SETTLED_ANG_VEL, _SETTLED_LIN_VEL

logger = logging.getLogger(__name__)


class OraclePlanStuck(RuntimeError):
    """One env's recovering oracle hit the place->pick cap for a plan step.

    This is a per-env outcome (the policy keeps missing the placement), not a
    broken oracle. :class:`OracleHLController` marks that env stuck and the
    eval harness ends the episode (driving oracle) or keeps the last overlay
    (comparison). It must not abort ``evaluate.py``.
    """


class RecoveringOracleHLPolicy(OracleHighLevelPolicy):
    """The oracle the eval harness runs: :class:`OracleHighLevelPolicy` plus recovery.

    The base oracle never leaves the 'place' phase until on/on_table holds, so a
    dropped/failed placement stalls forever. We re-pick the same object.

    We also defer plan advancement (and therefore 'done') for pnp steps until
    the placed block is actually released *and* settled: the base commits the
    moment the pose-only ``on``/``on_table`` effect holds, which is true while
    the block is still grasped/hovering, so a fall-off at the final step would
    otherwise latch 'done' instead of being retried. A flip / rotate step likewise waits
    until the block is at rest and the hand has lifted clear (see ``_SKILL_LIFT``), as
    datagen's label switch after the skill's retract, instead of committing the moment
    ``ori_of`` holds mid-skill.

    The plan's last action also gets checkable effects: FF prints the state before
    each action but none after the last, so upstream gave it none and it could never
    complete. For a plain-conjunction goal they are the goal literals still false
    before it (other goals end in FF's ``REACH-GOAL``, which already has a state).

    With ``replan``, the current step's preconditions are re-checked on the live sim
    (pick block and place target clear; a rotated / flipped block on the table, in the
    step's start or end orientation; at a flip / rotate step's start, also datagen's
    reach / clearance rules on the live poses): at
    every step boundary, and every ``_DRIFT_CHECK_EVERY`` ticks while
    picking or rotating / flipping (a skill that never completes has no boundary; two
    consecutive failing checks are needed there, and the place phase is skipped
    because the held block hovers over its target). A pick is never re-planned away
    (pick -> push): with the block in the closed gripper it is placed on a free table
    spot, then the step restarts at its boundary (re-planning there if still drifted);
    with an empty gripper the pick goes on. When the world has drifted from
    the plan, FF re-plans from the plan's expected state with
    ``on``/``on_table``/``clear``/``ori_of`` read off the sim and the flip / rotate
    feasibility facts (``cant_flip``, ``cant_rotate``, ``*_obstructs``) derived from the live
    poses by datagen's rules, at most
    ``max_replans`` times per episode.
    """

    _PLACE_SETTLE_STEPS = 20
    # Cap on place->pick reverts for a single plan step. Recovery is meant to
    # absorb an occasional dropped placement, not to loop: without a cap a
    # chronically-misplacing policy re-picks forever, the episode runs to the
    # episode_length_s timeout, and the result reads as a plain failure with no
    # indication the oracle was stuck.
    _MAX_PLACE_RECOVERIES = 5
    _DRIFT_CHECK_EVERY = 10  # ticks between mid-step drift checks
    # ``ll_place_gate``: longest a released, settled place waits for the LL to end it.
    _LL_PLACE_WAIT_CAP = 75  # ticks (3 s at 25 Hz)
    # ... and a push_align whose effect holds waits for the LL to end its align (training
    # aligns take 6-9 s, and the effect can hold from the end of the push).
    _LL_ALIGN_WAIT_CAP = 250  # ticks (10 s at 25 Hz)
    # A flip / rotate step completes once its ori_of effect holds, the block is at rest and
    # the hand has lifted this far above its lowest point (TCP height over the block) in
    # the step, for _SKILL_CLEAR_TICKS ticks in a row. Datagen switches the label after the
    # skill's retract (+5 cm) and a 3-tick hold, with the fingers still closed after a flip
    # (only rotate reopens them); training data: hand 4.5 cm (median) above its low point
    # at the switch. Without it the next instruction arrives mid-flip. A rotate also waits
    # for the gripper to open, as datagen's rotate reopens it before the switch.
    _SKILL_LIFT = 0.03  # m
    _SKILL_CLEAR_TICKS = 5
    _SKILL_WAIT_CAP = 75  # ticks with the effect holding before advancing anyway

    def __init__(
        self, *args: Any, replan: bool = False, max_replans: int = 3, **kwargs: Any
    ) -> None:
        # Set before super().__init__, which plans (and so calls the overrides below).
        self._domain_file = kwargs["domain_file"]
        self._problem_text = Path(kwargs["problem_file"]).read_text()
        self._goal_literals = ls.flat_goal_literals(self._problem_text)
        self._ff_states: list[set[str]] = []
        self._step_ff_idx: list[int] = []  # plan step -> its FF step index (1-based)
        self._replan_enabled = bool(replan)
        self._max_replans = int(max_replans)
        self.replans = 0
        self._eval_errors_logged: set[tuple[str, str]] = set()
        self._ticks: dict[int, int] = {}
        self._drift_pending: dict[int, str] = {}  # env -> drift seen once mid-step
        self._forced_place: set[int] = set()  # envs putting a drifted pick's block on the table
        self._budget_logged: set[tuple[int, int]] = set()
        # Flip / rotate completion gate, per env (reset at every step change).
        self._skill_low: dict[int, float] = {}  # lowest TCP height over the block this step
        self._skill_clear: dict[int, int] = {}  # consecutive ticks the gate passed
        self._skill_wait: dict[int, int] = {}  # ticks the step's effect held
        self._skill_gate_seen = False  # _advance ran for the current tick
        self._ready = False
        self._replanning = False
        super().__init__(*args, **kwargs)
        # _EnvState uses __slots__, so these counters can't live there.
        self._place_settle_steps: dict[int, int] = {}
        self._place_recoveries: dict[tuple[int, int], int] = {}
        # The demonstration's "place on table" target pixel (set by the
        # controller from the episode's recorded goal.position). A table
        # placement's plan step names no spot, so without it upstream samples
        # a random free one the LL never saw in training.
        self.demo_place_on_table_px: tuple[int, int] | None = None
        # With a play-mode LL (one that ends each skill itself with a -1), a released,
        # settled place also waits for the LL to end it before the plan advances: in
        # training the next 'pick' starts only after the release *and* the post-release
        # lift, so a 'pick' issued at the release pose makes the LL re-grasp the block
        # it just placed (or close on air). Set by the controller; capped at
        # _LL_PLACE_WAIT_CAP ticks so an LL that never ends the place cannot stall.
        self.ll_place_gate = False
        self._ll_place_done = False
        self._ll_place_wait = 0
        # Likewise a push_align step has two LL skills, as pick / place: datagen labels
        # 'push' then 'align' (both 'push' after lang_action_rename), each ended by a -1.
        # The LL's -1s on the current push_align step (0: push, 1: align, 2: align ended).
        self._ll_push_ends = 0
        # Per push_align step: the block's xy distance (m) from datagen's staging point
        # when the LL ended the push (datagen's push policy targets it to ~3 cm).
        self.push_stage_dists: list[float] = []
        self._ready = True

    def notify_ll_place_done(self) -> None:
        """The LL ended the current place (its -1 after the release, and any post-place lift)."""
        self._ll_place_done = True

    def notify_ll_push_end(self) -> None:
        """The LL ended the current push_align step's push (first -1) or align (second)."""
        if self._ll_push_ends == 0:
            from toyblocks.vecgen.symbolic.sides import push_plan

            step = self._plan[self._env_states[0].plan_idx]
            a, b = step["hl_args"][1], step["hl_args"][2]
            pa, pb = (self._simulator.get_pose(n, env_idx=0, local=True).float() for n in (a, b))
            sa, sb = (
                torch.tensor(self._simulator.get_rigid_object(n).get_size(), device=pa.device)
                for n in (a, b)
            )
            side = step["hl_action"].removeprefix("push_align_")
            stage = push_plan(pa, pb, sa, sb, side)["stage"]
            self.push_stage_dists.append(float((pa[:2] - stage[:2]).norm()))
        self._ll_push_ends += 1

    def in_push_phase(self) -> bool:
        """With ll_place_gate, on a push_align step whose push the LL has not ended yet."""
        st = self._env_states[0]
        return (
            self.ll_place_gate
            and st.plan_idx < len(self._plan)
            and self._plan[st.plan_idx]["hl_action"].startswith("push_align_")
            and self._ll_push_ends == 0
        )

    def _format_push_align(self, step: dict[str, Any], env_idx: int) -> str:
        """As datagen: ``push <side> ...`` until the LL ends the push, then ``align <side> ...``."""
        text = super()._format_push_align(step, env_idx)
        return "align" + text.removeprefix("push") if self._ll_push_ends else text

    def _sample_table_placement(self, env_idx: int) -> tuple[int, int]:
        demo = self.demo_place_on_table_px
        st = self._env_states[env_idx]
        if (
            st.cached_table_pixel is None
            and demo is not None
            and self._demo_spot_free(demo, env_idx)
            and (not self.rotate_clearance or self._pixel_rotate_clear(demo, env_idx))
        ):
            st.cached_table_pixel = demo  # cached per step like a sampled spot
        return super()._sample_table_placement(env_idx)

    def _format_pnp(self, step: dict[str, Any], env_idx: int) -> str:
        if env_idx not in self._forced_place:
            return super()._format_pnp(step, env_idx)
        if self._include_coords:
            u, v = self._sample_table_placement(env_idx)
            return f"place on table {u},{v}"
        return "place on table"

    def _demo_spot_free(self, px: tuple[int, int], env_idx: int) -> bool:
        """Whether the demo's table spot is in the front image and ``_MIN_CLEARANCE`` from
        every block but the held one. The demo pixel is the episode's *first* table
        placement, reused for every later one: once a block sits there (an earlier place
        put it there, or the scene diverged from the demo), sending the next block to it
        stacks the two, and every retry re-sends it to the same spot."""
        _, _, cx, cy = self._intrinsics
        if not (0 <= px[0] < 2 * cx and 0 <= px[1] < 2 * cy):
            return False
        pt = _pixel_to_plane(px, self._table_block_z(), self._cam_pos, self._cam_R_cw, self._intrinsics)
        if pt is None:
            return False
        st = self._env_states[env_idx]
        held = self._pick_object(self._plan[st.plan_idx]) if st.plan_idx < len(self._plan) else ""
        return all(
            float(np.linalg.norm(c[:2] - pt[:2])) > _MIN_CLEARANCE
            for name, c in self._block_centres(env_idx).items()
            if name != held
        )

    # -- plan bookkeeping (called from upstream _compute_plan) -------------------
    def _parse_ff_states(self, raw_output: str) -> list[set[str]]:
        self._ff_states = OracleHighLevelPolicy._parse_ff_states(raw_output)
        return self._ff_states

    def _compute_effect_predicates(
        self, ff_states: list, step_ff_idx: int, **kwargs: Any
    ) -> list[dict]:
        self._step_ff_idx.append(step_ff_idx)
        # kwargs: TAMP's goal_props, the goal the last step is checked against.
        effects = super()._compute_effect_predicates(ff_states, step_ff_idx, **kwargs)
        if effects or not ff_states or step_ff_idx != len(ff_states):
            return effects
        # The plan's last action: FF printed no state after it.
        before = {ls.norm_fact(p) for p in ff_states[-1]}
        effects = [
            {"name": n, "args": list(a), "prop_str": ls.fact(n, a)}
            for n, a in self._goal_literals
            if n in _EVALUABLE_PREDICATES and ls.fact(n, a) not in before
        ]
        if not effects:
            logger.warning(
                "[OracleHL] the plan's last action has no checkable effects (goal is not a "
                "plain conjunction of %s literals); it cannot complete on its own",
                sorted(_EVALUABLE_PREDICATES),
            )
        return effects

    def _expected_state(self, plan_idx: int) -> set[str]:
        """The plan's symbolic state before step ``plan_idx`` (FF's printed state)."""
        return {ls.norm_fact(p) for p in self._ff_states[self._step_ff_idx[plan_idx] - 1]}

    # -- re-planning when the world drifts from the plan -------------------------
    def get_current_high_level_action(self, env_idx: int = 0) -> str:
        if self._ready and self._replan_enabled:
            n = self._ticks.get(env_idx, 0) + 1
            self._ticks[env_idx] = n
            phase = self._env_states[env_idx].phase
            if phase in ("pick", "active") and n % self._DRIFT_CHECK_EVERY == 0:
                self._replan_if_drifted(env_idx, confirm=True)
        return super().get_current_high_level_action(env_idx)

    def _set_phase_for_current_action(self, env_idx: int) -> None:
        super()._set_phase_for_current_action(env_idx)
        self._forced_place.discard(env_idx)
        self._skill_low.pop(env_idx, None)
        self._skill_clear.pop(env_idx, None)
        self._skill_wait.pop(env_idx, None)
        if self._ready and self._replan_enabled and not self._replanning:
            self._drift_pending.pop(env_idx, None)
            self._replan_if_drifted(env_idx)

    def _replan_if_drifted(self, env_idx: int, confirm: bool = False) -> None:
        """Re-plan when the current step's preconditions fail on the live sim.

        ``confirm``: only on the second consecutive failing check (mid-step checks).
        """
        st = self._env_states[env_idx]
        if st.plan_idx >= len(self._plan) or not self._ff_states:
            return
        step = self._plan[st.plan_idx]
        expected = self._expected_state(st.plan_idx)
        blocks, table = ls.blocks_and_table(expected)
        sim = self._simulator
        live = ls.read_live_state(sim.base_env, sim.env_index, blocks)
        action = step["hl_action"]
        target = self._place_target(step) if self._is_pnp_action(action) else None
        args = step["hl_args"]  # rotate / reorient: robot, block, direction, from, to, table
        faces = (args[3], args[4]) if self._is_skill_action(action) and len(args) > 4 else None
        why = ls.step_violations(action, self._pick_object(step), target, live, faces)
        derived = None
        if faces and not why and not confirm:
            # Step start: datagen's flip / rotate clearance where the blocks stand now (the
            # previous place may have set the block against a neighbour or out of reach).
            # Not mid-step, where the hand is on the block.
            derived = self._live_derived_facts(blocks)
            why = ls.skill_blockers(action, args[1], args[2], derived or ())
        if not why:
            self._drift_pending.pop(env_idx, None)
            return
        desc = f"step {st.plan_idx} {action} {step['hl_args']}: {'; '.join(why)}"
        if confirm and self._drift_pending.get(env_idx) != desc:
            self._drift_pending[env_idx] = desc
            return
        self._drift_pending.pop(env_idx, None)
        if self.replans >= self._max_replans:
            if (env_idx, st.plan_idx) not in self._budget_logged:
                self._budget_logged.add((env_idx, st.plan_idx))
                logger.warning(
                    "[OracleHL] world drifted from the plan at %s, but the re-plan budget "
                    "(%d) is spent; keeping the plan", desc, self._max_replans,
                )
            return
        if confirm and st.phase == "pick":
            # Mid-pick: no re-plan (pick -> push). Block in the closed gripper (the lift test
            # skipped, as in 'place'): put it down on a free table spot; else keep picking.
            st.phase = "place"
            if not self._is_object_grasped(env_idx):
                st.phase = "pick"
                return
            st.cached_table_pixel = None
            self._forced_place.add(env_idx)
            logger.warning("[OracleHL] world drifted from the plan at %s mid-pick -> placing the held block on the table", desc)
            return
        self.replans += 1
        gripper = next(
            (ls.parse_fact(f)[1][0] for f in expected if f.startswith("(handempty ")), "robot"
        )
        if derived is None:
            derived = self._live_derived_facts(blocks)
        init = ls.corrected_init(expected, live, table, gripper, derived)
        old = (self._plan, self._ff_states, self._step_ff_idx)
        self._plan, self._ff_states, self._step_ff_idx = [], [], []
        # FF prints no plan for a goal that already holds ("simplified to TRUE"), which
        # upstream reads as a failure: the drifted world may simply be done.
        if not (self._goal_literals and {ls.fact(n, a) for n, a in self._goal_literals} <= set(init)):
            fd, path = tempfile.mkstemp(suffix=".pddl", prefix="oracle_replan_")
            with os.fdopen(fd, "w") as fh:
                fh.write(ls.replace_init(self._problem_text, init))
            try:
                self._compute_plan(self._domain_file, path)
            except Exception as exc:
                if "simplified to TRUE" not in str(exc):
                    self._plan, self._ff_states, self._step_ff_idx = old
                    logger.error(
                        "[OracleHL] re-plan after %s failed (%r); keeping the plan", desc, exc
                    )
                    return
                self._plan, self._ff_states, self._step_ff_idx = [], [], []
            finally:
                os.unlink(path)
        logger.warning(
            "[OracleHL] world drifted from the plan at %s -> re-planned from the live "
            "state (%d/%d): %s", desc, self.replans, self._max_replans,
            [f"{s['hl_action']} {' '.join(s['hl_args'])}" for s in self._plan],
        )
        st.plan_idx = 0
        self._place_recoveries.clear()
        self._place_settle_steps[env_idx] = 0
        self._replanning = True
        try:
            self._set_phase_for_current_action(env_idx)
        finally:
            self._replanning = False

    def _live_derived_facts(self, blocks: list[str]) -> list[str] | None:
        """``cant_flip`` / ``cant_rotate`` / ``*_obstructs`` for ``blocks`` where they stand now,
        by vecgen datagen's own rules; None (keep the plan's) when a pose cannot be read."""
        from toyblocks.vecgen.symbolic.derived import derived_facts

        try:
            poses = torch.stack(
                [self._simulator.get_pose(b, local=True).float().cpu() for b in blocks]
            )
            side = _CUBE_SIDE * float(self._simulator.env_profile.get_cube_scale(0))
        except Exception as exc:
            logger.warning(
                "[OracleHL] cannot read the live block poses (%r); keeping the plan's "
                "geometric facts for the re-plan",
                exc,
            )
            return None
        if not bool(torch.isfinite(poses).all()):
            return None
        sizes = torch.full((1, len(blocks), 3), side)
        return [ls.fact(f.pred, f.args) for f in derived_facts(list(blocks), poses[None], sizes)[0]]

    def _placement_stable(self, env_idx: int) -> bool:
        """True when the current pnp step's block is released and at rest."""
        st = self._env_states[env_idx]
        if st.plan_idx >= len(self._plan):
            return True
        step = self._plan[st.plan_idx]
        obj = self._pick_object(step)
        if not obj:
            return True
        if self._is_object_grasped(env_idx):
            return False
        vel = self._simulator.get_velocity(obj, env_idx=env_idx)
        lin = float(torch.linalg.norm(vel[:3]).item())
        ang = float(torch.linalg.norm(vel[3:]).item())
        return lin <= _SETTLED_LIN_VEL and ang <= _SETTLED_ANG_VEL

    @staticmethod
    def _is_skill_action(action: str) -> bool:
        return action in ("reorient", "rotate")

    def _hand_height(self, env_idx: int) -> float | None:
        """TCP height above the current step's block (world z), or None if unreadable."""
        st = self._env_states[env_idx]
        obj = self._pick_object(self._plan[st.plan_idx])
        robot = self._get_robot()
        ee_world_pos = getattr(robot, "ee_world_pos", None)
        if not obj or ee_world_pos is None:
            return None
        try:
            tcp_z = float(ee_world_pos()[2])
            obj_z = float(self._simulator.get_pose(obj, env_idx=env_idx, local=False)[2])
        except Exception:
            return None
        return tcp_z - obj_z

    def _gripper_released(self, env_idx: int) -> bool:
        """True when the gripper is open; True as well when it cannot be read."""
        robot = self._get_robot()
        try:
            return bool(robot._gripper_open[env_idx].item())
        except Exception:
            return True

    def _skill_done(self, env_idx: int) -> bool:
        """Gate a flip / rotate step whose ori_of effect holds this tick (see _SKILL_LIFT)."""
        self._skill_gate_seen = True
        st = self._env_states[env_idx]
        obj = self._pick_object(self._plan[st.plan_idx])
        h = self._hand_height(env_idx)
        low = self._skill_low.get(env_idx)
        lifted = h is not None and low is not None and h - low >= self._SKILL_LIFT
        at_rest = False
        rotate = self._plan[st.plan_idx]["hl_action"] == "rotate"
        if lifted and obj and (not rotate or self._gripper_released(env_idx)):
            vel = self._simulator.get_velocity(obj, env_idx=env_idx)
            at_rest = (
                float(torch.linalg.norm(vel[:3]).item()) <= _SETTLED_LIN_VEL
                and float(torch.linalg.norm(vel[3:]).item()) <= _SETTLED_ANG_VEL
            )
        clear = self._skill_clear.get(env_idx, 0) + 1 if at_rest else 0
        wait = self._skill_wait.get(env_idx, 0) + 1
        self._skill_clear[env_idx], self._skill_wait[env_idx] = clear, wait
        if clear >= self._SKILL_CLEAR_TICKS:
            return True
        if wait > self._SKILL_WAIT_CAP:
            logger.info(
                "[OracleHL][env%d] %s step %d: block not at rest with the hand lifted clear (and, "
                "for a rotate, the gripper open) "
                "within %d ticks of reaching its orientation; advancing",
                env_idx,
                self._plan[st.plan_idx]["hl_action"],
                st.plan_idx,
                self._SKILL_WAIT_CAP,
            )
            return True
        return False

    def _advance(self, env_idx: int) -> None:
        # Defer pnp completion (and reaching 'done') until the just-placed
        # block is released + settled. Upstream calls _advance only after the
        # pose-on effect already holds, so this delays *only* the commit.
        st = self._env_states[env_idx]
        if st.plan_idx < len(self._plan):
            step = self._plan[st.plan_idx]
            if self._is_pnp_action(step["hl_action"]) and not self._placement_stable(env_idx):
                return
            # Likewise a flip / rotate: its ori_of holds mid-skill (block in the fingers).
            if self._is_skill_action(step["hl_action"]) and not self._skill_done(env_idx):
                return
            if self._is_pnp_action(step["hl_action"]) and self.ll_place_gate and not self._ll_place_done:
                self._ll_place_wait += 1
                if self._ll_place_wait <= self._LL_PLACE_WAIT_CAP:
                    return
                logger.info(
                    "[OracleHL][env%d] LL did not end the place within %d ticks; advancing",
                    env_idx,
                    self._LL_PLACE_WAIT_CAP,
                )
            # A push_align step advances once the LL ends its align, as a place.
            push_align = step["hl_action"].startswith("push_align_")
            if push_align and self.ll_place_gate and self._ll_push_ends < 2:
                self._ll_place_wait += 1
                if self._ll_place_wait <= self._LL_ALIGN_WAIT_CAP:
                    return
                logger.info(
                    "[OracleHL][env%d] LL did not end the align within %d ticks; advancing",
                    env_idx,
                    self._LL_ALIGN_WAIT_CAP,
                )
        prev_idx = st.plan_idx
        super()._advance(env_idx)
        if st.plan_idx != prev_idx:
            self._ll_place_done = False
            self._ll_place_wait = 0
            self._ll_push_ends = 0

    def _update_phase(self, env_idx: int) -> None:
        if env_idx in self._forced_place:
            # A drifted pick's block going to the table: on release (and the LL's end of the
            # place, with ll_place_gate) restart the step, which re-plans if still drifted.
            if self._is_object_grasped(env_idx):
                return
            if self.ll_place_gate and not self._ll_place_done:
                self._ll_place_wait += 1
                if self._ll_place_wait <= self._LL_PLACE_WAIT_CAP:
                    return
            self._ll_place_done = False
            self._ll_place_wait = 0
            print(f"[OracleHL][env{env_idx}] held block placed on the table -> restarting the step")
            self._set_phase_for_current_action(env_idx)
            return
        prev_idx = self._env_states[env_idx].plan_idx
        skill = prev_idx < len(self._plan) and self._is_skill_action(self._plan[prev_idx]["hl_action"])
        if skill:  # track the hand's lowest point over the block during the step
            h = self._hand_height(env_idx)
            if h is not None:
                self._skill_low[env_idx] = min(h, self._skill_low.get(env_idx, h))
        self._skill_gate_seen = False
        super()._update_phase(env_idx)
        if skill and not self._skill_gate_seen:  # the effect did not hold: streak broken
            self._skill_clear.pop(env_idx, None)
        st = self._env_states[env_idx]
        if st.plan_idx != prev_idx or st.phase != "place":
            self._place_settle_steps[env_idx] = 0
            return
        # Still placing the same step: count steps the object is released/lost.
        if self._is_object_grasped(env_idx):
            self._place_settle_steps[env_idx] = 0
            return
        # Released but held in 'place' because _advance was deferred: if the
        # pose-on effect still holds the block is on target and merely
        # settling, so wait (don't count toward a false re-pick).
        if self._evaluate_effect_predicates(env_idx):
            self._place_settle_steps[env_idx] = 0
            return
        n = self._place_settle_steps.get(env_idx, 0) + 1
        self._place_settle_steps[env_idx] = n
        if n > self._PLACE_SETTLE_STEPS:
            key = (env_idx, st.plan_idx)
            attempts = self._place_recoveries.get(key, 0) + 1
            if attempts > self._MAX_PLACE_RECOVERIES:
                raise OraclePlanStuck(
                    f"[OracleHL][env{env_idx}] placement for plan step "
                    f"{st.plan_idx} failed {attempts - 1} times in a row"
                )
            self._place_recoveries[key] = attempts
            st.phase = "pick"
            st.pick_phase_steps = 0
            st.pick_init_z = self._get_pick_object_z(env_idx)  # wherever it landed
            st.cached_table_pixel = None
            self._place_settle_steps[env_idx] = 0
            self._ll_place_done = False  # that LL place end belonged to the failed placement
            self._ll_place_wait = 0
            print(
                f"[OracleHL][env{env_idx}] placement failed (object released, "
                f"effects unmet) -> reverting to 'pick' "
                f"(attempt {attempts}/{self._MAX_PLACE_RECOVERIES})"
            )


def make_oracle(
    *,
    domain_file: str,
    problem_file: str,
    simulator: Any,
    scene: Any,
    action_config_path: str | None = None,
    include_coords: bool = True,
    replan: bool = False,
    max_replans: int = 3,
) -> RecoveringOracleHLPolicy:
    """A single-env :class:`RecoveringOracleHLPolicy`."""
    return RecoveringOracleHLPolicy(
        domain_file=domain_file,
        problem_file=problem_file,
        simulator=simulator,
        scene=scene,
        n_envs=1,
        action_config_path=action_config_path,
        include_coords=include_coords,
        replan=replan,
        max_replans=max_replans,
    )
