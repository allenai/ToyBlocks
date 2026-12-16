"""cuRobo-v1-style world-collision handling for the pool's IK and trajopt solver configs.

Ported from TAMP's ``tmp3.Backends.Curobo.motion_gen.apply_v1_world_collision_configs``
(same ``TMP3_IK_WORLD`` / ``TMP3_IK_ACT`` / ``TMP3_TRAJOPT_WORLD`` environment switches).
"""

from __future__ import annotations

import os
from typing import Any

from curobo._src.solver.solver_ik import IKSolverCfg


def apply_v1_world_collision_configs(
    planner_cfg: Any,
    robot: Any,
    device_cfg: Any,
    self_collision_check: bool,
    random_seed: int | None = None,
    ik_optimizer_configs: list[Any] | None = None,
) -> None:
    """Rebuild ``planner_cfg``'s IK and trajectory-optimization solver configs cuRobo-v1 style.

    cuRobo v1 handled world collision in IK as a soft cost (its IK task config has no
    constraint section; weight 5000, activation 0.01), so a goal a few millimetres into a
    neighbouring obstacle still produced an IK solution and trajectory optimization decided
    feasibility. v2 makes it a hard IK constraint (and an IK success criterion), which fails
    grasp / place goals that v1 planned. TMP3_IK_WORLD=cost (default) rebuilds the IK config
    v1-style; TMP3_IK_WORLD=constraint keeps the v2 default. TMP3_IK_ACT overrides the IK
    collision activation distance (default 0.01 for cost mode). Likewise v1's trajopt config
    kept world collision as a swept cost (weight 1e5, activation 0.025) with no hard
    constraint; TMP3_TRAJOPT_WORLD=cost (default) rebuilds it, =constraint keeps v2's.
    Applied to both the pool's batch planner and its single fallback planner.
    """
    from curobo._src.solver.solver_core_cfg import get_task_configs_path
    from curobo._src.solver.solver_trajopt import TrajOptSolverCfg
    from curobo._src.util.config_io import join_path, resolve_config

    seed_kwargs: dict[str, Any] = {} if random_seed is None else {"random_seed": int(random_seed)}
    ik_world = os.environ.get("TMP3_IK_WORLD", "cost").strip().lower()
    ik_act = os.environ.get("TMP3_IK_ACT", "").strip()
    if ik_world == "cost" or ik_act:

        def _ik_task_cfg(name: str) -> dict[str, Any]:
            cfg_dict = resolve_config(join_path(get_task_configs_path(), name))
            if ik_world == "cost":
                scene_cfg = (
                    cfg_dict["rollout"].get("constraint_cfg", {}).pop("scene_collision_cfg", None)
                )
                if scene_cfg is not None:
                    cfg_dict["rollout"].setdefault("cost_cfg", {})["scene_collision_cfg"] = {
                        "weight": 5000.0,
                        "activation_distance": 0.01,
                        "use_sweep": False,
                    }
            return cfg_dict

        ik_names = list(ik_optimizer_configs or ["ik/lbfgs_ik.yml"])
        ik_cfgs = [_ik_task_cfg(n) if isinstance(n, str) else n for n in ik_names]
        metrics_cfg = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
        if ik_world == "cost":
            metrics_cfg["rollout"].get("constraint_cfg", {}).pop("scene_collision_cfg", None)
        base_ik_cfg = planner_cfg.ik_solver_config
        planner_cfg.ik_solver_config = IKSolverCfg.create(
            robot=robot,
            optimizer_configs=ik_cfgs,
            metrics_rollout=metrics_cfg,
            device_cfg=device_cfg,
            num_seeds=base_ik_cfg.num_seeds,
            position_tolerance=base_ik_cfg.position_tolerance,
            orientation_tolerance=base_ik_cfg.orientation_tolerance,
            optimizer_collision_activation_distance=float(ik_act) if ik_act else 0.01,
            self_collision_check=self_collision_check,
            max_batch_size=int(getattr(base_ik_cfg, "max_batch_size", 1)),
            multi_env=bool(getattr(base_ik_cfg, "multi_env", False)),
            **seed_kwargs,
        )
    # 0.025 (v1's value) keeps v2 plans ~2 cm closer to the blocks than v1's did; 0.04 matches
    # v1's clearance and arc height on replayed v1 pick queries. TMP3_TRAJOPT_ACT overrides.
    trajopt_act = float(os.environ.get("TMP3_TRAJOPT_ACT", "0.04"))
    if os.environ.get("TMP3_TRAJOPT_WORLD", "cost").strip().lower() == "cost":
        trajopt_cfg_dict = resolve_config(
            join_path(get_task_configs_path(), "trajopt/lbfgs_bspline_trajopt.yml")
        )
        scene_cfg = (
            trajopt_cfg_dict["rollout"].get("constraint_cfg", {}).pop("scene_collision_cfg", None)
        )
        if scene_cfg is not None:
            scene_cfg = dict(scene_cfg)
            scene_cfg.update({"weight": 100000.0, "activation_distance": trajopt_act})
            trajopt_cfg_dict["rollout"].setdefault("cost_cfg", {})["scene_collision_cfg"] = (
                scene_cfg
            )
        trajopt_metrics = resolve_config(join_path(get_task_configs_path(), "metrics_base.yml"))
        trajopt_metrics["rollout"].get("constraint_cfg", {}).pop("scene_collision_cfg", None)
        base_to = planner_cfg.trajopt_solver_config
        planner_cfg.trajopt_solver_config = TrajOptSolverCfg.create(
            robot=robot,
            optimizer_configs=[trajopt_cfg_dict],
            metrics_rollout=trajopt_metrics,
            device_cfg=device_cfg,
            num_seeds=base_to.num_seeds,
            position_tolerance=base_to.position_tolerance,
            orientation_tolerance=base_to.orientation_tolerance,
            optimizer_collision_activation_distance=trajopt_act,
            self_collision_check=self_collision_check,
            minimum_trajectory_dt=base_to.minimum_trajectory_dt,
            maximum_trajectory_dt=base_to.maximum_trajectory_dt,
            interpolation_dt=base_to.interpolation_dt,
            interpolation_buffer_size=base_to.interpolation_buffer_size,
            max_batch_size=int(getattr(base_to, "max_batch_size", 1)),
            multi_env=bool(getattr(base_to, "multi_env", False)),
            **seed_kwargs,
        )
