"""
Batched torch IK used to place the arm at a target TCP pose on reset.

Runs entirely on the GPU (torch forward kinematics + damped least squares) and writes the
joint state to the sim once at the end, only for the envs being reset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import torch
from isaaclab.assets import Articulation
from isaaclab.managers.scene_entity_cfg import SceneEntityCfg

if TYPE_CHECKING:
    from toyblocks.tasks.base_env import BaseEnv

# FR3 / Panda modified-DH (Craig) parameters as (a, d, alpha) per joint, from the Franka
# "Robot and interface specifications". panda_link7 is the frame after joint 7 (no flange).
_FR3_DH: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.333, 0.0),
    (0.0, 0.0, -math.pi / 2),
    (0.0, 0.316, math.pi / 2),
    (0.0825, 0.0, math.pi / 2),
    (-0.0825, 0.384, -math.pi / 2),
    (0.0, 0.0, math.pi / 2),
    (0.088, 0.0, math.pi / 2),
)


@dataclass
class KinematicsCfg:
    articulation_cfg: SceneEntityCfg
    tcp_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """TCP position offset in the ik body frame (same convention as the FrameTransformer offset)."""
    num_ik_iterations: int = 20
    damping: float = 0.05
    """DLS damping lambda (m, rad)."""
    nullspace_gain: float = 0.1
    """Pull toward default_joint_pos in the Jacobian nullspace, per iteration."""
    max_step: float = 0.5
    """Max joint change per iteration (rad), guards Newton overshoot far from the solution."""
    pos_tolerance: float = 1e-3
    rot_tolerance: float = 0.5 * math.pi / 180
    fk_check_tolerance: float = 2e-3
    """Max FK-vs-sim mismatch (m, rad) allowed at construction; sim readback noise is ~3e-4 m."""
    graph_rows: int = 2048
    """Rows (candidate poses x 2 seeds) of the small CUDA graph for the DLS loop; bigger batches
    use a second graph sized for every env resetting at once (num_envs x max_candidates_per_env x 2)."""
    max_candidates_per_env: int = 1
    """Most ik targets a caller solves per env in one batch, sizes the large graph."""


class Kinematics:
    def __init__(self, env: BaseEnv, cfg: KinematicsCfg):
        self.cfg = cfg
        self.cfg.articulation_cfg.resolve(env.scene)
        self.articulation: Articulation = env.scene[self.cfg.articulation_cfg.name]
        self.device = self.articulation.device

        joint_ids = self.cfg.articulation_cfg.joint_ids
        if isinstance(joint_ids, slice):
            joint_ids = list(range(self.articulation.num_joints))[joint_ids]
        self.joint_ids: list[int] = list(joint_ids)
        self.n_joints: int = len(self.joint_ids)
        if self.n_joints != len(_FR3_DH):
            raise ValueError(
                f"Kinematics expects the {len(_FR3_DH)} FR3 arm joints, got {self.n_joints}: "
                f"{[self.articulation.joint_names[i] for i in self.joint_ids]}"
            )
        body_ids = self.cfg.articulation_cfg.body_ids
        if isinstance(body_ids, slice) or len(body_ids) != 1:
            raise ValueError("Kinematics needs exactly one ik body (body_names)")
        self.body_id: int = body_ids[0]

        dh = torch.tensor(_FR3_DH, device=self.device, dtype=torch.float32)
        self._dh_a = dh[:, 0]
        self._dh_d = dh[:, 1]
        self._dh_cos_alpha = torch.cos(dh[:, 2])
        self._dh_sin_alpha = torch.sin(dh[:, 2])
        self.tcp_offset = torch.tensor(self.cfg.tcp_offset, device=self.device, dtype=torch.float32)
        self._eye6 = torch.eye(6, device=self.device)
        self._eye7 = torch.eye(self.n_joints, device=self.device)
        # the DLS loop is ~1800 tiny kernels, so it is replayed as a CUDA graph at one of two row counts
        self._graph_rows = (cfg.graph_rows, env.num_envs * cfg.max_candidates_per_env * 2)
        self._graphs: dict[
            int, tuple[torch.cuda.CUDAGraph, list[torch.Tensor], tuple[torch.Tensor, ...]]
        ] = {}

        self._check_fk()

    def _fk(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward kinematics in the root frame.

        Returns TCP position (B, 3), TCP rotation matrix (B, 3, 3), joint axes (B, 7, 3), and
        joint origins (B, 7, 3), with joint i's axis/origin taken from DH frame i.
        """
        b = q.shape[0]
        ct, st = torch.cos(q), torch.sin(q)  # (B, 7)
        ca, sa = self._dh_cos_alpha, self._dh_sin_alpha  # (7,)
        a, d = self._dh_a, self._dh_d
        # T_{i-1,i} = RotX(alpha) TransX(a) RotZ(q) TransZ(d), batched over B
        zeros = torch.zeros_like(ct)
        ones = torch.ones_like(ct)
        rows = [
            torch.stack([ct, -st, zeros, a.expand(b, -1)], dim=-1),
            torch.stack([ca * st, ca * ct, (-sa).expand(b, -1), (-sa * d).expand(b, -1)], dim=-1),
            torch.stack([sa * st, sa * ct, ca.expand(b, -1), (ca * d).expand(b, -1)], dim=-1),
            torch.stack([zeros, zeros, zeros, ones], dim=-1),
        ]
        local = torch.stack(rows, dim=-2)  # (B, 7, 4, 4)

        t = torch.eye(4, device=q.device).expand(b, 4, 4)
        axes, origins = [], []
        for i in range(self.n_joints):
            t = torch.bmm(t, local[:, i])
            axes.append(t[:, :3, 2])
            origins.append(t[:, :3, 3])
        rot = t[:, :3, :3]
        tcp_pos = t[:, :3, 3] + torch.bmm(rot, self.tcp_offset.expand(b, 3).unsqueeze(-1)).squeeze(
            -1
        )
        return tcp_pos, rot, torch.stack(axes, dim=1), torch.stack(origins, dim=1)

    def _check_fk(self):
        """Compare torch FK of the ik body against the sim at the current joint configuration."""
        data = self.articulation.data
        q = data.joint_pos.torch[:, self.joint_ids]
        tcp_pos, rot, _, _ = self._fk(q)
        link_pos = tcp_pos - torch.bmm(
            rot, self.tcp_offset.expand(q.shape[0], 3).unsqueeze(-1)
        ).squeeze(-1)
        sim_pos, sim_quat = math_utils.subtract_frame_transforms(
            data.root_link_pos_w.torch,
            data.root_link_quat_w.torch,
            data.body_pos_w.torch[:, self.body_id],
            data.body_quat_w.torch[:, self.body_id],
        )
        pos_err, rot_err = math_utils.compute_pose_error(
            link_pos, math_utils.quat_from_matrix(rot), sim_pos, sim_quat
        )
        pos_err = pos_err.norm(dim=-1).max().item()
        rot_err = rot_err.norm(dim=-1).max().item()
        if pos_err > self.cfg.fk_check_tolerance or rot_err > self.cfg.fk_check_tolerance:
            raise RuntimeError(
                f"Kinematics FK does not match the sim for body "
                f"{self.articulation.body_names[self.body_id]}: pos err {pos_err:.2e} m, "
                f"rot err {rot_err:.2e} rad. The DH table only describes the FR3/Panda arm."
            )

    @staticmethod
    def _rot_error(
        rot_cur: torch.Tensor, rot_des: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Axis-angle of rot_des @ rot_cur^T in the base frame, (B, 3), and its angle (B,).

        Matrix form instead of the isaaclab quaternion helpers, which cost ~5 ms per call here.
        """
        r = torch.bmm(rot_des, rot_cur.transpose(1, 2))
        vee = torch.stack(
            [r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], dim=-1
        )  # 2 sin(theta) * axis
        cos = ((r[:, 0, 0] + r[:, 1, 1] + r[:, 2, 2]) - 1.0) / 2.0
        theta = torch.acos(cos.clamp(-1.0, 1.0))
        sin = torch.sin(theta)
        scale = torch.where(sin > 1e-4, theta / (2.0 * sin), torch.full_like(sin, 0.5))
        return vee * scale.unsqueeze(-1), theta

    def _solve(
        self,
        q0: torch.Tensor,
        target_pos_b: torch.Tensor,
        target_rot_b: torch.Tensor,
        q_nominal: torch.Tensor,
        lower: torch.Tensor,
        upper: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """DLS iterations from q0; returns final q, position error norm, rotation error norm."""
        cfg = self.cfg
        q = q0.clone()
        lam2 = cfg.damping**2
        for _ in range(cfg.num_ik_iterations):
            tcp_pos, rot, axes, origins = self._fk(q)
            rot_err, _ = self._rot_error(rot, target_rot_b)
            err = torch.cat([target_pos_b - tcp_pos, rot_err], dim=-1)  # (B, 6)
            jv = torch.cross(axes, tcp_pos.unsqueeze(1) - origins, dim=-1)  # (B, 7, 3)
            jac = torch.cat([jv, axes], dim=-1).transpose(1, 2)  # (B, 6, 7)
            jjt = torch.bmm(jac, jac.transpose(1, 2)) + lam2 * self._eye6
            # solve_ex: no host sync for the singularity check, so the loop can be graph-captured
            jac_pinv = torch.bmm(
                jac.transpose(1, 2), torch.linalg.solve_ex(jjt, self._eye6.expand_as(jjt))[0]
            )
            dq = torch.bmm(jac_pinv, err.unsqueeze(-1)).squeeze(-1)
            # near-exact projector: the damped pinv leaks posture motion into task space and stalls
            jjt_n = torch.bmm(jac, jac.transpose(1, 2)) + 1e-6 * self._eye6
            nullspace = self._eye7 - torch.bmm(
                jac.transpose(1, 2), torch.linalg.solve_ex(jjt_n, jac)[0]
            )
            dq = dq + cfg.nullspace_gain * torch.bmm(
                nullspace, (q_nominal - q).unsqueeze(-1)
            ).squeeze(-1)
            q = torch.minimum(
                torch.maximum(q + dq.clamp(-cfg.max_step, cfg.max_step), lower), upper
            )
        tcp_pos, rot, _, _ = self._fk(q)
        _, theta = self._rot_error(rot, target_rot_b)
        return q, (target_pos_b - tcp_pos).norm(dim=-1), theta

    def _solve_graphed(
        self, *args: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run ``_solve`` as a CUDA graph, padding the batch up to the smaller fitting row count."""
        n = args[0].shape[0]
        rows = next((r for r in self._graph_rows if n <= r), None)
        if rows is None:
            raise ValueError(
                f"ik batch of {n} rows exceeds the largest CUDA graph ({self._graph_rows[-1]})"
            )
        pad = lambda t: t if n == rows else torch.cat([t, t[:1].expand(rows - n, *t.shape[1:])])  # noqa: E731
        if rows not in self._graphs:
            static = [pad(a).clone() for a in args]
            # warm up on a side stream before capture (torch.cuda.graph recipe)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._solve(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._solve(*static)
            self._graphs[rows] = (graph, static, out)
        graph, static, out = self._graphs[rows]
        for dst, src in zip(static, args):
            dst.copy_(pad(src))
        graph.replay()
        return tuple(o[:n].clone() for o in out)

    def solve(
        self,
        env_ids: torch.Tensor,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        seed_joint_pos: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        IK for the TCP targets without writing to the sim. ``env_ids`` may repeat, so several
        candidate poses per env can be solved in one batch.

        Returns
            q: (N, n_joints) arm joint positions
            converged: (N,) bool, True where q meets the pos/rot tolerance
            err: (N,) position error (m) + rotation error (rad), to rank non-converged candidates
        """
        data = self.articulation.data
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        target_pos_b, target_quat_b = math_utils.subtract_frame_transforms(
            data.root_link_pos_w.torch[env_ids],
            data.root_link_quat_w.torch[env_ids],
            target_pos_w,
            target_quat_w,
        )
        target_rot_b = math_utils.matrix_from_quat(target_quat_b)
        q_nominal = data.default_joint_pos.torch[env_ids][:, self.joint_ids]
        limits = data.soft_joint_pos_limits.torch[env_ids][:, self.joint_ids]
        lower, upper = limits[..., 0], limits[..., 1]
        q_seed = (seed_joint_pos if seed_joint_pos is not None else data.joint_pos.torch[env_ids])[
            :, self.joint_ids
        ]

        # solve from the seed and from the nominal posture in one batch, keep the better per env
        q0 = torch.cat([q_seed, q_nominal], dim=0)
        rep = lambda x: torch.cat([x, x], dim=0)  # noqa: E731
        q, pos_err, rot_err = self._solve_graphed(
            q0, rep(target_pos_b), rep(target_rot_b), rep(q_nominal), rep(lower), rep(upper)
        )
        n = env_ids.shape[0]
        conv = (pos_err < self.cfg.pos_tolerance) & (rot_err < self.cfg.rot_tolerance)
        err = pos_err + rot_err
        q_a, q_b = q[:n], q[n:]
        conv_a, conv_b = conv[:n], conv[n:]
        err_a, err_b = err[:n], err[n:]
        dist_a = (q_a - q_nominal).norm(dim=-1)
        dist_b = (q_b - q_nominal).norm(dim=-1)
        use_b = torch.where(
            conv_a & conv_b, dist_b < dist_a, torch.where(conv_a | conv_b, conv_b, err_b < err_a)
        )
        q_best = torch.where(use_b.unsqueeze(-1), q_b, q_a)
        return q_best, torch.where(use_b, conv_b, conv_a), torch.where(use_b, err_b, err_a)

    def write_joint_pos(self, env_ids: torch.Tensor, q: torch.Tensor) -> None:
        """Write arm joint positions (zero velocity) to the sim for ``env_ids`` only."""
        self.articulation.write_joint_state_to_sim_index(
            position=q,
            velocity=torch.zeros_like(q),
            joint_ids=self.joint_ids,
            env_ids=torch.as_tensor(env_ids, device=self.device, dtype=torch.long),
        )

    def ik_set_joint_pos(
        self,
        env_ids: torch.Tensor,
        target_pos_w: torch.Tensor,
        target_quat_w: torch.Tensor,
        seed_joint_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Writes joint positions that put the TCP at the target pose, for ``env_ids`` only.

        Args
            env_ids: The environment indices to compute IK for (no repeats)
            target_pos_w: The target TCP position in world frame
            target_quat_w: The target TCP orientation in world frame
            seed_joint_pos: Optional seed joint positions (all joints) to start IK from. If None,
                starts from the current joint positions.

        Returns
            converged: (len(env_ids),) bool, True where the written solution meets pos/rot tolerance
        """
        q, converged, _ = self.solve(env_ids, target_pos_w, target_quat_w, seed_joint_pos)
        self.write_joint_pos(env_ids, q)
        return converged