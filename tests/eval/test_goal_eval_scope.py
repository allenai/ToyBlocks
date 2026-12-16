"""``goal_eval_scope`` answers goal literals from shared all-env tables with the same
values as the per-literal checks, and per-env host lookups match indexing the tensor."""

from __future__ import annotations

import types

import pytest
import torch

pytest.importorskip("isaaclab.utils.math")

from toyblocks.tamp.blocks import pddl_goal_tensor_conversions as g  # noqa: E402

E = 16
NAMES = ["block_a", "block_b", "block_h", "block_o", "block_x"]


class _Env:
    """``get_pose`` over random block poses, half of them stacked or in a goal orientation."""

    def __init__(self, seed: int) -> None:
        gen = torch.Generator().manual_seed(seed)
        self.num_envs, self.device = E, "cpu"
        self.scene = types.SimpleNamespace(rigid_objects=dict.fromkeys(NAMES))
        labels = list(g.ORI_QUATERNIONS)
        self.poses: dict[str, torch.Tensor] = {}
        for k, n in enumerate(NAMES):
            pos = torch.rand(E, 3, generator=gen) * torch.tensor([0.1, 0.1, 0.0]) + 0.0225
            if k:  # stack on the previous block in some envs, near it in others
                prev = self.poses[NAMES[k - 1]][:, :3]
                stacked = torch.rand(E, generator=gen) < 0.5
                pos = torch.where(
                    stacked[:, None],
                    prev + torch.tensor([0.01, -0.01, 0.045]) * torch.rand(E, 3, generator=gen),
                    pos,
                )
            wxyz = torch.tensor(
                [g.ORI_QUATERNIONS[labels[int(i)]] for i in torch.randint(0, 24, (E,), generator=gen)]
            ) + 0.05 * torch.randn(E, 4, generator=gen)
            xyzw = wxyz[:, [1, 2, 3, 0]]
            self.poses[n] = torch.cat([pos, xyzw / xyzw.norm(dim=-1, keepdim=True)], dim=-1)

    def get_pose(self, name: str) -> torch.Tensor:
        return self.poses[name]


LITERALS = (
    [("on", (a, b)) for a in NAMES for b in NAMES]
    + [("clear", (a,)) for a in NAMES]
    + [("ori_of", (a, o)) for a in NAMES for o in g.ORI_QUATERNIONS]
)


@pytest.mark.parametrize("symmetric", [False, True])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_scope_matches_per_literal_checks(seed: int, symmetric: bool) -> None:
    env = _Env(seed)
    g.set_symmetric_glyph_ori_of(env, symmetric)
    g.set_goal_ori_of_yaw_tol_deg(env, 40.0)
    want = {lit: g.batched_goal_conjunct(env, *lit) for lit in LITERALS}
    assert any(bool(v.any()) for (p, _), v in want.items() if p == "on")
    assert any(bool(v.any()) for (p, _), v in want.items() if p == "ori_of")
    with g.goal_eval_scope(env):
        for lit, v in want.items():
            assert torch.equal(g.batched_goal_conjunct(env, *lit), v), lit
            for i in range(E):
                assert g.goal_conjunct_holds(env, i, *lit) == bool(v[i]), (lit, i)
        assert (g.root_pose_host(env, "block_b") == env.poses["block_b"].numpy()).all()
    assert g.active_goal_eval_scope(env) is None


def test_scope_is_reentrant_and_scoped() -> None:
    env = _Env(0)
    with g.goal_eval_scope(env):
        outer = g.active_goal_eval_scope(env)
        with g.goal_eval_scope(env):
            assert g.active_goal_eval_scope(env) is outer
        assert g.active_goal_eval_scope(env) is outer
    # a new scope sees a moved block
    env.poses["block_b"] = env.poses["block_b"].clone()
    env.poses["block_b"][:, :3] = env.poses["block_a"][:, :3] + torch.tensor([0.0, 0.0, 0.045])
    with g.goal_eval_scope(env):
        assert bool(g.batched_goal_conjunct(env, "on", ("block_b", "block_a")).all())
