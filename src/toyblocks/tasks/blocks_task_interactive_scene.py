from typing import Any

import numpy as np
from isaaclab import cloner
from isaaclab.scene import InteractiveScene


class BlocksTaskInteractiveScene(InteractiveScene):
    """InteractiveScene whose clone plan holds only the per-env asset combinations the task assigns
    (via each spawner's ``asset_indices``), instead of every product of asset variants."""

    def _collect_asset_cfgs(self) -> tuple[list[Any], tuple[tuple[int, ...], ...] | None, np.ndarray | None]:
        cfgs, world_prototypes, weights = super()._collect_asset_cfgs()
        if not any(getattr(getattr(cfg, "spawn", None), "asset_indices", None) is not None for cfg in cfgs):
            return cfgs, world_prototypes, weights

        # one column of global prototype indices per per-env spawned asset, in the cloner's group order
        columns, offset = [], 0
        for cfg in cfgs:
            spawn = getattr(cfg, "spawn", None)
            num_variants = cloner.num_spawn_variants(spawn)
            if spawn is not None and cloner.path.match(cfg.prim_path, self._env_fmt) is not None:
                asset_indices = getattr(spawn, "asset_indices", None)
                ids = np.zeros(self.num_envs, dtype=np.int64) if asset_indices is None else np.asarray(asset_indices)
                assert len(ids) == self.num_envs and ids.max() < num_variants, cfg.prim_path
                columns.append(offset + ids)
            offset += num_variants

        recipes, recipe_idx_per_env = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)
        recipe_idx_per_env = recipe_idx_per_env.reshape(-1)
        self.cloner_cfg.clone_strategy = lambda weights, num_clones: recipe_idx_per_env
        return cfgs, tuple(tuple(recipe) for recipe in recipes.tolist()), None