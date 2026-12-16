from __future__ import annotations

import contextlib
import dataclasses
import traceback
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import torch
    from torch import nn

    from toyblocks.rl.envs.make import EnvConfig, EnvMeta
    from toyblocks.rl.utils.image_aug import ImageAugConfig


def _worker(
    connection,
    env_config: EnvConfig,
    image_aug: ImageAugConfig | None,
) -> None:
    eval_envs = None
    simulation_app = None
    try:
        import copy
        from collections import defaultdict

        import torch

        from toyblocks.cli.isaac_app import launch_app_no_cli

        simulation_app = launch_app_no_cli(
            headless=env_config.headless,
            enable_cameras=env_config.enable_cameras,
            device=env_config.device,
            experience=env_config.experience,
            kit_args=env_config.kit_args,
            rendering_mode=env_config.rendering_mode,
        )

        from tensordict import TensorDict

        from toyblocks.rl.envs.make import make_env_from_config
        from toyblocks.rl.utils.image_aug import ImageAugmenter
        from toyblocks.wrappers.record_episode import RecordEpisode

        # rendering videos flushed during a run; sent back with the result so the parent can log them
        saved_videos: list[tuple[int, str]] = []
        if env_config.record_video_path is not None:
            env_config.record_episode_kwargs["on_rendering_video_saved"] = (
                lambda video_id, mp4_path: saved_videos.append((video_id, str(mp4_path)))
            )

        eval_envs, eval_env_meta = make_env_from_config(env_config)
        device = torch.device(env_config.device)
        eval_envs.reset(seed=env_config.seed)
        augmenter = None
        if image_aug is not None and image_aug.enabled:
            num_cams = eval_env_meta.sample_obs["policy"]["rgb"].shape[-1] // 3
            augmenter = ImageAugmenter(image_aug, env_config.num_envs, num_cams, device)

            # the recorder captures frames from the obs inside step(), before the loop below
            # augments them for the policy; patch this instance so the video shows what the
            # policy sees (the augmenter is deterministic given its per-episode params)
            recorder = eval_envs
            while recorder is not None and not isinstance(recorder, RecordEpisode):
                recorder = getattr(recorder, "env", None)
            if recorder is not None:
                _capture_image = recorder.capture_image

                def capture_image(obs, infos=None):
                    if isinstance(obs, (dict, TensorDict)) and "policy" in obs:
                        obs = obs.clone(recurse=False) if isinstance(obs, TensorDict) else {**obs}
                        obs["policy"] = augmenter.augment_obs(obs["policy"])
                    return _capture_image(obs, infos)

                recorder.capture_image = capture_image

        parent_env_meta = dataclasses.replace(
            eval_env_meta,
            sample_obs=eval_env_meta.sample_obs.cpu(),
            sample_acts=eval_env_meta.sample_acts.cpu(),
        )
        connection.send(("ready", parent_env_meta))

        shared_encoder = None
        actor = None
        src_shared_encoder = None
        src_actor = None

        while True:
            command, payload = connection.recv()
            if command == "close":
                break
            if command == "set_policy":
                shared_encoder, actor = payload
                src_shared_encoder = None
                src_actor = None
                if next(actor.parameters()).device != device:
                    # the policy trains on another GPU: evaluate a local copy on the env device,
                    # refreshed from the (IPC-shared) train weights before every run
                    src_actor = actor
                    actor = copy.deepcopy(src_actor).to(device)
                    if shared_encoder is not None:
                        src_shared_encoder = shared_encoder
                        shared_encoder = copy.deepcopy(src_shared_encoder).to(device)
                if shared_encoder is not None:
                    shared_encoder.eval()
                actor.eval()
                connection.send(("policy_set", None))
                continue
            if command != "run":
                raise ValueError(f"Unknown evaluator command: {command}")
            if actor is None:
                raise RuntimeError("Evaluator policy has not been set")

            num_eval_steps = payload

            if src_actor is not None:
                actor.load_state_dict(src_actor.state_dict())
                if src_shared_encoder is not None:
                    shared_encoder.load_state_dict(src_shared_encoder.state_dict())

            saved_videos.clear()
            eval_obs = eval_envs.reset()[0]["policy"]
            if hasattr(actor, "reset"):
                actor.reset()
            if augmenter is not None:
                augmenter.reset()
            eval_metrics = defaultdict(list)
            with torch.no_grad():
                for _ in range(num_eval_steps):
                    policy_obs = (
                        augmenter.augment_obs(eval_obs) if augmenter is not None else eval_obs
                    )
                    if shared_encoder is not None:
                        policy_obs = shared_encoder(policy_obs)
                    eval_action = actor.get_eval_action(policy_obs)
                    eval_obs, _, _, _, eval_infos = eval_envs.step(eval_action)
                    eval_obs = eval_obs["policy"]
                    if "final_info" in eval_infos:
                        if hasattr(actor, "reset"):
                            actor.reset(eval_infos["_final_info"])
                        if augmenter is not None:
                            augmenter.reset(eval_infos["_final_info"])
                        for key, value in eval_infos["final_info"]["episode"].items():
                            eval_metrics[key].append(value)

            eval_metrics_mean = {
                key: torch.stack(values).float().mean().detach().cpu()
                for key, values in eval_metrics.items()
            }
            torch.cuda.synchronize(device)
            connection.send(("result", (eval_metrics_mean, list(saved_videos))))
    except BaseException:
        with contextlib.suppress(BrokenPipeError, EOFError):
            connection.send(("error", traceback.format_exc()))
    finally:
        if eval_envs is not None:
            eval_envs.close()
        if simulation_app is not None:
            simulation_app.close()
        connection.close()


class Evaluator:
    def __init__(
        self,
        env_config: EnvConfig,
        image_aug: ImageAugConfig | None = None,
        on_rendering_video_saved: Callable[[int, Path], None] | None = None,
    ) -> None:
        import torch.multiprocessing as multiprocessing

        context = multiprocessing.get_context("spawn")
        self._connection, child_connection = context.Pipe()
        self._process = context.Process(
            target=_worker,
            args=(child_connection, env_config, image_aug),
        )
        self._policy_device: torch.device | None = None
        self._policy_set = False
        self._on_rendering_video_saved = on_rendering_video_saved
        self._process.start()
        child_connection.close()
        self.env_meta = self._receive("ready")

    @classmethod
    def init(
        cls,
        env_config: EnvConfig,
        image_aug: ImageAugConfig | None = None,
        on_rendering_video_saved: Callable[[int, Path], None] | None = None,
    ) -> tuple[Evaluator, EnvMeta]:
        evaluator = cls(env_config, image_aug, on_rendering_video_saved)
        return evaluator, evaluator.env_meta

    def _receive(self, expected: str) -> Any:
        try:
            message, payload = self._connection.recv()
        except EOFError as error:
            raise RuntimeError("Evaluator process exited unexpectedly") from error
        if message == "error":
            raise RuntimeError(f"Evaluator process failed:\n{payload}")
        if message != expected:
            raise RuntimeError(f"Expected evaluator message {expected!r}, got {message!r}")
        return payload

    def set_policy(
        self,
        actor: nn.Module,
        shared_encoder: nn.Module | None = None,
    ) -> None:
        import torch

        if self._policy_set:
            raise RuntimeError("Evaluator policy has already been set")
        # sync the device the policy trains on so the worker reads settled weights
        self._policy_device = next(actor.parameters()).device
        if self._policy_device.type == "cuda":
            torch.cuda.synchronize(self._policy_device)
        self._connection.send(("set_policy", (shared_encoder, actor)))
        self._receive("policy_set")
        self._policy_set = True

    def run(self, num_eval_steps: int) -> dict[str, Any]:
        import torch

        if not self._policy_set:
            raise RuntimeError("Evaluator policy has not been set")
        if self._policy_device.type == "cuda":
            torch.cuda.synchronize(self._policy_device)
        self._connection.send(("run", num_eval_steps))
        eval_metrics_mean, saved_videos = self._receive("result")
        if self._on_rendering_video_saved is not None:
            from pathlib import Path

            for video_id, mp4_path in saved_videos:
                self._on_rendering_video_saved(video_id, Path(mp4_path))
        return eval_metrics_mean

    def close(self) -> None:
        if self._process.is_alive():
            self._connection.send(("close", None))
        self._process.join()
        self._connection.close()