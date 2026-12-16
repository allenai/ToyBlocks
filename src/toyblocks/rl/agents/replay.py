import collections
import threading
from contextlib import nullcontext

import torch
from tensordict import TensorDict


def tensordict_is_pinned(x: TensorDict):
    return [(k, tensor.is_pinned()) for k, tensor in x.items(include_nested=True, leaves_only=True)]


class QueueClosed(Exception):
    pass


TORCHRL_REPLAY_BUFFER_SUFFIX = ".torchrl"


class TorchRLReplayBuffer:
    """Small compatibility wrapper for offline-only TorchRL replay buffers."""

    def __init__(
        self,
        size,
        *,
        batch_size=None,
        storage_device="cpu",
        output_device="cuda",
        prefetch=None,
        pin_memory=False,
        seed=None,
    ):
        from torchrl.data import LazyTensorStorage, ReplayBuffer

        self.max_size = size
        self.batch_size = batch_size
        self.output_device = torch.device(output_device)
        self._prefetch = prefetch
        self._async_prefetch = prefetch is not None
        self._async_started = False
        generator = torch.Generator(device=storage_device)
        if seed is not None:
            generator.manual_seed(seed)
        self._generator = generator
        self._rb = ReplayBuffer(
            storage=LazyTensorStorage(size, device=storage_device),
            batch_size=batch_size,
            # Prefetching starts only when start_async() is called. TorchRL
            # cannot enable it on an existing ReplayBuffer, so start_async()
            # replaces this wrapper while retaining its storage and writer.
            prefetch=None,
            pin_memory=pin_memory,
            generator=generator,
        )

    def extend(self, transition: TensorDict, real_dones=None):
        if real_dones is not None:
            raise ValueError("TorchRL offline replay buffers do not use real_dones")
        # obs/next_obs stacks overlap by one step, so store one (B, s+1, ...) stack per key
        obs = transition["observations"]
        next_obs = transition["next_observations"]
        transition = transition.exclude("observations", "next_observations")
        transition["obs_stack"] = obs.apply(lambda o, n: torch.cat([o, n[:, -1:]], dim=1), next_obs)
        return self._rb.extend(transition)

    def sample(self):
        if self._async_prefetch and self._async_started:
            sample = self._rb.sample(self.batch_size)
        else:
            sample = self._rb._sample(self.batch_size)[0]
        sample = sample.to(self.output_device, non_blocking=True).contiguous()
        obs_stack = sample["obs_stack"]
        sample = sample.exclude("obs_stack")
        sample["observations"] = obs_stack.apply(lambda x: x[:, :-1])
        sample["next_observations"] = obs_stack.apply(lambda x: x[:, 1:])
        return sample

    def start_async(self):
        if self._async_started:
            return
        self._async_started = True
        if self._async_prefetch:
            from torchrl.data import ReplayBuffer

            old_rb = self._rb
            self._rb = ReplayBuffer(
                storage=old_rb.storage,
                writer=old_rb.writer,
                batch_size=self.batch_size,
                prefetch=self._prefetch,
                pin_memory=old_rb._pin_memory,
                generator=self._generator,
            )

            # Storage attachments are strong references. The old buffer must
            # be removed both to release it and to avoid duplicate callbacks
            # when the shared storage is extended after this transition.
            old_rb.storage._attached_entities.remove(old_rb)

            # Prime the queue without awaiting the futures. Subsequent
            # sample() calls consume these jobs and keep the queue populated.
            with self._rb._futures_lock:
                while (
                    len(self._rb._prefetch_queue)
                    < min(self._rb._sampler._remaining_batches, self._rb._prefetch_cap)
                    and not self._rb._sampler.ran_out
                ):
                    future = self._rb._prefetch_executor.submit(
                        self._rb._sample, self.batch_size
                    )
                    self._rb._prefetch_queue.append(future)

    def is_full(self):
        return len(self._rb) == self.max_size

    def save(self, fp):
        self._rb.save(fp)

    def load(self, fp):
        self._rb.load(fp)
        self._rb._batch_size = self.batch_size
        self._rb.set_rng(self._generator)

    def close(self):
        executor = getattr(self._rb, "_prefetch_executor", None)
        if executor is not None:
            executor.shutdown(wait=True)


class CloseableQueue:
    def __init__(self, maxsize):
        self.maxsize = maxsize
        self.q = collections.deque()
        self.closed = False
        self.cv = threading.Condition()

    def close(self):
        with self.cv:
            self.closed = True
            self.q.clear()
            self.cv.notify_all()

    def _full(self):
        return self.maxsize > 0 and len(self.q) >= self.maxsize

    def wait_not_full(self):
        with self.cv:
            while self._full() and not self.closed:
                self.cv.wait()
            if self.closed:
                raise QueueClosed

    def put(self, item):
        with self.cv:
            while self._full() and not self.closed:
                self.cv.wait()
            if self.closed:
                raise QueueClosed
            self.q.append(item)
            self.cv.notify_all()

    def get(self):
        with self.cv:
            while not self.q and not self.closed:
                self.cv.wait()
            if self.closed:
                raise QueueClosed
            item = self.q.popleft()
            self.cv.notify_all()
            return item


class StateVisualAsyncReplayBuffer:
    def __init__(
        self,
        size,
        num_envs,
        horizon,
        # obs/act storage
        sample_obs,
        act_dim,
        state_keys=None,
        pixel_keys=None,
        extra_keys: dict[str, torch.Tensor] | None = None,
        # batch size for buffer
        batch_size=256,
        sample_type="sample",
        # devices for images, data, output
        pixel_device="cpu",
        data_device="cpu",
        output_device="cuda",
        #
        # pin_pixel="default",
        # pin_data="default",
        # queues for async sampling/prefetching
        store_async: bool = False,
        prefetch_queue_len: int | None = None,
        #
        seed: int | None = None,
    ):
        size = (size // (num_envs * horizon)) * num_envs * horizon
        assert size >= num_envs * horizon
        num_episodes = size // horizon

        # NOTE: for now, this buffer will be opinionated:
        #   1. input/output (rollouts/training) should always be gpu
        #   2. only support single GPU (can ensemble buffers for multi-gpu)
        self.pixel_device = torch.device(pixel_device)
        self.data_device = torch.device(data_device)
        self.output_device = torch.device(output_device)
        assert self.output_device.type == "cuda"
        _ds = self.pixel_device, self.data_device, self.output_device
        assert (
            len(
                {
                    d.index if d.index is not None else torch.cuda.current_device()
                    for d in _ds
                    if d.type == "cuda"
                }
            )
            <= 1
        )

        self._rng = torch.Generator(device=self.data_device)
        if seed is not None:
            self._rng.manual_seed(seed)

        assert sample_type in ("sample", "episode")
        self.sample_type = sample_type

        sample_obs = TensorDict(sample_obs, batch_size=(num_envs,))
        self.state_keys = state_keys
        self.pixel_keys = pixel_keys
        self.extra_keys: list[str] = list(extra_keys) if extra_keys is not None else []

        if "cpu" in (self.data_device.type, self.pixel_device.type):
            _esar = torch.zeros(num_envs, device="cpu", dtype=torch.long)
            _bsar = torch.zeros(batch_size, device="cpu", dtype=torch.long)

        self.sample_buffer = TensorDict(
            {
                "actions": torch.empty(
                    (horizon, num_episodes, act_dim), dtype=torch.float32, device=self.data_device
                ),
                "rewards": torch.empty(
                    (horizon, num_episodes), dtype=torch.float32, device=self.data_device
                ),
                "terminations": torch.empty(
                    (horizon, num_episodes), dtype=torch.bool, device=self.data_device
                ),
                "truncations": torch.empty(
                    (horizon, num_episodes), dtype=torch.bool, device=self.data_device
                ),
                **{
                    k: torch.empty(
                        (horizon, num_episodes, *v.shape[1:]),
                        dtype=v.dtype,
                        device=self.data_device,
                    )
                    for k, v in (extra_keys or {}).items()
                },
            },
            batch_size=(horizon, num_episodes),
            device=self.data_device,
        )
        self._sample_store_staging_buffer = None
        self._sample_sample_staging_buffer = None
        self._sample_episode_staging_buffer = None
        if self.data_device.type == "cpu":
            self._sample_store_staging_buffer = (
                self.sample_buffer[_esar, _esar].contiguous().clone().pin_memory()
            )
            if self.sample_type == "sample":
                self._sample_sample_staging_buffer = (
                    self.sample_buffer[_bsar, _bsar].contiguous().clone().pin_memory()
                )
            else:
                self._sample_episode_staging_buffer = (
                    self.sample_buffer[:, _bsar].contiguous().clone().pin_memory()
                )

        if self.stores_state_obs:
            # NOTE: for our purposes, we will assume dims are (B, ss, D)
            assert all([len(sample_obs[k].shape) == 3 for k in state_keys])

            all_sstacks = [sample_obs[k].shape[1] for k in state_keys]
            assert len(set(all_sstacks)) == 1
            state_stack = all_sstacks[0]

            # B, ss, D -> s, B, D
            state_sample_obs = TensorDict(
                {k: sample_obs[k].transpose(1, 0) for k in state_keys},
                batch_size=(state_stack, num_envs),
            )
            self.state_buffer = TensorDict(
                {
                    k: torch.empty(
                        (horizon + state_stack + 1, num_episodes, *state_sample_obs[k].shape[2:]),
                        dtype=state_sample_obs[k].dtype,
                        device=self.data_device,
                    )
                    for k in self.state_keys
                },
                batch_size=(horizon + state_stack + 1, num_episodes),
                device=self.data_device,
            )
            self._state_arange = torch.arange(
                state_stack + 1, device=self.data_device, dtype=torch.long
            )
            self._state_store_staging_buffer = None
            self._state_sample_staging_buffer = None
            self._state_episode_staging_buffer = None
            self.state_stack = state_stack
            if self.data_device.type == "cpu":
                self._state_store_staging_buffer = (
                    self.state_buffer[_esar.unsqueeze(0) + self._state_arange.unsqueeze(1), _esar]
                    .contiguous()
                    .clone()
                    .pin_memory()
                )
                if self.sample_type == "sample":
                    self._state_sample_staging_buffer = (
                        self.state_buffer[
                            _bsar.unsqueeze(0) + self._state_arange.unsqueeze(1), _bsar
                        ]
                        .contiguous()
                        .clone()
                        .pin_memory()
                    )
                else:
                    self._state_episode_staging_buffer = (
                        self.state_buffer[:, _bsar].contiguous().clone().pin_memory()
                    )

        if self.stores_pixel_obs:
            # NOTE: for our purposes, we will assume dims are (B, ps, H, W, C)
            assert all([len(sample_obs[k].shape) == 5 for k in pixel_keys])

            all_pstacks = [sample_obs[k].shape[1] for k in pixel_keys]
            assert len(set(all_pstacks)) == 1
            pixel_stack = all_pstacks[0]

            # B, ps, H, W, C -> ps, B, H, W, C
            pixel_sample_obs = TensorDict(
                {k: sample_obs[k].transpose(1, 0) for k in pixel_keys},
                batch_size=(pixel_stack, num_envs),
            )
            self.pixel_buffer = TensorDict(
                {
                    k: torch.empty(
                        (horizon + pixel_stack + 1, num_episodes, *pixel_sample_obs[k].shape[2:]),
                        dtype=pixel_sample_obs[k].dtype,
                        device=self.pixel_device,
                    )
                    for k in self.pixel_keys
                },
                batch_size=(horizon + pixel_stack + 1, num_episodes),
                device=self.pixel_device,
            )
            self._pixel_arange = torch.arange(
                pixel_stack + 1, device=self.pixel_device, dtype=torch.long
            )
            self._pixel_store_staging_buffer = None
            self._pixel_sample_staging_buffer = None
            self._pixel_episode_staging_buffer = None
            self.pixel_stack = pixel_stack
            if self.pixel_device.type == "cpu":
                self._pixel_store_staging_buffer = (
                    self.pixel_buffer[_esar.unsqueeze(0) + self._pixel_arange.unsqueeze(1), _esar]
                    .contiguous()
                    .clone()
                    .pin_memory()
                )
                if self.sample_type == "sample":
                    self._pixel_sample_staging_buffer = (
                        self.pixel_buffer[
                            _bsar.unsqueeze(0) + self._pixel_arange.unsqueeze(1), _bsar
                        ]
                        .contiguous()
                        .clone()
                        .pin_memory()
                    )
                else:
                    self._pixel_episode_staging_buffer = (
                        self.pixel_buffer[:, _bsar].contiguous().clone().pin_memory()
                    )

        self.num_episodes = num_episodes
        self.max_size = size
        self.num_envs = num_envs
        self.horizon = horizon
        self.batch_size = batch_size

        self.current_size = 0
        self.batch_start_episode = 0
        self.step_num = 0

        idx = torch.arange(size, dtype=torch.long, device=self.data_device)
        step_num = (idx // num_envs) % horizon
        episode = ((idx // num_envs) // horizon) * num_envs + (idx % num_envs)
        self._idx_to_coord_data = torch.stack((episode, step_num), dim=-1)
        self._idxs_d_staging = torch.empty(
            (self.batch_size,),
            device=self.data_device,
            dtype=torch.long,
            pin_memory=self.data_device.type == "cpu",
        )
        if self.data_device != self.pixel_device:
            self._idx_to_coord_pixel = self._idx_to_coord_data.to(self.pixel_device)
            self._idxs_px_staging = torch.empty(
                (self.batch_size,),
                device=self.pixel_device,
                dtype=torch.long,
                pin_memory=self.pixel_device.type == "cpu",
            )

        self._coord_to_idx_data = torch.empty(
            (horizon, num_episodes), device=self.data_device, dtype=torch.long
        )
        self._coord_to_idx_data[step_num, episode] = torch.arange(
            size, device=self.data_device, dtype=torch.long
        )
        self._valid_data = torch.zeros(size, dtype=torch.bool, device=self.data_device)
        self._valid_episodes = torch.zeros(num_episodes, dtype=torch.bool, device=self.data_device)
        if self.sample_type == "episode":
            self._sample = self._sample_episode

        self._store_stream = torch.cuda.Stream(self.output_device)
        self._sample_stream = torch.cuda.Stream(self.output_device)

        self._async_store = store_async
        self._async_prefetch = prefetch_queue_len is not None
        self._async_started = threading.Event()

        self._store_queue, self._store_thread = None, None
        self._prefetch_queue, self._prefetch_thread = None, None

        self._store_submitted = threading.Event()
        self._rb_nonempty = threading.Event()
        self._rb_full = threading.Event()

        self._submit_lock = threading.Lock() if self._async_store else nullcontext()
        self._async_start_lock = threading.Lock()

        self._closed, self._data_lock = threading.Event(), nullcontext()
        if self._async_store or self._async_prefetch:
            self._data_lock = threading.RLock()

            if self._async_store:
                self._store_queue = CloseableQueue(1)

            if self._async_prefetch:
                assert prefetch_queue_len > 0
                self._prefetch_queue = CloseableQueue(prefetch_queue_len)

        # NOTE: in store/sample called immediately after and main stream busy somehow
        self._sample_stream.wait_stream(torch.cuda.current_stream(self.output_device))
        self._store_stream.wait_stream(torch.cuda.current_stream(self.output_device))

    @property
    def stores_pixel_obs(self):
        return self.pixel_keys is not None

    @property
    def stores_state_obs(self):
        return self.state_keys is not None

    def start_async(self):
        with self._async_start_lock:
            if self._closed.is_set():
                raise RuntimeError("Replay buffer has been closed.")
            if self._async_started.is_set():
                return

            if self._async_store:
                self._store_thread = threading.Thread(target=self._store_loop, daemon=True)
                self._store_thread.start()
            if self._async_prefetch:
                self._prefetch_thread = threading.Thread(target=self._prefetch_loop, daemon=True)
                self._prefetch_thread.start()

            self._async_started.set()

    def extend(self, transition: TensorDict, real_dones: torch.Tensor | None = None):
        with self._submit_lock:
            if self._closed.is_set():
                raise RuntimeError("Replay buffer has been closed.")

            assert transition.device is not None and transition.device.type == "cuda"

            self._store_submitted.set()

            transition = transition.clone()
            if real_dones is not None:
                real_dones = real_dones.clone()

            # TODO: see if this is necessary without transition/real_dones on gpu
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(transition.device))

            if not self._async_store or not self._async_started.is_set():
                return self._extend(transition, event, real_dones)

            self._store_queue.put((transition, event, real_dones))

    def sample(self):
        if self._closed.is_set():
            raise RuntimeError("Replay buffer has been closed.")

        if not self._store_submitted.is_set():
            raise RuntimeError("Replay buffer is empty, cannot sample")
        self._rb_nonempty.wait()

        if not self._async_prefetch or not self._async_started.is_set():
            return self._sample()

        try:
            return self._prefetch_queue.get()
        except QueueClosed as e:
            raise RuntimeError("Replay buffer has been closed.") from e

    def _extend(
        self,
        transition: TensorDict,
        ready_event: torch.cuda.Event,
        real_dones: torch.Tensor | None = None,
    ):
        with self._data_lock:
            self._store_stream.wait_event(ready_event)
            with torch.cuda.stream(self._store_stream):
                bs = self.batch_start_episode
                be = bs + self.num_envs
                sn = self.step_num

                self.step_num += 1
                self.current_size = min(self.current_size + self.num_envs, self.max_size)
                if sn == 0:
                    self._valid_episodes[bs:be] = False
                if self.step_num == self.horizon:
                    if real_dones is not None:
                        assert real_dones.all()
                    self._valid_episodes[bs:be] = True
                    self.step_num = 0
                    self.batch_start_episode += self.num_envs
                if self.batch_start_episode == self.num_episodes:
                    self.batch_start_episode = 0
                    self._rb_full.set()

                if real_dones is not None:
                    assert real_dones.all() == real_dones.any()

                # get input data
                if self.stores_state_obs:
                    # (N, ss, D)
                    all_state_obs = transition.select(
                        *(("observations", k) for k in self.state_buffer.keys()),  # noqa: SIM118
                        *(("next_observations", k) for k in self.state_buffer.keys()),  # noqa: SIM118
                    )
                    all_state_obs.batch_size = (self.num_envs, self.state_stack)
                    # (N, ss, D) -> (ss, N, D)
                    all_state_obs = all_state_obs.transpose(1, 0).contiguous()

                    assert all_state_obs.shape[:2] == (self.state_stack, self.num_envs)
                    state_obs = all_state_obs["observations"]
                    state_next_obs = all_state_obs["next_observations"]

                if self.stores_pixel_obs:
                    # (N, ps, H, W, C)
                    all_pixel_obs = transition.select(
                        *(("observations", k) for k in self.pixel_buffer.keys()),  # noqa: SIM118
                        *(("next_observations", k) for k in self.pixel_buffer.keys()),  # noqa: SIM118
                    )
                    all_pixel_obs.batch_size = (self.num_envs, self.pixel_stack)
                    # (N, ps, H, W, C) -> (ps, N, H, W, C)
                    all_pixel_obs = all_pixel_obs.transpose(1, 0).contiguous()

                    assert all_pixel_obs.shape[:2] == (self.pixel_stack, self.num_envs)
                    pixel_obs = all_pixel_obs["observations"]
                    pixel_next_obs = all_pixel_obs["next_observations"]

                data_sample = transition.select(
                    "actions", "rewards", "terminations", "truncations", *self.extra_keys
                )

                # stage everything + sync if necessary (assuming input is always gpu)
                needs_sync = False
                if self.stores_state_obs and self._state_store_staging_buffer is not None:
                    needs_sync = True
                    if sn == 0:
                        self._state_store_staging_buffer[: self.state_stack].copy_(
                            state_obs, non_blocking=True
                        )
                    self._state_store_staging_buffer[self.state_stack].copy_(
                        state_next_obs[-1], non_blocking=True
                    )
                    state_obs = self._state_store_staging_buffer[:-1]
                    state_next_obs = self._state_store_staging_buffer[1:]

                if self.stores_pixel_obs and self._pixel_store_staging_buffer is not None:
                    needs_sync = True
                    if sn == 0:
                        self._pixel_store_staging_buffer[: self.pixel_stack].copy_(
                            pixel_obs, non_blocking=True
                        )
                    self._pixel_store_staging_buffer[self.pixel_stack].copy_(
                        pixel_next_obs[-1], non_blocking=True
                    )
                    pixel_obs = self._pixel_store_staging_buffer[:-1]
                    pixel_next_obs = self._pixel_store_staging_buffer[1:]

                if self._sample_store_staging_buffer is not None:
                    needs_sync = True
                    self._sample_store_staging_buffer.copy_(data_sample, non_blocking=True)
                    data_sample = self._sample_store_staging_buffer

                if needs_sync:
                    self._store_stream.synchronize()

                # store to buffer
                if self.stores_state_obs:
                    # NOTE: [sn:sn+ss+1, bs:be] is non-contiguous -> slow copy
                    if sn == 0:
                        for sidx in range(self.state_stack):
                            self.state_buffer[sn + sidx, bs:be].copy_(
                                state_obs[sidx], non_blocking=True
                            )
                    self.state_buffer[sn + self.state_stack, bs:be].copy_(
                        state_next_obs[-1], non_blocking=True
                    )

                if self.stores_pixel_obs:
                    # NOTE: [sn:sn+ps+1, bs:be] is non-contiguous -> slow copy
                    if sn == 0:
                        for pidx in range(self.pixel_stack):
                            self.pixel_buffer[sn + pidx, bs:be].copy_(
                                pixel_obs[pidx], non_blocking=True
                            )
                    self.pixel_buffer[sn + self.pixel_stack, bs:be].copy_(
                        pixel_next_obs[-1], non_blocking=True
                    )

                self.sample_buffer[sn, bs:be].copy_(data_sample, non_blocking=True)

                # update _valid_data
                if self.stores_pixel_obs and self.stores_state_obs:
                    data_idx_slice_max = sn + max(self.pixel_stack, self.state_stack) + 1
                elif self.stores_pixel_obs:
                    data_idx_slice_max = sn + self.pixel_stack + 1
                elif self.stores_state_obs:
                    data_idx_slice_max = sn + self.state_stack + 1
                else:
                    raise NotImplementedError()
                data_idx = self._coord_to_idx_data[
                    sn : min(data_idx_slice_max, self.horizon), bs:be
                ].flatten()
                self._valid_data[data_idx[: self.num_envs]] = True
                self._valid_data[data_idx[self.num_envs :]] = False

            self._store_stream.synchronize()
            if self.sample_type == "sample" or self.step_num == 0:
                self._rb_nonempty.set()

    def _sample(self):
        with self._data_lock:
            with torch.cuda.stream(self._sample_stream):
                # if self.current_size == 0:
                #     raise RuntimeError("Cannot sample from an empty replay buffer.")
                # valid_idxs = torch.nonzero(self._valid_data[: self.current_size], as_tuple=False).squeeze(1)
                # self._idxs_d_staging.copy_(
                #     valid_idxs[torch.randint(len(valid_idxs), (self.batch_size,), device=self.data_device)],
                #     non_blocking=True,
                # )
                if self.current_size == 0:
                    raise RuntimeError("Cannot sample from an empty replay buffer.")

                idxs = torch.randint(
                    self.current_size,
                    (self.batch_size,),
                    device=self.data_device,
                    generator=self._rng,
                )
                invalid_idxs = (~self._valid_data[idxs]).nonzero(as_tuple=False).flatten()

                while len(invalid_idxs) > 0:
                    idxs[invalid_idxs] = torch.randint(
                        self.current_size,
                        (len(invalid_idxs),),
                        device=self.data_device,
                        generator=self._rng,
                    )
                    invalid_idxs = invalid_idxs[~self._valid_data[idxs[invalid_idxs]]]

                self._idxs_d_staging.copy_(idxs, non_blocking=True)
                coords = self._idx_to_coord_data[self._idxs_d_staging]
                ep_nums_d = coords[:, 0]
                step_nums_d = coords[:, 1]

                if self.stores_pixel_obs:
                    if self.pixel_device != self.data_device:
                        self._idxs_px_staging.copy_(
                            self._idxs_d_staging, non_blocking=self.pixel_device.type != "cpu"
                        )
                        coords_px = self._idx_to_coord_pixel[self._idxs_px_staging]
                        ep_nums_px = coords_px[:, 0]
                        step_nums_px = coords_px[:, 1]
                    else:
                        step_nums_px = step_nums_d
                        ep_nums_px = ep_nums_d

                    _pixel_sns = step_nums_px.unsqueeze(0) + self._pixel_arange.unsqueeze(1)
                    if self._pixel_sample_staging_buffer is not None:
                        pixel_lin_idxs = (
                            _pixel_sns * self.num_episodes + ep_nums_px.unsqueeze(0)
                        ).reshape(-1)

                        self.pixel_buffer.view(-1).gather(
                            dim=0,
                            index=pixel_lin_idxs,
                            out=self._pixel_sample_staging_buffer.view(-1),
                        )

                        _pixel_obs = self._pixel_sample_staging_buffer
                    else:
                        _pixel_obs = self.pixel_buffer[_pixel_sns, ep_nums_px]
                    # ps, B, H, W, C -> B, ps, H, W, C
                    _pixel_obs = _pixel_obs.transpose(1, 0)
                    pixel_obs = _pixel_obs[:, :-1]
                    pixel_next_obs = _pixel_obs[:, 1:]
                    pixel_obs.batch_size = (self.batch_size,)
                    pixel_next_obs.batch_size = (self.batch_size,)

                if self.stores_state_obs:
                    _state_sns = step_nums_d.unsqueeze(0) + self._state_arange.unsqueeze(1)
                    _state_obs = self.state_buffer[_state_sns, ep_nums_d]
                    if self._state_sample_staging_buffer is not None:
                        self._state_sample_staging_buffer.copy_(_state_obs)
                        _state_obs = self._state_sample_staging_buffer
                    # ss, B, D -> B, ss, D
                    _state_obs = _state_obs.transpose(1, 0)
                    state_obs = _state_obs[:, :-1]
                    state_next_obs = _state_obs[:, 1:]
                    state_obs.batch_size = (self.batch_size,)
                    state_next_obs.batch_size = (self.batch_size,)

                sample = self.sample_buffer[step_nums_d, ep_nums_d]
                if self._sample_sample_staging_buffer is not None:
                    self._sample_sample_staging_buffer.copy_(sample)
                    sample = self._sample_sample_staging_buffer.select(
                        "actions", "rewards", "terminations", "truncations", *self.extra_keys
                    )
                sample = TensorDict(sample, device=None, batch_size=(self.batch_size,))

                obs = {}
                next_obs = {}
                if self.stores_state_obs:
                    obs.update(state_obs.to_dict())
                    next_obs.update(state_next_obs.to_dict())
                if self.stores_pixel_obs:
                    obs.update(pixel_obs.to_dict())
                    next_obs.update(pixel_next_obs.to_dict())
                sample["observations"] = TensorDict(obs, batch_size=(self.batch_size,), device=None)
                sample["next_observations"] = TensorDict(
                    next_obs, batch_size=(self.batch_size,), device=None
                )

                sample = sample.to(self.output_device, non_blocking=True).contiguous()

            self._sample_stream.synchronize()
        return sample

    def _sample_episode(self):
        with self._data_lock:
            with torch.cuda.stream(self._sample_stream):
                if self.current_size == 0:
                    raise RuntimeError("Cannot sample from an empty replay buffer.")

                idxs = torch.randint(
                    self.num_episodes,
                    (self.batch_size,),
                    device=self.data_device,
                    generator=self._rng,
                )
                invalid_idxs = (~self._valid_episodes[idxs]).nonzero(as_tuple=False).flatten()

                while len(invalid_idxs) > 0:
                    idxs[invalid_idxs] = torch.randint(
                        self.num_episodes,
                        (len(invalid_idxs),),
                        device=self.data_device,
                        generator=self._rng,
                    )
                    invalid_idxs = invalid_idxs[~self._valid_episodes[idxs[invalid_idxs]]]

                self._idxs_d_staging.copy_(idxs, non_blocking=True)
                ep_nums_d = self._idxs_d_staging

                if self.stores_pixel_obs:
                    if self.pixel_device != self.data_device:
                        self._idxs_px_staging.copy_(
                            self._idxs_d_staging, non_blocking=self.pixel_device.type != "cpu"
                        )
                        ep_nums_px = self._idxs_px_staging
                    else:
                        ep_nums_px = ep_nums_d

                    if self._pixel_episode_staging_buffer is not None:
                        pixel_lin_idxs = (
                            torch.arange(
                                self.horizon + self.pixel_stack + 1, device=self.pixel_device
                            ).unsqueeze(1)
                            * self.num_episodes
                            + ep_nums_px.unsqueeze(0)
                        ).reshape(-1)

                        self.pixel_buffer.view(-1).gather(
                            dim=0,
                            index=pixel_lin_idxs,
                            out=self._pixel_episode_staging_buffer.view(-1),
                        )

                        _pixel_obs = self._pixel_episode_staging_buffer
                    else:
                        _pixel_obs = self.pixel_buffer[:, ep_nums_px]
                    _pixel_obs = _pixel_obs.to(self.output_device, non_blocking=True)
                    # T+ps+1, B, H, W, C -> T+1, B, H, W, C, ps -> T+1, B, ps, H, W, C
                    # (obs at t+1 is next_obs at t; view only, no copy)
                    pixel_obs = _pixel_obs[: self.horizon + self.pixel_stack].apply(
                        lambda x: x.unfold(0, self.pixel_stack, 1).movedim(-1, 2),
                        batch_size=(self.horizon + 1, self.batch_size),
                    )

                if self.stores_state_obs:
                    _state_obs = self.state_buffer[:, ep_nums_d]
                    if self._state_episode_staging_buffer is not None:
                        self._state_episode_staging_buffer.copy_(_state_obs)
                        _state_obs = self._state_episode_staging_buffer
                    _state_obs = _state_obs.to(self.output_device, non_blocking=True)
                    # T+ss+1, B, D -> T+1, B, D, ss -> T+1, B, ss, D
                    state_obs = _state_obs[: self.horizon + self.state_stack].apply(
                        lambda x: x.unfold(0, self.state_stack, 1).movedim(-1, 2),
                        batch_size=(self.horizon + 1, self.batch_size),
                    )

                sample = self.sample_buffer[:, ep_nums_d]
                if self._sample_episode_staging_buffer is not None:
                    self._sample_episode_staging_buffer.copy_(sample)
                    sample = self._sample_episode_staging_buffer.select(
                        "actions", "rewards", "terminations", "truncations", *self.extra_keys
                    )
                sample = TensorDict(
                    sample, device=None, batch_size=(self.horizon, self.batch_size)
                ).to(self.output_device, non_blocking=True)

                obs = {}
                if self.stores_state_obs:
                    obs.update(state_obs.to_dict())
                if self.stores_pixel_obs:
                    obs.update(pixel_obs.to_dict())
                # NOTE: observations has T+1 steps (last is final next_obs), rest have T
                sample = TensorDict(
                    dict(
                        **sample.to_dict(),
                        observations=TensorDict(
                            obs, batch_size=(self.horizon + 1, self.batch_size), device=None
                        ),
                    ),
                    batch_size=(),
                    device=None,
                )

                sample = sample.contiguous()

            self._sample_stream.synchronize()
        return sample

    def _store_loop(self):
        while not self._closed.is_set():
            try:
                transition, event, real_dones = self._store_queue.get()
                self._extend(transition, event, real_dones)
            except QueueClosed:
                break
            except Exception:
                self.close()
                raise

    def _prefetch_loop(self):
        self._rb_nonempty.wait()
        while not self._closed.is_set():
            try:
                self._prefetch_queue.wait_not_full()
                batch = self._sample()
                self._prefetch_queue.put(batch)
            except QueueClosed:
                break
            except Exception:
                self.close()
                raise

    def close(self):
        self._closed.set()
        self._store_submitted.set()
        self._rb_nonempty.set()
        self._rb_full.set()

        cur = threading.current_thread()
        if self._async_store:
            self._store_queue.close()
            if self._store_thread is not None and self._store_thread is not cur:
                self._store_thread.join(timeout=1)

        if self._async_prefetch:
            self._prefetch_queue.close()
            if self._prefetch_thread is not None and self._prefetch_thread is not cur:
                self._prefetch_thread.join(timeout=1)

    def __del__(self):
        if hasattr(self, "_closed") and not self._closed.is_set():
            self.close()

    def is_full(self):
        return self._rb_full.is_set()

    def save(self, fp):
        with self._submit_lock:
            if self._async_store and self._async_started.is_set():
                raise NotImplementedError("need to add flush store queue still")
            with self._data_lock:
                state = {
                    "state_keys": self.state_keys,
                    "pixel_keys": self.pixel_keys,
                    #
                    "sample_buffer": self.sample_buffer,
                    #
                    "num_episodes": self.num_episodes,
                    "max_size": self.max_size,
                    "num_envs": self.num_envs,
                    "horizon": self.horizon,
                    "batch_size": self.batch_size,
                    #
                    "current_size": self.current_size,
                    "batch_start_episode": self.batch_start_episode,
                    "step_num": self.step_num,
                    #
                    "_valid_data": self._valid_data,
                    "_valid_episodes": self._valid_episodes,
                }
                if self.stores_state_obs:
                    state.update(
                        {
                            "state_buffer": self.state_buffer,
                            "state_stack": self.state_stack,
                        }
                    )
                if self.stores_pixel_obs:
                    state.update(
                        {
                            "pixel_buffer": self.pixel_buffer,
                            "pixel_stack": self.pixel_stack,
                        }
                    )
                torch.save(state, fp)

    def load(self, fp):
        with self._submit_lock:
            with self._data_lock:
                assert not self._store_submitted.is_set()
                assert not self._async_started.is_set()

                state = torch.load(fp, mmap=True, weights_only=False)

                assert state["num_episodes"] == self.num_episodes
                assert state["max_size"] == self.max_size
                assert state["num_envs"] == self.num_envs
                assert state["horizon"] == self.horizon
                # assert state["batch_size"] == self.batch_size
                assert state["state_keys"] == self.state_keys
                assert state["pixel_keys"] == self.pixel_keys

                self.current_size = state["current_size"]
                self.batch_start_episode = state["batch_start_episode"]
                self.step_num = state["step_num"]

                self.sample_buffer.copy_(state["sample_buffer"])
                self._valid_data.copy_(state["_valid_data"])
                self._valid_episodes.copy_(state["_valid_episodes"])
                if self.stores_state_obs:
                    assert self.state_stack <= state["state_stack"]
                    self.state_buffer.copy_(
                        state["state_buffer"][: self.horizon + self.state_stack + 1]
                    )
                if self.stores_pixel_obs:
                    assert self.pixel_stack <= state["pixel_stack"]
                    self.pixel_buffer.copy_(
                        state["pixel_buffer"][: self.horizon + self.pixel_stack + 1]
                    )

                if self.current_size > 0:
                    self._store_submitted.set()
                    self._rb_nonempty.set()
                else:
                    self._store_submitted.clear()
                    self._rb_nonempty.clear()

                if self.current_size == self.max_size:
                    self._rb_full.set()
                else:
                    self._rb_full.clear()