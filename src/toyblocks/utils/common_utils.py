from __future__ import annotations

import torch
import numpy as np
from typing import Any, overload
@overload
def to_numpy(x: dict) -> dict: ...
@overload
def to_numpy(x: list) -> list: np.ndarray: ...
@overload
def to_numpy(x: np.ndarray) -> np.ndarray: ...
@overload
def to_numpy(x: torch.Tensor) -> np.ndarray: ...
def to_numpy(x: torch.Tensor | list | dict):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    elif isinstance(x, np.ndarray):
        return x
    elif isinstance(x, list):
        return np.array(x)
    elif isinstance(x, dict):
        return {k: to_numpy(v) for k, v in x.items()}
    else:
        raise ValueError(f"Unsupported type: {type(x)}")

def per_env_hwc_uint8(frames: Any, env_idx: int) -> np.ndarray:
    """One env's ``(H, W, 3)`` uint8 frame from a batched or unbatched array.

    Takes camera RGB as the eval loop holds it, so the live obs arrives as a
    tensor on the sim device while a cached conditioning frame is already host
    numpy and already unbatched -- hence the conditional index. The env is
    indexed before the host copy: one frame crosses the bus per step instead of
    the whole batch. Alpha is dropped and float renders are scaled so callers
    always get the 3-channel uint8 grid they assume.
    """
    if torch.is_tensor(frames):
        if frames.ndim == 4:
            frames = frames[env_idx]
        arr = to_numpy(frames)
    else:
        arr = np.asarray(frames)
        if arr.ndim == 4:
            arr = arr[env_idx]
    if arr.ndim != 3:
        raise ValueError(f"expected (H, W, C) or (N, H, W, C) frames; got {arr.shape}")
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.floating):
        arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
    return arr

def to_torch(x: dict, device: torch.device | str | None = None) -> dict:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    elif isinstance(x, np.ndarray):
        return torch.from_numpy(x).to(device)
    elif isinstance(x, list):
        return torch.tensor(x).to(device)
    elif isinstance(x, dict):
        return {k: to_torch(v, device=device) for k, v in x.items()}

def torch_clone_dict(data: dict) -> dict:
    """
    Recursively clones all torch tensors in a dictionary.
    If the input was a torch tensor, it will return a clone of the tensor.
    """
    if isinstance(data, torch.Tensor):
        return data.clone()

    output_dict = {}
    for key, value in data.items():
        if isinstance(value, dict):
            output_dict[key] = torch_clone_dict(value)
        elif isinstance(value, torch.Tensor):
            output_dict[key] = value.clone()
        else:
            output_dict[key] = value
    return output_dict

def flatten_state_dict(state_dict: dict) -> dict:
    """
    Flattens a nested dictionary into a single vector
    """
    states = []
    for value in state_dict.values():
        if isinstance(value, dict):
            sub = flatten_state_dict(value)
            if sub is None:
                continue  # empty sub-group contributes no elements
            states.append(sub)
        elif isinstance(value, torch.Tensor):
            states.append(value)
        elif isinstance(value, np.ndarray):
            states.append(value)
        else:
            states.append(value)
    if not states:
        return None  # empty group: no elements to concatenate
    if isinstance(states[0], torch.Tensor):
        return torch.cat(states, dim=-1)
    elif isinstance(states[0], np.ndarray):
        return np.concatenate(states, axis=-1)
    else:
        raise ValueError(f"Unsupported type: {type(states[0])}")