"""Batched GPU image augmentations (crop-zoom, rotation, color jitter, blur, resample, noise).

Images are ``(N, 3, H, W)`` float in ``[0, 1]``. Every aug is parameterized per image with pure
tensor ops, so it is safe under ``torch.compile`` and CUDA graph capture. Crop/rotate/jitter
defaults follow the ManiFlow recipe (crop 0.95, rotate +/-5 deg, jitter 0.3/0.4/0.5/0.08).

``build_aug_fn`` samples fresh params per image per call. ``ImageAugmenter`` samples them per
env (and camera) in ``reset`` and reuses them across an episode; only noise is per call, plus
color jitter for the (default 80%) share of episodes flagged to redraw it every frame.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import torch
import torch.nn.functional as F
from tensordict import TensorDict

# RGB <-> YIQ (NTSC) transforms; hue jitter is a per-image rotation of the IQ chroma plane
_RGB_TO_YIQ: tuple[tuple[float, float, float], ...] = (
    (0.299, 0.587, 0.114),
    (0.5959, -0.2746, -0.3213),
    (0.2115, -0.5227, 0.3112),
)
_YIQ_TO_RGB: tuple[tuple[float, float, float], ...] = (
    (1.0, 0.956, 0.619),
    (1.0, -0.272, -0.647),
    (1.0, -1.106, 1.703),
)
_LUMA_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)

_CONSTS: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

_COLOR_JITTER_KEYS: tuple[str, ...] = ("brightness", "contrast", "saturation", "hue")


def _get_consts(ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """(luma, yiq2rgb, rgb2yiq) on ref's device+dtype, cached: building them per call is a
    pageable host->device copy, which breaks CUDA graph capture (train.py captures the policy)."""
    key = (ref.device, ref.dtype)
    if key not in _CONSTS:
        _CONSTS[key] = (
            torch.tensor(_LUMA_WEIGHTS, device=ref.device, dtype=ref.dtype).view(1, 3, 1, 1),
            torch.tensor(_YIQ_TO_RGB, device=ref.device, dtype=ref.dtype),
            torch.tensor(_RGB_TO_YIQ, device=ref.device, dtype=ref.dtype),
        )
    return _CONSTS[key]


@dataclass
class ImageAugConfig:
    enabled: bool = False
    """master switch; when off no augmentation is built or applied"""
    crop_ratio: float = 0.95
    """random crop side ratio, resampled back to full resolution (zoom + shift); 1.0 disables"""
    rotate_deg: float = 5.0
    """+/- random rotation in degrees (zero-filled corners, torchvision-style); 0 disables"""
    brightness: float = 0.3
    """brightness factor sampled from 1 +/- brightness; 0 disables"""
    contrast: float = 0.4
    """contrast factor sampled from 1 +/- contrast; 0 disables"""
    saturation: float = 0.5
    """saturation factor sampled from 1 +/- saturation; 0 disables"""
    hue: float = 0.08
    """hue shift sampled from +/- hue as a fraction of a full turn; 0 disables"""
    blur_kernel_size: int = 9
    """gaussian blur kernel size in pixels (odd)"""
    blur_sigma: tuple[float, float] = (0.0, 1.0)
    """gaussian blur sigma range sampled per image; (0, 0) disables"""
    noise_std: float = 0.0  # 0.05
    """per-pixel gaussian noise std upper bound (in [0, 1] scale), sampled per image; 0 disables"""
    resample_2x_prob: float = 0.5
    """per-image probability of a bilinear 2x upsample then downsample back to the input size; 0 disables"""
    color_jitter_per_frame_prob: float = 0.8
    """``ImageAugmenter`` only: per-episode probability that an env redraws its color jitter every
    frame instead of holding it for the episode; 0 keeps jitter constant within every episode"""


def _uniform(shape: tuple[int, ...], lo: float, hi: float, device: torch.device) -> torch.Tensor:
    return torch.empty(shape, device=device, dtype=torch.float32).uniform_(lo, hi)


def sample_params(
    config: ImageAugConfig, shape: tuple[int, ...], device: torch.device
) -> dict[str, torch.Tensor]:
    """One set of per-image aug params (all but noise) with the given leading shape."""
    shift = 1.0 - config.crop_ratio
    return {
        "theta": _uniform(shape, -config.rotate_deg, config.rotate_deg, device) * (math.pi / 180.0),
        "tx": _uniform(shape, -shift, shift, device),
        "ty": _uniform(shape, -shift, shift, device),
        "brightness": _uniform(shape, 1.0 - config.brightness, 1.0 + config.brightness, device),
        "contrast": _uniform(shape, 1.0 - config.contrast, 1.0 + config.contrast, device),
        "saturation": _uniform(shape, 1.0 - config.saturation, 1.0 + config.saturation, device),
        "hue": _uniform(shape, -config.hue, config.hue, device) * (2.0 * math.pi),
        "blur_sigma": _uniform(shape, config.blur_sigma[0], config.blur_sigma[1], device),
        "resample_2x": torch.rand(shape, device=device) < config.resample_2x_prob,
    }


def _crop_rotate(
    x: torch.Tensor, crop_ratio: float, theta: torch.Tensor, tx: torch.Tensor, ty: torch.Tensor
) -> torch.Tensor:
    """Crop of side ``crop_ratio`` shifted by (tx, ty) + rotation, resampled to full resolution."""
    cos = torch.cos(theta) * crop_ratio
    sin = torch.sin(theta) * crop_ratio
    mat = torch.stack(
        [torch.stack([cos, -sin, tx], dim=1), torch.stack([sin, cos, ty], dim=1)], dim=1
    )
    grid = F.affine_grid(mat.to(x.dtype), list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


def _color_jitter(
    x: torch.Tensor, config: ImageAugConfig, p: dict[str, torch.Tensor]
) -> torch.Tensor:
    n = x.shape[0]
    luma, yiq2rgb, rgb2yiq = _get_consts(x)
    if config.brightness > 0.0:
        x = x * p["brightness"].view(n, 1, 1, 1)
    if config.contrast > 0.0:
        mean = (x * luma).sum(dim=1, keepdim=True).mean(dim=(2, 3), keepdim=True)
        x = (x - mean) * p["contrast"].view(n, 1, 1, 1) + mean
    if config.saturation > 0.0:
        gray = (x * luma).sum(dim=1, keepdim=True)
        x = gray + (x - gray) * p["saturation"].view(n, 1, 1, 1)
    if config.hue > 0.0:
        angle = p["hue"].to(x.dtype)
        cos, sin = torch.cos(angle), torch.sin(angle)
        ones, zeros = torch.ones_like(angle), torch.zeros_like(angle)
        rot = torch.stack(
            [
                torch.stack([ones, zeros, zeros], dim=1),
                torch.stack([zeros, cos, -sin], dim=1),
                torch.stack([zeros, sin, cos], dim=1),
            ],
            dim=1,
        )
        mat = yiq2rgb @ rot @ rgb2yiq
        x = torch.einsum("nij,njhw->nihw", mat, x)
    return x.clamp(0.0, 1.0)


def _gaussian_blur(x: torch.Tensor, kernel_size: int, sigma: torch.Tensor) -> torch.Tensor:
    """Separable gaussian blur with a per-image sigma."""
    n, c, h, w = x.shape
    sig = sigma.to(x.dtype).clamp_min(1e-3)
    t = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - (kernel_size - 1) / 2.0
    kernel = torch.exp(-(t.view(1, kernel_size) ** 2) / (2.0 * sig.view(n, 1) ** 2))
    kernel = kernel / kernel.sum(dim=1, keepdim=True)
    weight = (
        kernel.view(n, 1, 1, 1, kernel_size)
        .expand(n, c, 1, 1, kernel_size)
        .reshape(n * c, 1, 1, kernel_size)
    )
    x = x.reshape(1, n * c, h, w)
    x = F.conv2d(x, weight, padding=(0, kernel_size // 2), groups=n * c)
    x = F.conv2d(
        x, weight.reshape(n * c, 1, kernel_size, 1), padding=(kernel_size // 2, 0), groups=n * c
    )
    return x.reshape(n, c, h, w)


def _resample_2x(x: torch.Tensor, apply: torch.Tensor) -> torch.Tensor:
    """Bilinear 2x upsample then back down to the input size, on the images selected by ``apply``."""
    n, _, h, w = x.shape
    up = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
    down = F.interpolate(up, size=(h, w), mode="bilinear", align_corners=False)
    return torch.where(apply.view(n, 1, 1, 1), down, x)


def apply_aug(x: torch.Tensor, config: ImageAugConfig, p: dict[str, torch.Tensor]) -> torch.Tensor:
    """Apply the aug pipeline to ``(N, 3, H, W)`` images with per-image params ``p`` of shape
    ``(N,)``; gaussian noise is sampled fresh every call."""
    if config.crop_ratio < 1.0 or config.rotate_deg > 0.0:
        x = _crop_rotate(x, config.crop_ratio, p["theta"], p["tx"], p["ty"])
    x = _color_jitter(x, config, p)
    if config.blur_sigma[1] > 0.0:
        x = _gaussian_blur(x, config.blur_kernel_size, p["blur_sigma"])
    if config.resample_2x_prob > 0.0:
        x = _resample_2x(x, p["resample_2x"])
    if config.noise_std > 0.0:
        std = _uniform((x.shape[0],), 0.0, config.noise_std, x.device).to(x.dtype)
        x = (x + torch.randn_like(x) * std.view(-1, 1, 1, 1)).clamp(0.0, 1.0)
    return x


def _aug_fn(config: ImageAugConfig, x: torch.Tensor) -> torch.Tensor:
    return apply_aug(x, config, sample_params(config, (x.shape[0],), x.device))


def build_aug_fn(config: ImageAugConfig) -> Callable[[torch.Tensor], torch.Tensor]:
    """Stateless aug: fresh params per image per call. Partial with cfg to stay picklable."""
    assert config.blur_kernel_size % 2 == 1, "blur_kernel_size must be odd"
    return partial(_aug_fn, config)


class ImageAugmenter:
    """Episodic aug on policy rgb obs ``(B[, PS], H, W, 3 * num_cams)`` uint8, ``B == num_envs``.

    Params are sampled per (env, camera) in :meth:`reset` and shared across the frame stack;
    noise is resampled every call. Each reset also flags each env, with probability
    ``config.color_jitter_per_frame_prob``, to redraw its color jitter every call for that
    episode; the other envs hold the episodic jitter. Params live in fixed tensors so ``reset``
    and ``__call__`` are safe inside compiled / CUDA-graph-captured functions.
    """

    def __init__(
        self, config: ImageAugConfig, num_envs: int, num_cams: int, device: torch.device
    ) -> None:
        assert config.blur_kernel_size % 2 == 1, "blur_kernel_size must be odd"
        self.config = config
        self.num_envs = num_envs
        self.num_cams = num_cams
        self.device = torch.device(device)
        self.params = sample_params(config, (num_envs, num_cams), self.device)
        self.jitter_per_frame = self._sample_jitter_per_frame()

    def _sample_jitter_per_frame(self) -> torch.Tensor:
        """Per-env bool ``(num_envs, 1)``: redraw color jitter every call this episode."""
        return (
            torch.rand((self.num_envs, 1), device=self.device)
            < self.config.color_jitter_per_frame_prob
        )

    def reset(self, env_mask: torch.Tensor | None = None) -> None:
        """Resample params for the envs in ``env_mask`` (bool ``(num_envs,)``), or all if None."""
        new = sample_params(self.config, (self.num_envs, self.num_cams), self.device)
        new_jitter_per_frame = self._sample_jitter_per_frame()
        if env_mask is None:
            self.jitter_per_frame.copy_(new_jitter_per_frame)
        else:
            self.jitter_per_frame.copy_(
                torch.where(env_mask.view(-1, 1), new_jitter_per_frame, self.jitter_per_frame)
            )
        for key, value in self.params.items():
            if env_mask is None:
                value.copy_(new[key])
            else:
                value.copy_(torch.where(env_mask.view(-1, 1), new[key], value))

    def __call__(self, rgb: torch.Tensor) -> torch.Tensor:
        stacked = rgb.ndim == 5
        if not stacked:
            rgb = rgb.unsqueeze(1)
        b, ps, h, w, c = rgb.shape
        assert b == self.num_envs and c == 3 * self.num_cams, rgb.shape
        x = rgb.permute(0, 1, 4, 2, 3).reshape(b * ps * self.num_cams, 3, h, w).float() / 255.0
        params = dict(self.params)
        if self.config.color_jitter_per_frame_prob > 0.0:
            fresh = sample_params(self.config, (b, self.num_cams), self.device)
            for key in _COLOR_JITTER_KEYS:
                params[key] = torch.where(self.jitter_per_frame, fresh[key], self.params[key])
        p = {
            key: value.view(b, 1, self.num_cams).expand(b, ps, self.num_cams).reshape(-1)
            for key, value in params.items()
        }
        x = apply_aug(x, self.config, p)
        x = (x.clamp(0.0, 1.0) * 255.0).to(torch.uint8)
        x = x.reshape(b, ps, c, h, w).permute(0, 1, 3, 4, 2)
        return x if stacked else x.squeeze(1)

    def augment_obs(self, obs):
        """Shallow copy of a policy obs (dict or TensorDict) with its "rgb" augmented."""
        obs = obs.clone(recurse=False) if isinstance(obs, TensorDict) else {**obs}
        obs["rgb"] = self(obs["rgb"])
        return obs