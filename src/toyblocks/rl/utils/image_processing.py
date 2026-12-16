from __future__ import annotations

import torch
import torch.nn.functional as F


def squish_resize(images: torch.Tensor, camera_size: int = 224) -> torch.Tensor:
    """Squish the longer spatial dim down to the shorter one, then downsample to camera_size.

    e.g. 1280x720 -> 720x720 -> 224x224. Since interpolation scales each axis independently,
    the two steps collapse into a single non-uniform antialiased resize straight to
    (camera_size, camera_size), so the image is only filtered once.

    Args:
        images: channels-last images with at least one batch dim, ``(..., H, W, C)``,
            uint8 or float. Extra leading dims (e.g. a frame stack) are treated as batch.
        camera_size: output height and width.

    Returns:
        ``(..., camera_size, camera_size, C)`` with the input's dtype and device.
    """
    assert images.ndim >= 4, f"expected (..., H, W, C) with a batch dim, got {images.shape}"
    *batch_dims, height, width, channels = images.shape

    flat = images.reshape(-1, height, width, channels).permute(0, 3, 1, 2)  # (N, C, H, W)
    input_dtype = images.dtype
    if not torch.is_floating_point(flat):
        flat = flat.float()

    out = F.interpolate(
        flat,
        size=(camera_size, camera_size),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )

    if not torch.is_floating_point(images):
        out = out.round_().clamp_(0, 255).to(input_dtype)
    return out.permute(0, 2, 3, 1).reshape(*batch_dims, camera_size, camera_size, channels)