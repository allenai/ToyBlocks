"""The HL overlay (lookup-table colormap, blend only where the heatmap reaches, cached
text bands) paints the same pixels as a full-frame blend and a fresh text draw."""

from __future__ import annotations

import textwrap
from typing import Optional

import numpy as np
import pytest

from toyblocks.utils import visualization_utils as vu


def _reference(
    frame: np.ndarray, heatmap: Optional[np.ndarray] = None, text: Optional[str] = None, alpha: float = 0.5
) -> np.ndarray:
    """``overlay_heatmap_and_text`` before the speedup."""
    from PIL import Image, ImageDraw, ImageFont

    frame = np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8)
    H, W = frame.shape[:2]
    out = frame
    if heatmap is not None:
        hm = np.asarray(heatmap, dtype=np.float32)
        hm_max = float(hm.max()) if hm.size else 0.0
        if hm_max > 0.0:
            hm = hm / hm_max
            hm_img = Image.fromarray((np.clip(hm, 0.0, 1.0) * 255).astype(np.uint8)).resize(
                (W, H), Image.BILINEAR
            )
            hm_resized = np.asarray(hm_img, dtype=np.float32) / 255.0
            color = vu._apply_colormap(hm_resized) * 255.0
            a = (hm_resized * float(alpha))[..., None]
            out = np.clip((1.0 - a) * frame.astype(np.float32) + a * color, 0, 255).astype(np.uint8)
    if text:
        img = Image.fromarray(out)
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        char_w = max(1, draw.textlength("x", font=font))
        wrapped = textwrap.fill(text, width=max(8, int(W / char_w) - 1))
        x0, y0 = 3, 2
        bbox = draw.multiline_textbbox((x0, y0), wrapped, font=font)
        draw.rectangle([0, 0, W, bbox[3] + 2], fill=(0, 0, 0))
        draw.multiline_text((x0, y0), wrapped, fill=(255, 255, 255), font=font)
        out = np.asarray(img)
    return out


def _gaussian(h: int, w: int, cx: float, cy: float, sigma: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2)).astype(np.float32)


TEXTS = [None, "", "pick up the red block", "place the block_x on top of block_q " * 4]


@pytest.mark.parametrize("seed", range(6))
def test_overlay_matches_full_frame_blend(seed: int) -> None:
    rng = np.random.default_rng(seed)
    H, W = [(180, 320), (224, 224), (360, 640)][seed % 3]
    frame = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    original = frame.copy()
    heatmaps = [
        None,
        np.zeros((224, 224), np.float32),
        _gaussian(224, 224, *rng.uniform(0, 224, 2), sigma=rng.uniform(2, 20)),
        _gaussian(224, 224, -30.0, 100.0, 8.0),  # peak off the image
        rng.random((56, 56)).astype(np.float32),
    ]
    for hm in heatmaps:
        for text in TEXTS:
            got = vu.overlay_heatmap_and_text(frame, hm, text)
            assert np.array_equal(got, _reference(frame, hm, text)), (H, W, text)
    assert np.array_equal(frame, original)  # the input frame is never painted
