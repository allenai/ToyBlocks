import os
import textwrap
from typing import Optional

import imageio
import numpy as np
import torch
import tqdm


# Default colormap for heatmap overlays. "turbo" is matplotlib's perceptually
# smoother drop-in for jet, giving a cleaner heat-glow look than a hand-rolled
# rainbow. Swap for any matplotlib colormap name (e.g. "inferno", "magma").
HEATMAP_COLORMAP = "turbo"


def _apply_colormap(x: np.ndarray, cmap: str = HEATMAP_COLORMAP) -> np.ndarray:
    """Map intensities in ``[0, 1]`` (HxW) to RGB floats in ``[0, 1]`` (HxWx3)
    using a matplotlib colormap."""
    import matplotlib

    x = np.clip(x, 0.0, 1.0)
    rgb = matplotlib.colormaps[cmap](x)[..., :3]  # drop alpha
    return np.asarray(rgb, dtype=np.float32)


_COLORMAP_LUT: dict[str, np.ndarray] = {}
_TEXT_BAND_CACHE: dict[tuple[str, int, int], np.ndarray] = {}
_TEXT_BAND_CACHE_MAX = 1024


def _colormap_lut(cmap: str = HEATMAP_COLORMAP) -> np.ndarray:
    """``(256, 3)`` float32: ``_apply_colormap(k / 255) * 255`` for every uint8 level ``k``."""
    if cmap not in _COLORMAP_LUT:
        levels = np.arange(256, dtype=np.float32) / 255.0
        _COLORMAP_LUT[cmap] = _apply_colormap(levels, cmap) * 255.0
    return _COLORMAP_LUT[cmap]


def _text_band(text: str, H: int, W: int) -> np.ndarray:
    """The top rows ``overlay_heatmap_and_text`` paints for ``text``: a black band with the
    wrapped text, independent of the frame under it (the band covers it)."""
    key = (text, H, W)
    band = _TEXT_BAND_CACHE.get(key)
    if band is None:
        from PIL import Image, ImageDraw, ImageFont

        img = Image.fromarray(np.zeros((H, W, 3), dtype=np.uint8))
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default()
        # Wrap on an estimate of characters-per-line for the frame width.
        char_w = max(1, draw.textlength("x", font=font))
        wrapped = textwrap.fill(text, width=max(8, int(W / char_w) - 1))
        x0, y0 = 3, 2
        bbox = draw.multiline_textbbox((x0, y0), wrapped, font=font)
        draw.rectangle([0, 0, W, bbox[3] + 2], fill=(0, 0, 0))
        draw.multiline_text((x0, y0), wrapped, fill=(255, 255, 255), font=font)
        band = np.asarray(img)[: min(H, int(bbox[3]) + 3)].copy()
        if len(_TEXT_BAND_CACHE) >= _TEXT_BAND_CACHE_MAX:
            _TEXT_BAND_CACHE.clear()
        _TEXT_BAND_CACHE[key] = band
    return band


def overlay_heatmap_and_text(
    frame: np.ndarray,
    heatmap: Optional[np.ndarray] = None,
    text: Optional[str] = None,
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a conditioning ``heatmap`` (``HEATMAP_COLORMAP``) onto an RGB ``frame`` and draw ``text``.

    Args:
        frame: ``HxWx3`` uint8 RGB image (the camera view the heatmap is aligned to).
        heatmap: 2D float array (any resolution; resized to the frame). Values are
            normalized by their own max, so a Gaussian peak reads as full color and
            an all-zero map (language-only step) leaves the frame untouched.
        text: HL language instruction drawn top-left over a dark band. Skipped when
            empty.
        alpha: peak opacity of the colored heatmap overlay.

    Returns an ``HxWx3`` uint8 RGB image.

    Runs per env per recorded frame, so the colormap is a 256-level lookup (the resized
    heatmap is uint8), only pixels the heatmap reaches are blended, and text bands are
    cached; the pixels match a full-frame blend and a fresh text draw.
    """
    from PIL import Image

    # astype copies, so ``out`` is ours to paint in place.
    out = np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8)
    H, W = out.shape[:2]

    if heatmap is not None:
        hm = np.asarray(heatmap, dtype=np.float32)
        hm_max = float(hm.max()) if hm.size else 0.0
        if hm_max > 0.0:
            hm = hm / hm_max
            hm_u8 = np.asarray(
                Image.fromarray((np.clip(hm, 0.0, 1.0) * 255).astype(np.uint8)).resize(
                    (W, H), Image.BILINEAR
                )
            )
            rows = np.flatnonzero(hm_u8.any(axis=1))
            if rows.size:  # zero-weight pixels keep the frame exactly
                cols = np.flatnonzero(hm_u8.any(axis=0))
                r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
                levels = hm_u8[r0:r1, c0:c1]
                hm_resized = levels.astype(np.float32) / 255.0
                color = _colormap_lut()[levels]
                a = (hm_resized * float(alpha))[..., None]
                out[r0:r1, c0:c1] = np.clip(
                    (1.0 - a) * out[r0:r1, c0:c1].astype(np.float32) + a * color, 0, 255
                ).astype(np.uint8)

    if text:
        band = _text_band(text, H, W)
        out[: band.shape[0]] = band

    return out


# Ai2 pink (#F0529C), as the sim2real GUI's target marker.
TARGET_RING_RGB: tuple[int, int, int] = (240, 82, 156)


def draw_target_ring(
    frame: np.ndarray,
    heatmap: Optional[np.ndarray],
    *,
    radius: float = 18.0,
    width: int = 3,
) -> np.ndarray:
    """Mark the target point on an RGB ``frame`` with a pink ring at the ``heatmap`` peak.

    Args:
        frame: ``HxWx3`` uint8 RGB image the heatmap is aligned to.
        heatmap: 2D float array (any resolution; its peak is scaled to the frame). An
            all-zero or missing map (language-only step) leaves the frame unmarked.
        radius: ring radius in frame pixels.
        width: ring line width in frame pixels.

    Returns an ``HxWx3`` uint8 RGB image.
    """
    from PIL import Image, ImageDraw

    out = np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8)
    if heatmap is None:
        return out
    hm = np.asarray(heatmap, dtype=np.float32)
    if hm.ndim != 2 or not hm.size or float(hm.max()) <= 0.0:
        return out
    row, col = np.unravel_index(int(np.argmax(hm)), hm.shape)
    H, W = out.shape[:2]
    u = (col + 0.5) * W / hm.shape[1] - 0.5
    v = (row + 0.5) * H / hm.shape[0] - 0.5
    img = Image.fromarray(out)
    ImageDraw.Draw(img).ellipse(
        [u - radius, v - radius, u + radius, v + radius], outline=TARGET_RING_RGB, width=width
    )
    return np.asarray(img)


def draw_push_target(
    frame: np.ndarray, xy: np.ndarray, target_xy: np.ndarray
) -> np.ndarray:
    """Mark a push_align target on an RGB ``frame``: a line from ``xy`` (the pushed block)
    to a ring at ``target_xy`` (the block it is pushed against), both in frame pixels.

    Returns an ``HxWx3`` uint8 RGB image.
    """
    from PIL import Image, ImageDraw

    img = Image.fromarray(np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    u, v = float(xy[0]), float(xy[1])
    tu, tv = float(target_xy[0]), float(target_xy[1])
    color = (0, 255, 255)
    radius = 9.0
    draw.line([(u, v), (tu, tv)], fill=color, width=2)
    draw.ellipse([tu - radius, tv - radius, tu + radius, tv + radius], outline=color, width=2)
    return np.asarray(img)


def overlay_hl_input_debug(
    frame: np.ndarray,
    *,
    prev_action: str,
    prompt: str,
    hl_output: str,
) -> np.ndarray:
    """Burn the exact Molmo2 previous-action / prompt / output onto ``frame``.

    ``prev_action`` is the string that was prepended as ``Previous action:``
    (empty on the first HL call of an episode). ``prompt`` is the full question
    Molmo2 received. ``hl_output`` is the model's latest raw string.
    """
    from PIL import Image, ImageDraw, ImageFont

    frame = np.ascontiguousarray(np.asarray(frame)[..., :3]).astype(np.uint8)
    _, W = frame.shape[:2]
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    char_w = max(1, draw.textlength("x", font=font))
    wrap = max(8, int(W / char_w) - 1)
    prev_label = prev_action if prev_action else "(none — first HL call of episode)"
    lines = [
        f"PREV: {prev_label}",
        f"PROMPT: {prompt}" if prompt else "PROMPT: (none)",
        f"OUT: {hl_output}" if hl_output else "OUT: (none)",
    ]
    wrapped = "\n".join(textwrap.fill(line, width=wrap) for line in lines)
    x0, y0 = 3, 2
    bbox = draw.multiline_textbbox((x0, y0), wrapped, font=font)
    draw.rectangle([0, 0, W, bbox[3] + 2], fill=(0, 0, 0))
    draw.multiline_text((x0, y0), wrapped, fill=(255, 255, 255), font=font)
    return np.asarray(img)


def images_to_video(
    images: list[np.ndarray],
    output_dir: str,
    video_name: str,
    fps: int = 10,
    quality: float | None = 9,
    verbose: bool = True,
    **kwargs,
):
    r"""Calls imageio to run FFMPEG on a list of images. For more info on
    parameters, see https://imageio.readthedocs.io/en/stable/format_ffmpeg.html
    Args:
        images: The list of images. Images should be HxWx3 in RGB order.
        output_dir: The folder to put the video in.
        video_name: The name for the video.
        fps: Frames per second for the video. Not all values work with FFMPEG,
            use at your own risk.
        quality: Default is 5. Uses variable bit rate. Highest quality is 10,
            lowest is 0.  Set to None to prevent variable bitrate flags to
            FFMPEG so you can manually specify them using output_params
            instead. Specifying a fixed bitrate using ‘bitrate’ disables
            this parameter.
    References:
        https://github.com/facebookresearch/habitat-lab/blob/main/habitat/utils/visualizations/utils.py
    """
    assert 0 <= quality <= 10
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    video_name = video_name.replace(" ", "_").replace("\n", "_") + ".mp4"
    output_path = os.path.join(output_dir, video_name)
    writer = imageio.get_writer(output_path, fps=fps, quality=quality, **kwargs)
    if verbose:
        print(f"Video created: {output_path}")
        images_iter = tqdm.tqdm(images)
    else:
        images_iter = images
    for im in images_iter:
        writer.append_data(im)
    writer.close()


def tile_images(images: list[np.ndarray | torch.Tensor], nrows=1) -> np.ndarray | torch.Tensor:
    """
    Tile multiple images to a single image comprised of nrows and an appropriate number of columns to fit all the images.
    The images can also be batched (e.g. of shape (B, H, W, C)), but give images must all have the same batch size.

    if nrows is 1, images can be of different sizes. If nrows > 1, they must all be the same size.
    """
    # Sort images in descending order of vertical height
    batched = False
    if len(images[0].shape) == 4:
        batched = True
    if nrows == 1:
        images = sorted(images, key=lambda x: x.shape[0 + batched], reverse=True)

    columns = []
    if batched:
        max_h = images[0].shape[1] * nrows
        cur_h = 0
        cur_w = images[0].shape[2]
    else:
        max_h = images[0].shape[0] * nrows
        cur_h = 0
        cur_w = images[0].shape[1]

    # Arrange images in columns from left to right
    column = []
    for im in images:
        if cur_h + im.shape[0 + batched] <= max_h and cur_w == im.shape[1 + batched]:
            column.append(im)
            cur_h += im.shape[0 + batched]
        else:
            columns.append(column)
            column = [im]
            cur_h, cur_w = im.shape[0 + batched : 2 + batched]
    columns.append(column)

    # Tile columns
    total_width = sum(x[0].shape[1 + batched] for x in columns)

    is_torch = False
    if torch is not None:
        is_torch = isinstance(images[0], torch.Tensor)

    output_shape = (max_h, total_width, 3)
    if batched:
        output_shape = (images[0].shape[0], max_h, total_width, 3)
    if is_torch:
        output_image = torch.zeros(output_shape, dtype=images[0].dtype)
    else:
        output_image = np.zeros(output_shape, dtype=images[0].dtype)
    cur_x = 0
    for column in columns:
        cur_w = column[0].shape[1 + batched]
        next_x = cur_x + cur_w
        if is_torch:
            column_image = torch.concatenate(column, dim=0 + batched)
        else:
            column_image = np.concatenate(column, axis=0 + batched)
        cur_h = column_image.shape[0 + batched]
        output_image[..., :cur_h, cur_x:next_x, :] = column_image
        cur_x = next_x
    return output_image


def put_info_on_image(image: np.ndarray, info: dict[str, object]) -> np.ndarray:
    """Draw compact key/value information in the top-left of an RGB image."""
    from PIL import Image, ImageDraw, ImageFont

    lines = [f"{key}: {_format_video_value(value)}" for key, value in info.items()]
    if not lines:
        return image

    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(pil_image)
    font = ImageFont.load_default()
    line_height = 13
    for row, line in enumerate(lines):
        draw.text(
            (4, 3 + row * line_height),
            line,
            fill=(0, 255, 0),
            font=font,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return np.asarray(pil_image)


def _format_video_value(value: object) -> str:
    """Format scalar or short vector values for a video overlay."""
    array = np.asarray(value)
    if array.ndim == 0:
        item = array.item()
        if isinstance(item, float):
            return f"{item:.3f}"
        return str(item)
    return np.array2string(
        array,
        precision=2,
        threshold=8,
        edgeitems=3,
        max_line_width=1_000_000,
    ).replace("\n", " ")