"""torch companion packages load against the venv's torch (pyproject [tool.uv] override pins).

Skipped where a package is not installed (the CPU CI lane installs torch alone).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.mark.skipif(
    importlib.util.find_spec("torchaudio") is None, reason="torchaudio not installed"
)
def test_torchaudio_loads() -> None:
    # transformers imports torchaudio whenever it is installed, so a build for another torch kills
    # the maniflow policy server at startup
    import torchaudio.functional as F

    assert F.resample(torch.zeros(1, 160), 16000, 8000).shape == (1, 80)


@pytest.mark.skipif(
    any(importlib.util.find_spec(m) is None for m in ("torchcodec", "lerobot")),
    reason="torchcodec / lerobot not installed",
)
def test_lerobot_torchcodec_decodes(tmp_path: Path) -> None:
    # lerobot decodes dataset videos with torchcodec whenever it is installed
    import av
    from lerobot.datasets.video_utils import decode_video_frames_torchcodec

    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(10):
            frame = np.full((48, 64, 3), 20 * i, dtype=np.uint8)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())

    frames = decode_video_frames_torchcodec(path, [0.0, 0.5], tolerance_s=1e-3)
    assert frames.shape == (2, 3, 48, 64)
    assert frames[1].mean() > frames[0].mean()
