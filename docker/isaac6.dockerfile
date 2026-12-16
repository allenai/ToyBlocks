# ToyBlocks image: Isaac Sim 6.1 / Isaac Lab 3.0 (pinned fork namanpshah/IsaacLab, ./IsaacLab) with
# Newton, cuRobo v2, LeRobot 0.4.3 and the ManiFlow policy-server deps, for vecgen data generation
# and the queue-driven eval (scripts/launch_eval.py).
#
# Build with docker/build_isaac6_image.sh: the context is a fresh blobless clone of the repository
# at the requested ref, with the curobo, IsaacLab, maniflow-tb and molmo2 submodules.
# The repo is at /root/toyblocks and the venv at /root/.venv.
#
# torch is 2.15 from PyPI (pyproject.toml's pin), a CUDA 13.2 build: the host needs NVIDIA driver
# 580.65 or newer, as for the local install (docs: Isaac 6 installation).

FROM ubuntu:24.04 AS build

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -q \
    && apt-get install -y --no-install-recommends ca-certificates curl git build-essential \
    && rm -rf /var/lib/apt/lists/*

ADD https://astral.sh/uv/install.sh /uv-installer.sh
RUN UV_INSTALL_DIR=/usr/local/bin sh /uv-installer.sh && rm /uv-installer.sh

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    OMNI_KIT_ACCEPT_EULA=YES
RUN uv venv /root/.venv --python 3.12
ENV VIRTUAL_ENV=/root/.venv \
    PATH="/root/.venv/bin:$PATH"

COPY . /root/toyblocks
WORKDIR /root/toyblocks

# ToyBlocks exactly as the local install (README, Isaac 6 installation docs): torch from PyPI,
# Isaac Sim 6.1 from pypi.nvidia.com, Isaac Lab editable from ./IsaacLab, cuRobo v2 built in
# isolation, vecgen with the RL skills, the maniflow extra (maniflow-tb ManiFlow server, molmo2 HL)
# and the rl extra (SAC training). /root/.venv/uv-args stays empty: older eval specs pass it to uv.
RUN uv pip install -e ".[dev,isaac,vecgen,maniflow,rl]" \
    && : > /root/.venv/uv-args

RUN get-toyblocks-assets --asset-manifest asset_manifest.json \
    && python -c "import torch, warp, newton, isaaclab, curobo.scene, lerobot, timm, numba, msgpack, dacite, torchrl, hvla, olmo; \
from toyblocks.rl.agents.make import make_agent; \
from lerobot.datasets.lerobot_dataset import LeRobotDataset; \
print('imports ok; torch', torch.__version__, 'warp', warp.__version__, 'newton', newton.__version__)" \
    && python -c "import torch, torchaudio; \
from transformers import AutoProcessor; \
from hvla.model.modules.maniflow.flow_policy import ManiFlowMultiModalPolicy; \
print('policy imports ok; torchaudio', torchaudio.__version__)"

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
# git/ssh; the X11 / GL / EGL / Vulkan client libraries Isaac Sim loads; FFmpeg 6 shared
# libraries (torchcodec) and the ffmpeg CLI (expert clip extraction).
RUN apt-get update -q \
    && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg git git-lfs openssh-client jq ffmpeg tmux \
        libgl1 libegl1 libglu1-mesa libvulkan1 libglib2.0-0t64 libgomp1 \
        libx11-6 libxext6 libxrender1 libxt6t64 libxrandr2 libxinerama1 libxcursor1 libxi6 \
        libsm6 libice6 libxkbcommon0 \
        libavcodec60 libavformat60 libavutil58 libavdevice60 libavfilter9 libswscale7 \
        libswresample4 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /usr/local/bin/uv /usr/local/bin/uvx /usr/local/bin/
COPY --from=build /opt/uv-python /opt/uv-python
COPY --from=build /root/.venv /root/.venv
COPY --from=build /root/toyblocks /root/toyblocks
# get-toyblocks-assets keeps the assets here and symlinks them into /root/toyblocks/assets
COPY --from=build /root/.toyblocks /root/.toyblocks

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy \
    VIRTUAL_ENV=/root/.venv \
    PATH="/root/.venv/bin:$PATH" \
    OMNI_KIT_ACCEPT_EULA=YES \
    ACCEPT_EULA=Y \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all
WORKDIR /root/toyblocks
