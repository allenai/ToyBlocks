# Installation

ToyBlocks installs into one `uv` venv on Python 3.12, with Isaac Lab 3.0 installed editable from
the `IsaacLab` submodule.

## Prerequisites

- Linux with an NVIDIA GPU and a driver that supports CUDA 13 (driver 580.65 or newer): torch
  2.15 from PyPI is a CUDA 13.2 build.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/) on your `PATH`.
- `git`, and `tmux` for long runs.
- FFmpeg 4-9 shared libraries (on Ubuntu: `sudo apt install ffmpeg`): LeRobot decodes dataset
  videos with torchcodec, which loads the system FFmpeg.

## Setup

```bash
git clone https://github.com/allenai/toyblocks
cd toyblocks

# cuRobo v2, Isaac Lab 3.0 (a pinned fork, `namanpshah/IsaacLab`; see the note below), and the
# ManiFlow and Molmo2 policy code. Data generation alone needs only curobo and IsaacLab (then
# install ".[dev,isaac,vecgen]", without maniflow).
git submodule update --init curobo IsaacLab maniflow-tb molmo2

# Python 3.12 is required by Isaac Sim 6.1
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev,isaac,vecgen,maniflow]"

export OMNI_KIT_ACCEPT_EULA=YES
get-toyblocks-assets --asset-manifest asset_manifest.json
```

Use `uv pip install -e`, not `uv sync`. The `isaac` extra installs Isaac Sim 6.1 from
`pypi.nvidia.com` and every Isaac Lab package editable from `./IsaacLab`, with torch 2.15.0 from
PyPI. cuRobo v2 builds from the `curobo` submodule in an isolated build and compiles its kernels
at runtime with NVRTC, so no local CUDA toolkit is needed.

`get-toyblocks-assets` downloads the robot, block and scene assets and the Poly Haven skyboxes
(about 2 GB in total), caches them in `~/.toyblocks` and links them into `assets/` at the root of
the repository. The blocks come in two sets: `train_blocks_large`, whose letters are alpha-tested
decals that Isaac RTX renders, and `train_blocks_large_no_transparency`, the same blocks with the
letters baked into an opaque mesh, for the Newton Warp camera renderer, which does not draw the
decals. Evaluation picks the set for its camera renderer (see
[Evaluation](evaluation.md#block-assets-and-the-camera-renderer)).

Always pass `--headless` to Isaac scripts on a machine without a display, including when you
only ask for `--help`. Scripts that launch Isaac without a terminal to answer its EULA prompt
need `OMNI_KIT_ACCEPT_EULA=YES` in the environment. ToyBlocks scripts that start Isaac through
`toyblocks.cli.isaac_app` set it themselves, which accepts the NVIDIA Omniverse EULA on your
behalf.

### Install extras

Extras combine in one `uv pip install -e ".[...]"` command:

| Extra | What it adds |
|-------|--------------|
| `dev` | ruff, ty, pytest, pre-commit. Lint the files you change: `pre-commit run --files <changed files>`. The repository as a whole is not ruff-clean, so do not run `ruff check .` or `ruff format .` on it |
| `isaac` | Isaac Sim 6.1 and Isaac Lab 3.0 (from `./IsaacLab`), torch 2.15 |
| `vecgen` | data generation: cuRobo v2 (from `./curobo`), LeRobot 0.4.3, and torchrl / tensordict for the RL skills |
| `maniflow` | the ManiFlow and Molmo2 policy servers: `maniflow-tb` and `molmo2` (editable, from the submodules) and their dependencies |
| `rl` | SAC training and evaluation of the RL skills (see [Reinforcement Learning](../reinforcement_learning.md)) |
| `torch` | torch 2.15 / torchvision 0.29.2 for an env without the `isaac` extra, for example a policy server |
| `deployment` | the real-robot side of sim2real (RCS, vlagents). It goes in its own venv; see `src/toyblocks/serving/sim2real/README.md` |
| `docs` | Sphinx and the theme, to build these docs |

:::{note}
**Why torch 2.15.** Isaac Lab pins torch 2.12, and the Isaac 6 datasets and evals before
2026-12-15 ran 2.12.0+cu130. `pyproject.toml` overrides that pin with torch 2.15.0, the newest
release, which installs from PyPI with no extra index. On 2026-12-15 the checks run on both gave
the same results: the install check, the RL flip, rotate and push-align skills, recording with
cameras, a replay eval, and the unit and GPU tests. They did not cover everything: two packages
pinned for older torch do not load next to 2.15, so `pyproject.toml` overrides them too.
torchaudio is 2.11.1, the CUDA 13.2 build, instead of Isaac Sim's 2.11.0 (a CUDA 13.0 build whose
failed import broke `transformers`' `AutoProcessor` and with it every policy server), and
torchcodec is 1.0.0 instead of the 0.5 that LeRobot 0.4.3 asks for.
:::

:::{note}
**Why the fork commit.** `namanpshah/IsaacLab` @ `edd34487` (tag `toyblocks-isaac6-v1`) is the
Isaac Lab tree that produced every result in these docs: upstream Isaac Lab as of 2026-09-30 plus
two Newton frame-view fixes by Arth Shukla, mirrored from `arth-shukla/IsaacLab` (`arth/newton`).
It reports Isaac Lab `3.0.0`, with `isaaclab` 25.1.0, `isaaclab_newton` 9.1.0 and `isaaclab_physx`
7.3.0. The upstream `v3.0.0` release is a different commit: with it (and the Isaac Sim 6.2 it
pins) the shipped RL push and align skills fail, so it is not supported yet.
:::

These steps were run in a fresh Python 3.12 venv on 2026-12-15 (with a warm
`uv` cache). They resolve Isaac Sim 6.1.0, Isaac Lab 3.0.0 (`isaaclab` 25.1.0), Newton 1.6.0,
warp-lang 1.17.0, torch 2.15.0 (CUDA 13.2), LeRobot 0.4.3 and cuRobo v2 (`nvidia-curobo`
0.8.0.post1.dev43, from the submodule).

### Check the install

Generate one env package from a checked-in problem and record four episodes on Newton. The
run should print a `RESULT episodes=4 success=<n> ...` line (n of the 4 episodes reached the goal),
then `RUN_OK`, and write the dataset to `datasets/flip/flip` (`blocks_success/`, plus
`blocks_failure/` if any episode failed, and `results.json`):

```bash
problem=src/toyblocks/tamp/blocks/problems/flip.pddl
python scripts/generate_task_from_pddl.py --domain_path src/toyblocks/tamp/blocks \
    --pddl ${problem} --num_reset_states 8 --num_envs 4 --seed 0 --output_dir outputs --headless
python scripts/vecgen/run.py --env-path outputs/flip --pddl ${problem} \
    --domain src/toyblocks/tamp/blocks/domain.pddl --num-envs 4 --episodes 4 \
    --record datasets/flip/flip --mark-complete --headless
```

On the default Newton backend the log prints no `[physics]` line. With `TOYBLOCKS_PHYSICS=physx`,
`run.py` prints `[physics] TOYBLOCKS_PHYSICS=physx: PhysX backend, Lab-2 robot USD, RTX cameras`
when it builds the env.

With the `maniflow` extra, also check that the policy servers can import their models. This
prints `policy imports ok`; a `torchaudio` or `AutoProcessor` error here means the policy servers
would crash at startup:

```bash
python -c "from transformers import AutoProcessor; \
from hvla.model.modules.maniflow.flow_policy import ManiFlowMultiModalPolicy; \
print('policy imports ok')"
```

## Run the tests

CI runs the CPU unit tests on GitHub-hosted runners (`.github/workflows/ci-unit.yaml`). The GPU
tests need Isaac Sim, so run them locally:

```bash
# CPU unit tests, as CI runs them
pytest tests/serving tests/tamp tests/eval tests/render tests/test_recorder_state_action_alignment.py \
    src/toyblocks/domain_randomization
# GPU: env randomization and the dynamics goldens
pytest tests/env_randomization -v
# GPU: vecgen datagen on flip_pnp with its success gate, then the eval rebuilding each recorded scene
tests/tamp/datagen.sh --mode all --task flip_pnp --record-data --no-ui
tests/eval/scene_load.sh --dataset pnp
```

A plain `pytest tests` starts Isaac Sim at collection; run the GPU suites separately as above.

## Docker image

`docker/isaac6.dockerfile` is a two-stage build on Ubuntu 24.04 with no CUDA toolkit. It installs
the repository with `.[dev,isaac,vecgen,maniflow,rl]`, the local install plus the `rl` extra. It
carries no CUDA compatibility libraries, so the host needs the same NVIDIA driver as a local
install: 580.65 or newer.
`docker/build_isaac6_image.sh` makes its build context, a fresh clone at a given ref (it must be
pushed) with the `curobo`, `IsaacLab`, `maniflow-tb` and `molmo2` submodules at the commits the
ref pins, and tags the image `toyblocks-isaac6:<sha>`:

```bash
docker/build_isaac6_image.sh <ref> /tmp/isaac6_img
```

`TOYBLOCKS_REPO` overrides where the clone comes from. Expect the build to take roughly 100 GB
of disk while it runs (the ~50 GB unpacked image plus build cache); run `docker builder prune -a`
afterwards.

## Build the docs

These docs are built with Sphinx and MyST from `docs/source`:

```bash
uv pip install -e ".[docs]"
sphinx-build docs/source docs/build/html
```

Then open `docs/build/html/index.html`.
