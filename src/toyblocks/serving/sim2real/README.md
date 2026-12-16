# Sim-to-real with RCS: ManiFlow + Molmo2 on the FR3

This directory runs ManiFlow (low-level) and Molmo2 (high-level) checkpoints on a
single FR3/DROID-style hardware setup through RCS. A rollout is two processes:
the **policy server** on the machine with the model and GPU, and the **RCS
client** on the robot control machine, driven from a browser GUI. The client
starts the Molmo2 and FFStereo servers itself when they are enabled.

```
sim2real/
  README.md
  run_client.py   main entry point: drives the policies on the robot
  config/         hardware.py (robot IP, serials, cameras, home pose, limits),
                  client.py + client.json (the client's runtime settings)
  robot/          the RCS env (PD gains, joint limits, gripper) and cameras,
                  shared by the client, the replay tool and sysid
  client/         controller.py (robot loop), dry_run.py, goal_queue.py,
                  molmo_planner.py, action_sources.py, observations.py,
                  goals.py, eval_log.py, web_gui.py
  servers/        maniflow.py, molmo2.py, ffstereo.py (vlagents servers) and
                  rpc.py (the client's RPC helpers)
  tools/          episode_replay.py
  sysid/          FR3 system identification (see sysid/SYSID.md)
  docs/           images for this README
```

System identification is documented in [`sysid/SYSID.md`](sysid/SYSID.md).

> **Safety:** The client controls hardware. Check the robot IP, gripper serial,
> camera serials, home pose, workspace, and relative-motion limits in
> [`config/hardware.py`](config/hardware.py) and the PD gains (`PD_KP`, `PD_KD`)
> in [`robot/env.py`](robot/env.py) before executing an episode.
> Begin with the robot clear of obstacles and use conservative limits.

## 1. Installation

1. **Python environment.** From the repository root, create a Python 3.12 venv
   and install ToyBlocks with the `maniflow` and `deployment` extras. Use
   `uv pip install -e`, not `uv sync` (see the top-level README). Install with
   `--no-config` and the overrides in `deployment-overrides.txt`: the project's
   Isaac 6 overrides pin mujoco 3.12 for Newton, but `rcs-core` is built
   against libmujoco 3.10 and fails to import with it. This env is separate
   from the Isaac 6 sim env:

   ```bash
   uv venv .venv-deploy --python 3.12   # not .venv: that is the Isaac 6 sim env
   source .venv-deploy/bin/activate
   git submodule update --init maniflow-tb molmo2   # the ManiFlow and Molmo2 servers
   uv pip install --no-config -e ".[dev,torch,maniflow,deployment]" \
       --override src/toyblocks/serving/sim2real/deployment-overrides.txt
   ```

   The server must be able to import `toyblocks`, `hvla`, and `vlagents`.
   `hvla` comes from the `maniflow-tb` submodule through the `maniflow`
   extra; without it the ManiFlow server raises an `ImportError`. The `isaac`
   extra is not needed for the server or the client.

2. **RCS.** The `deployment` extra installs RCS 0.7.4 from PyPI: `rcs-core`,
   `rcs-fr3`, `rcs-zed`, and `rcs-robotiq2f85`. Bump the RCS pin in
   `pyproject.toml` on purpose: since v0.7.3 the FR3 joint limits in RCS are the
   full FR3 range (e.g. joint 1 ±2.9007 rad, was ±2.3093), so a newer RCS can
   change how far the arm is allowed to move.

3. **ZED SDK and `pyzed`** (when ZED cameras are configured). They come from
   Stereolabs and are not on PyPI:

   - Download the ZED SDK installer for your Ubuntu and CUDA version from
     https://www.stereolabs.com/developers/release and run it
     (`chmod +x ZED_SDK_*.run && ./ZED_SDK_*.run`). It installs to
     `/usr/local/zed`.
   - With the venv active, install the matching `pyzed` wheel from that folder:
     `uv pip install /usr/local/zed/pyzed-*-cp312-*.whl`. If there is no wheel
     there, run `python /usr/local/zed/get_python_api.py` to download one. It
     installs with `pip`, which uv venvs lack, so install the downloaded wheel
     with `uv pip install`.
   - Find the camera serial numbers with `python -m rcs_zed serials` and put
     them in `ZED_CAMERA_DICT` in [`config/hardware.py`](config/hardware.py).
     Check a feed with `python -m rcs_zed rgb-view <serial>`.

4. **Checkpoint.** Copy the ManiFlow checkpoint directory to the server
   machine. It needs the model (`steps_<N>_model.safetensors`), its
   `stats.json`, and the checkpoint `config.yaml`. Keep the three together so
   the loader finds `config.yaml` on its own. For older checkpoints, see
   [Checkpoint compatibility](#checkpoint-compatibility).

## 2. Quick start (ManiFlow only)

Server and client on the same machine, using the committed
[`config/client.json`](config/client.json) (server at `localhost:8090`).

**Terminal 1: policy server**

```bash
export CK=/path/to/checkpoint_dir   # holds steps_<N>_model.safetensors, stats.json, config.yaml
python -m toyblocks.serving.sim2real.servers.maniflow \
  --checkpoint $CK --stats-path $CK/stats.json --port 8090 \
  --joint-only-state   # for a checkpoint trained on joint angles only
```

An Isaac 6 raw-gripper checkpoint (state = the sim's measured `finger_joint`) also needs `"measured_gripper": true` in
[`config/client.json`](config/client.json), so the client drives the Robotiq without blocking
the arm and sends its measured opening. Leave it `false` for binary-gripper checkpoints.

On its first start the server downloads the encoders the checkpoint names from Hugging Face
(the timm CLIP ViT, e.g. `vit_base_patch16_clip_224.openai`, and `t5-small` for the language
encoder) into the Hugging Face cache, so the server machine needs internet access once, or a
cache copied from a machine that has run it.

**Terminal 2: RCS client**

```bash
# 1. Dry run, robot off: checks cameras, the server connection and prompts.
#    Submitting sends one server ping; the robot does not move.
python -m toyblocks.serving.sim2real.run_client --dry-run

# 2. Full run on the robot
sudo chmod 777 /dev/ttyUSB0   # Robotiq gripper
python -m toyblocks.serving.sim2real.run_client
```

The client keeps retrying until the server is reachable. Then open
http://localhost:8765, click the target on `front_rgb`, pick an action (e.g.
**pick**), and press **Submit**.

## 3. Using the GUI

The client always starts a web GUI on port 8765 (`--gui-port` to change it).
From another machine, forward it with `ssh -L 8765:localhost:8765 user@robot-host`.

![Browser GUI: front_rgb (click to pick a point) and gripper_rgb (view only), prompt format, action goals, and episode controls](docs/gui_screenshot.png)

Every ManiFlow eval is point-conditioned: click the target on `front_rgb`
(`gripper_rgb` is view-only), pick the action, and submit. Submitting is the
only way to start an episode.

| Button / key | Action |
|--------------|--------|
| **Submit (success)** / **Submit (failed)** | Grade the command that just ran, then send the selected action goal and clicked point |
| **Stop (success)** (`s`) / **Stop (failed)** (`q`) | Grade the command that just ran, then stop and reset the environment |
| **Clear Point** | Clear the clicked point |
| **Go Home** (`h`) | Move the robot home; stop the episode first |
| **Reload** (`o`) | Reload `config/client.json` and reconnect to the server |
| **Quit** (`x`) | Exit the client |

Keys work when no text box is focused. Reload applies the instruction, server
address, `n_action_steps`, `record_path` and transport settings; restart the
client for `fps`, motion limits and the crossfade settings.

**Prompt format.** Prompts are `action_only`: the text is the action alone
(e.g. `pick`), and the clicked point reaches the policy as a heatmap, not as
`u,v` text. The client checks this against the checkpoint's
`framework.language_mode` and warns on a mismatch.
(`--point-goal-format action_goal` sends `pick 340,329`, only for checkpoints
trained that way.)

**Recording and eval log.** **Record episode** is checked by default.
Recordings and the eval log go to `<checkpoint dir>/<record_path>/`. Every
grade appends a `verdict` line to `eval_log_<YYYY-MM-DD>.json` (JSON Lines,
after a header line with commits, checkpoint and PD gains):

```json
{"kind": "verdict", "success": true, "command": "pick", "point": [...], "duration_s": 12.4,
 "episode": {"uuid": "3f2a…", "dataset_path": ".../green_cube", "step_range": [0, 45]}}
```

The command's rows in the recording are those with that `uuid` and a `step` in
`step_range` (end exclusive). On exit, the client appends a `files` line per
graded command listing its parquet files. Files are listed only at exit
because RCS writes rows in batches on a background thread.

## 4. Policy server (ManiFlow)

```bash
export CK=/path/to/checkpoint_dir
python -m toyblocks.serving.sim2real.servers.maniflow \
  --checkpoint $CK \
  --stats-path $CK/stats.json \
  --host 0.0.0.0 --port 8090
```

For a client on another machine, use `--host 0.0.0.0` and set `vlagents_host`
in the client's `config/client.json` to this server's IP. If they run on the
same machine as different UNIX users, set `"on_same_machine": false` and
`"jpeg_encoding": true` (a `PermissionError` on `/psm_*` means this is needed).

| Argument | Default | Description |
|----------|---------|-------------|
| `--checkpoint` | required | The `.safetensors` model, or a checkpoint directory (then its highest `steps_<N>_model.safetensors` is used). |
| `--stats-path` | required | `stats.json` with the normalization statistics. |
| `--train-config` | none | Training YAML, when it is not the `config.yaml` next to the checkpoint. |
| `--host` / `--port` | `localhost` / `8080` | Listen address. `--port` must match the client's `vlagents_port` (`8090` in the committed JSON). |
| `--device` | `cuda:0` | PyTorch device. |
| `--joint-only-state` | off | Send only joint angles + gripper as state. Only for checkpoints trained that way. |
| `--num-inference-steps` | checkpoint (usually 12) | Flow ODE steps per query. 10 is ~11 ms faster with nearly identical actions. |
| `--n-action-steps` | checkpoint | Actions returned per query, at most the horizon (50). Must be ≥ the client's `n_action_steps`. |
| `--use-ema` | off | Load EMA weights when present. |
| `--no-play-mode` | off | Leave play mode out of the policy state. |
| `--max_depth_m` | `2.5` | Depth above this (m) is zeroed. |
| `--debug-visualize-heatmap` | off | Save a PNG per query of the target heatmap over `front_rgb`, as the encoder sees it (in `--debug-visualize-dir`). |

### Checkpoint compatibility

Older checkpoints may lack fields the loader needs. Add them under `framework`
in the checkpoint's `config.yaml` if missing:

```yaml
framework:
  encoder_output_dim: 768
  shape_meta:
    action:
      shape: [9]   # 7 joint targets, gripper, mode (the server strips the mode)
```

`shape_meta.obs` must name the camera/state keys the checkpoint was trained
with; they must agree with the client's camera names and the server's state mode.

## 5. ManiFlow with temporal aggregation (crossfade)

By default the client runs a whole chunk, then queries again, so the robot
stops at every chunk boundary. With `--temporal-agg` it queries in the
background every S steps and blends each new chunk into the old one over F
steps, so the robot moves without stopping.

```bash
# Server: 10 ODE steps, full 50-step chunks
python -m toyblocks.serving.sim2real.servers.maniflow \
  --checkpoint $CK --stats-path $CK/stats.json --port 8090 \
  --num-inference-steps 10 --n-action-steps 50

# Client
python -m toyblocks.serving.sim2real.run_client --temporal-agg
python -m toyblocks.serving.sim2real.run_client --temporal-agg --n-steps-per-prediction 12
```

| Setting | Where | Meaning | Committed value |
|---------|-------|---------|-----------------|
| `temporal_agg` | JSON, or `--temporal-agg` | Turn crossfading on | `false` |
| `n_action_steps` (H) | JSON | Chunk length used by the client; ≤ the server's `--n-action-steps` | `25` |
| `n_steps_per_prediction` (S) | JSON, or `--n-steps-per-prediction` | Query the policy every S steps | `12` |
| `temporal_agg_crossfade_steps` (F) | JSON | Blend over F steps | `6` |

- The client refuses to start unless `F ≥ 1` and `S + F < H`.
- Inference takes ~3 steps at 25 fps, so keep `S + 3 + F` under H. If a chunk
  runs out, the client waits for the next one.
- **22 / 8 (S / F) was tested on the robot and is smooth** with H = 50 (set
  `n_action_steps` to 50 in `config/client.json` first; the committed 25 refuses
  it); ~35 / 10 is the upper bound for H = 50. Fades much longer than 10–12 steps
  blend two different plans.
- A CLI flag applies to that run only. Restart the client after editing these
  keys (Reload does not rebuild the action source).

Each query logs `inference #N: total … ms = build_obs … + comm … + model …`;
ignore the first query (~350 ms CUDA warm-up).

## 6. ManiFlow with depth

A checkpoint whose `config.yaml` has `*_depth` keys in `shape_meta.obs` needs
depth. The client reads that and turns on a depth source itself (FFStereo by
default), with a warning. There are two sources:

**FFStereo (Fast-FoundationStereo on the ZED stereo pair, recommended).** Set
`INCLUDE_RIGHT = True` and `INCLUDE_DEPTH = False` in
[`config/hardware.py`](config/hardware.py) and point `ffstereo_root` in
`config/client.json` at your ffstereo checkout (model code and weights; empty
means `$FFSTEREO_ROOT`). The client starts the depth server on port 8081.

```bash
python -m toyblocks.serving.sim2real.run_client --ffstereo
python -m toyblocks.serving.sim2real.run_client --ffstereo --ffstereo-clip-m 1.5
python -m toyblocks.serving.sim2real.run_client --ffstereo --temporal-agg
```

**ZED depth.** Set `"include_depth": true` in `config/client.json` and
`INCLUDE_DEPTH = True` in `config/hardware.py`.

| Setting | Where | Meaning |
|---------|-------|---------|
| `use_ffstereo` | JSON, or `--ffstereo` | Depth from FFStereo (takes precedence over `include_depth`) |
| `ffstereo_clip_m` | JSON, or `--ffstereo-clip-m` | FFStereo depth beyond this (m) is invalid; `0` disables (default `1.0`) |
| `ffstereo_clip_min_m` | JSON, or `--ffstereo-clip-min-m` | FFStereo depth below this (m) is invalid |
| `ffstereo_root` | JSON | ffstereo checkout; empty uses `$FFSTEREO_ROOT` |
| `ffstereo_host` / `ffstereo_port` | JSON | Depth server address (default `localhost:8081`) |
| `include_depth` | JSON | Depth from the ZED cameras |

The server zeroes depth beyond its `--max_depth_m` (default 2.5 m).

## 7. ManiFlow with Molmo2 (high-level policy)

With `--use-molmo`, Molmo2 replaces the manual click + action: you type a goal
in the GUI text box, Molmo2 looks at the front frame and returns the next
action and target point, and those become ManiFlow's instruction and heatmap.
Clicking on `front_rgb` is off. The ManiFlow checkpoint can be RGB or depth
(add `--ffstereo` for depth, see section 6). The client starts the Molmo2 server
on port 8082 itself.

```bash
python -m toyblocks.serving.sim2real.run_client --use-molmo --molmo-checkpoint /path/to/molmo2_checkpoint
python -m toyblocks.serving.sim2real.run_client --use-molmo --async-molmo --molmo-checkpoint /path/to/molmo2_checkpoint
python -m toyblocks.serving.sim2real.run_client --use-molmo --async-molmo --ffstereo --temporal-agg --molmo-checkpoint /path/to/molmo2_checkpoint
```

- **Type only the goal**, in the form the checkpoint was trained on, e.g.
  `stack G V L`. The server adds the previous action and the rest of the
  question, and rejects a prompt that already contains it.
- The Molmo2 checkpoint's own `config.yaml` decides the crop, front-only view,
  frame size and question format. The client settings below must match it;
  a mismatch raises an error naming the setting.
- Molmo2 answering `done` ends the episode.

| Setting | Where | Meaning |
|---------|-------|---------|
| `use_molmo` | JSON, or `--use-molmo` | Turn Molmo2 on |
| `molmo_checkpoint` | JSON, or `--molmo-checkpoint` | Molmo2 checkpoint directory (required) |
| `async_molmo` | JSON, or `--async-molmo` | Query Molmo2 only at episode start, when a skill ends, and when the goal changes (otherwise every obs build) |
| `molmo_prompt` | JSON | Initial text in the goal box |
| `molmo_use_prev_action` | JSON, or `--no-molmo-prev-action` to turn off | Include the previous action in each question |
| `molmo_front_view_only` | JSON, or `--molmo-front-view-only` | Send only the front view; must match the checkpoint |
| `molmo_front_crop` | JSON, or `--molmo-front-crop X0 Y0 X1 Y1` | Crop box in Molmo space; must match the checkpoint |
| `molmo_input_size` | JSON, or `--molmo-input-size W H` | Frame size sent to Molmo2 (default 640×360); must match the checkpoint |
| `go_home_after_skill` | JSON | Move home after each finished skill before the next query, except after `pick` (block in hand) |
| `molmo_host` / `molmo_port` | JSON | Molmo2 server address (default `localhost:8082`) |

## 8. Episode replay

[`tools/episode_replay.py`](tools/episode_replay.py) replays a recorded
episode's joint targets on the robot with no policy in the loop, to tell policy
errors apart from execution errors: if the replay reproduces the recorded
motion, the failure is in the policy; if the replay itself is off, it is in
execution. It builds the env exactly like the client (`robot/env.py` +
`config/client.json`, including `fps` and `max_rel_mov_joints`).

```bash
sudo chmod 777 /dev/ttyUSB0   # Robotiq gripper
REPLAY_DATASET=/path/to/blocks_success python -m toyblocks.serving.sim2real.tools.episode_replay
# another episode than 0
EPISODE=3 REPLAY_DATASET=/path/to/blocks_success python -m toyblocks.serving.sim2real.tools.episode_replay
```

`REPLAY_DATASET` is a LeRobot dataset with absolute joint targets in
`action.joint_target`. Each run writes `replay_frames.csv` (sent target,
measured joints and the recorded observation per frame) to
`outputs/replay_logs/<stamp>/` in the repository root.

## 9. Eval Rollouts: convert recordings to videos

Recordings are parquet files in `<checkpoint dir>/<record_path>/` (see
[Using the GUI](#3-using-the-gui)). The RCS CLI exports them as one MP4 per
camera per episode:

```bash
# every episode, every camera
python -m rcs camera-episode-videos <checkpoint dir>/<record_path> videos/ --fps 25
# one episode (zero-based, in recording order) and one camera
python -m rcs camera-episode-videos <checkpoint dir>/<record_path> videos/ --fps 25 --episode 0 --camera front_rgb
```

Files are named `<episode start>_episode-<N>_<camera>.mp4`, e.g.
`2026-12-10-15-25-08_episode-000000_front_rgb.mp4`. Pass `--fps` equal to the
client's `fps` in `config/client.json` (25 in the committed file) so the videos
play at real speed; the default is 30. Cameras are `front_rgb`, `gripper_rgb`
and, with `INCLUDE_RIGHT = True`, their `_right` stereo views.
`python -m rcs --help` lists the other RCS dataset commands.
