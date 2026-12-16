# Randomization yaml reference

The yaml passed to `--visual-dr.flags` (and to `render.py --flags`) is the single description of
*what* gets randomized. Same file, same meaning, in training and in offline re-rendering.

The presets live in `src/toyblocks/domain_randomization/flags/`:

| preset | use |
|---|---|
| `render_flags_plain.yaml` | the plain look: one fixed HDRI, nothing sampled |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand_polyhaven.yaml` | all-random lighting / backdrop / materials / camera, plus the train glyph split (symmetry-preserving), per-env block colours and per-face block randomization ([`randomize_block_faces`](#randomize_block_faces--tint-the-characters-reshuffle-the-symbols)) |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand.yaml` | the same with indoor-2018 backdrops: the dec11_i6 facerand render |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_polyhaven.yaml` | the first without per-face randomization |
| `render_flags_allrand_texcache_trainsplit_colors_polyhaven.yaml` | the first without glyph swaps or per-face randomization: only the block colours change |

The `*_polyhaven.yaml` presets and `render_flags_plain.yaml` need only the Poly Haven HDRIs that
`get-toyblocks-assets` installs. The 44 GB indoor-2018 pool is not distributed: pass a folder
holding it with `render.py --assets_paths`. The glyph and colour presets are described under
[`randomize_task_letters`](#randomize_task_letters--swap-the-glyph-on-every-block).

This document describes the yaml itself, which is consumed by BOTH the dagger `--visual-dr` flag
and the offline `render.py`, so it lives with the engine rather than with either caller. The
authoritative key list is `config.py::TOP_LEVEL` next to this file; `validate_flags()` returns
`(errors, warnings)` and an unknown key is a **warning, not an error**, so a typo silently does
nothing — check the startup log.

`scripts/datagen/run_datagen_pipeline.py` and `run_playdata_pipeline.py` take the yaml as
`--render-pass FLAGS.yaml[:N]`, one look per flag, with no default. `render_flags_plain.yaml` is
the plain look, with nothing sampled.

## Value forms

Almost every numeric field accepts:

| form | meaning |
|---|---|
| `5` | fixed |
| `[min, max]` | sampled uniformly |
| `<field>_dist: log` | sample that range log-uniformly (e.g. `skybox_intensity_dist`) |
| `auto` | derived from another quantity (only `fill_intensity`) |

## When each thing is drawn — this matters

| scope | concerns | keyed by |
|---|---|---|
| **per episode** | `materials`, `env_sphere`, `local_lights`, camera offsets (`randomize`), block glyphs (`randomize_task_letters`), cuboid colours (`randomize_block_colors`) | `md5(seed \| concern \| episode_index)` under `hash` seeding — order-independent |
| **per wave** (one batch of envs) | `scenarios`, dome/`skybox` intensity + rotation, `exposure` | a sequential RNG — **depends on how many waves have been drawn** |

Per-wave draws are *not* hash-keyed. Offline that is handled by `--fragment_invariant` (on by
default), which replays the full episode prefix so wave N really is wave N. In training it simply
means the scenario sequence depends on reset count.

## Top-level keys

### `carb_settings`
Raw carb settings applied at launch, e.g. the RT2 render mode:
```yaml
carb_settings:
  "/persistent/rtx/modes/rt2/enabled": true
  "/rtx/rendermode": RealTimePathTracing
```
⚠️ These become **launch kit_args**, and IsaacLab re-applies the `balanced.kit` preset *after*
launch (`simulation_context.py:742-745`), overriding ~15 keys — including the denoiser and
`dlss/execMode`. None of the shipped yamls collide, but if you set one of those keys here it is
silently discarded. Use `run_parity_ab --carb` (which writes `RenderCfg.carb_settings`) instead.
On Isaac 6 (Isaac Lab 3) no rendering-mode preset is re-applied, so launch kit_args stand.

### `rtx_preset` (Isaac 6)
```yaml
rtx_preset: isaac51          # or isaac6 (default: no overrides); render --rtx_preset wins
```
Named launch-time carb settings from `rtx_presets/<name>.yaml`, applied under this file's own
`carb_settings` (those win on a shared key). `isaac51` pins the settings Isaac Sim 5.1 rendered with
(DLSS Balanced, AO and translucency off, ...); measured on a 32-episode wave it changes the Isaac 6
render's PSNR against 5.1 by under 0.5 dB, because the remaining gap is in Kit 110's path tracer.

### `hide_objects`, `env_spacing`, `render_mode`, `lighting_intensity`
```yaml
hide_objects: ["backdrop"]   # prims removed before rendering
env_spacing: 500             # metres between envs; the YAML WINS over --env_spacing
```
`env_spacing` must exceed `2 × env_sphere.radius`, or a neighbour's backdrop sphere intrudes into
the side cameras. `lighting_intensity` expects a `[min, max]`.
On Isaac 6 the render renders with Isaac RTX and per-env scene partitions, so the envs are stacked
at `BaseEnvCfg.rtx_env_spacing` (0 m) and this key and `--env_spacing` are ignored (logged, and the
spacing built is recorded as `env_spacing_built` in render_params `args`).

### `skybox` — the dome light (global illumination)
```yaml
skybox:
  set: polyhaven/rooms          # or: sets / names / textures / textures_dir
  texture_format: latlong
  rotation_deg: [0, 360]
  intensity: [500, 1000]
  visible_background: false     # false = lights the scene but is not drawn
  seed: 0
  shuffle: true
  exhaust_before_repeat: true   # serve every unique texture before repeating
```
One dome for the whole wave — it is global, so it cannot differ per env.

### `env_sphere` — the visible backdrop
A large emissive sphere per env, so **each env can show a different background** in the same batch:
```yaml
env_sphere:
  sets: [{set: polyhaven/all}, {set: indoor-2018/all}]   # as in the allrand presets; drop the
                                                        # second entry for 1.8 GB, not 46 GB
  exhaust_before_repeat: true
  shuffle: true
  seed: 7
  material: usdpreview
  emissive: true
  emissive_normalize: true          # scale each HDRI to a target median luminance
  emissive_intensity: [0.15, 0.28]  # the target when normalising
  emissive_clamp: [0.05, 100.0]
  cast_shadows: false
  backdrop_only: true               # visible to camera rays only, not to secondary rays
  radius: 200
  far_clip: 800                     # cameras' far clip is raised to see the sphere
  rotation_deg: 0
```
`emissive_normalize` is why dim HDRIs stay visible. Its queue is **stateful** — picks advance a
without-replacement queue.

### `scene_lights` — fill and local lights
```yaml
scene_lights:
  fill_intensity: 0        # number | [min,max] | "auto"
  fill_auto_ratio: 0.35    # with "auto": fill = ratio × dome intensity
  local_lights:
    link_per_env: true     # each env gets its own light, not one shared
    seed: 5
    count: 1
    lights:
      - type: distant                      # a sun
        intensity: [300, 700]
        color: {temperature: [4300, 6700]}
        angle: [0.1, 0.3]                  # angular size in deg — SMALLER = sharper shadows
        elevation: [28, 58]
        azimuth: [0, 360]
```

### `scenarios` — coordinated "looks", one per wave
The highest-leverage block. Each entry **overrides** the global levers for that wave:
```yaml
scenarios:
  seed: 123
  mix:
    - name: open_hybrid                 # soft and bright, no hard shadow
      prob: 0.4                         # relative weight; need not sum to 1
      skybox_intensity: [500, 1100]
      skybox_intensity_dist: log
      iso: [90, 145]
      fill_intensity: auto
      sun: false                        # suppress local_lights this wave
    - name: sun_shadow                  # darker, hard shadows
      prob: 0.6
      skybox_intensity: [150, 400]
      iso: [70, 110]
      fill_intensity: 0                 # no fill => high contrast
      sun: true
```
`prob`, `probability` and `weight` are synonyms (first wins). Contrast comes from **low GI + no
fill**, not from ISO.

### `exposure` — camera response
```yaml
exposure:
  auto: false      # disable auto-exposure so scenario ISO actually takes effect
  iso: [70, 145]   # also fstop, shutter, iso_dist
  seed: 7
```
Scenarios that set `iso` force this path on automatically.

### `materials` — per-object surface randomization
```yaml
materials:
  table: {object: workspace_table, seed: 11}
```
`table` is a label; `object` is the scene prim. Materials come from the object's
`materials.json` library — texture, `albedo_add`, `albedo_brightness`, `texture_scale`,
`texture_rotate`, `texture_translate`, roughness, metallic. Each env has its own shader prim, so
every env in a batch can differ.

⚠️ A key a draw omits keeps the **previous episode's** value (materials bleed). `render.py
--material_baseline_revert` reverts to the asset's baseline first; it is opt-in because it changes
existing output.

### `randomize` — camera jitter
```yaml
randomize:
  position_offset_cm: [3, 3, 3]     # per-axis magnitude
  pitch_deg: 5
  yaw_deg: 5
  roll_deg: 2
  vertical_fov_deg: 3
  seed: 0
  cameras:                          # per-camera overrides
    gripper_camera: {position_offset_cm: [0.5, 0.5, 0.5], pitch_deg: 1}
```
⚠️ Offsets are drawn in **sorted camera order**, so adding a camera whose name sorts earlier
shifts every later camera's draw.

### `randomize_task_letters` — swap the glyph on every block
```yaml
randomize_task_letters: true      # default false; every block draws from all 36
```
The vocabulary is **36 glyphs: `A`–`Z`, `1`–`9` and `10`**. There is no `0` tile. `10` is the one
glyph whose token is two characters, so `[1-10]` spans ten glyphs and `block_10` is a valid
object name (the task generators never author one; blocks can only be swapped TO it).

The value takes four forms:
```yaml
randomize_task_letters: true                     # unconstrained: all 36, no repeats in an episode
randomize_task_letters: [C, D, E, 1, 3]          # a LIST (or a string): every block draws from it
randomize_task_letters:
  glyphs: [A-F, 1-5]                             # the same, spelled as a mapping with `glyphs`
randomize_task_letters:
  glyphs:                                        # a MAPPING under `glyphs`: per authored character
    A: [A-Z]
    7: [1-9]
```

**Two draws, not one.** `true` keeps the historical draw: one rng per episode picks all of that
episode's blocks *without replacement* from the 36, so no two blocks share a glyph. Every other form
is *constrained*: each block draws **independently** from the set its authored character allows,
so two blocks may land on the same glyph — routine once a set is small. They stay distinct PDDL
objects because copy indices are renumbered on rewrite: three blocks drawing `X` become `block_x`,
`block_x_2`, `block_x_3`, the convention `glyph_blocks.block_name` uses. `glyphs: "*"` therefore
allows the same 36 as `true` but draws differently.

A mapping is per authored character and acts as an **allowlist**:
```yaml
randomize_task_letters:
  glyphs:
    A: [A-Z]                      # A-blocks become letters
    7: [1-9]                      # 7-blocks become digits
                                  # every other character KEEPS ITS GLYPH

randomize_task_letters:
  glyphs:
    "*": [A-Z]                    # catch-all for characters not named
    I: [I]                        # pinned (confusable with 1)
    7: [1-9]                      # escapes the letters-only default
```
A rule keys on the **authored character**, so `A: [X-Z]` covers `block_a`, `block_a_2` and
`block_a_3` alike, each drawing on its own. Writing `F: [F]` and omitting `F` mean the same thing.

Entry grammar is three shapes — a character `A`, an inclusive range `A-F`, or `"*"` — and a list
unions them. Rejected at load with a specific message: `[0]` and `[0-5]` (no 0 tile), `[A-9]`
(mixes kinds), `[Z-A]` and `[10-1]` (backwards), and anything resolving to nothing.

⚠️ `*` is YAML's alias marker, so quote it in **both** positions: `glyphs: "*"` and `"*": [A-Z]`.

#### Train and test glyph splits

The shipped presets draw only from the train split of `scripts/task_gen/stack_three.py --train`
(the letters A-Z minus A, B, I, O, R, T, plus the digits 1, 3, 5), and each glyph only becomes one
of its own symmetry class, so a policy never sees an evaluation glyph at train time:

| preset (in `flags/`) | `randomize_task_letters` | `randomize_block_colors` | `randomize_block_faces` |
|---|---|---|---|
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand_polyhaven.yaml` | TRAIN, symmetry-preserving (23) | red, green, blue, white | character colours + symbols |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand.yaml` | the same, with indoor-2018 backdrops | | |
| `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_polyhaven.yaml` | TRAIN, symmetry-preserving (23) | red, green, blue, white | — |
| `render_flags_allrand_texcache_trainsplit_colors_polyhaven.yaml` | — | red, green, blue, white | — |
| `render_flags_plain.yaml` | — | — | — |

The scene keys are identical across the four randomized presets, so two of them differ only in the
block faces and the text. A list preset is constrained, so in a TRAIN render two blocks can show the
same glyph.

#### What gets rewritten and recorded

Per env, each block's glyph is moved on the shared decal atlas, and both `pddl_goal` and the
LeRobot `task` string are rewritten so the instruction still describes what the camera sees. One
"stack A on I on 2" dataset becomes many relabelled variants without re-planning or re-simulating
anything — the trajectory, the poses and the physics are untouched.

How it works: every block in `train_blocks_large` is the SAME USD with the decal mesh's `st`
shifted to a different 3×2 quadrant of one 16×16 atlas, and the decals material is `OmniPBR`,
which exposes `inputs:texture_translate`. So the glyph is one shader input per env — no USD
swapping, no extra materials. Applied in the same pre-render window as camera DR, so the RTX
warm-up sees the final letters.

| carrier | what happens |
|---|---|
| `pddl_goal` | rewritten, e.g. `(on block_a block_i)` → `(on block_x block_7)` |
| `task` (→ `meta/tasks.parquet`, `task_index`) | rewritten the same way |
| `observation.state.object_pose.block_*` | **unchanged** — parquet schema is per file, not per episode |
| `glyph_map` column | forward `{original_block: glyph}` per episode (the shape shipped datasets carry) |
| `block_variable_map` column | inverse, keyed by the GOAL token: `{"block_8": {"from": "block_a", "kind": "glyph", ...}}` — covers glyph blocks and colour cuboids; use it to find a goal token's pose column |
| `render_params.json` | `episodes[].block_randomization`, same keying, with the pose column |

Notes:
- Keyed on the episode's own `episode_index` (salted per concern), not the env slot or wave, so a
  shard renders the same glyphs as a full run.
- **Sharding must be problem-aligned.** Each process rebuilds the `meta/tasks.parquet` of every
  problem it touches; two processes holding parts of one problem would each write it, and the last
  writer wins. `render.py` refuses a slice that splits a problem (`randomize_task_letters needs
  PROBLEM-ALIGNED sharding`), so shard only on problem boundaries.
- Widening the pool from 35 to 36 (when `10` became assignable) changed the unconstrained draw for
  a given seed; datasets rendered before it do not re-render with identical letters. Each episode
  is still self-consistent, because its recorded map drives both the pixels and the text.
- Only `type: usd` blocks with an authored glyph are swapped. If a block's decal shader is not
  found the run logs a **text/pixel mismatch** naming the blocks, because the strings are rewritten
  regardless and the dataset would otherwise claim a glyph it never drew.

### `randomize_block_colors` — recolour the procedural cuboids
```yaml
randomize_block_colors: true          # default false; the six dataset colours below
randomize_block_colors:
  colors:                             # or an explicit palette; HSV floats in 0-1
    - {name: red,    hsv: [0.0,                1.0, 1.0]}
    - {name: green,  hsv: [0.3333333333333333, 1.0, 1.0]}
    - {name: blue,   hsv: [0.6666666666666666, 1.0, 1.0]}
    - {name: yellow, hsv: [0.1666666666666667, 1.0, 1.0]}
    - {name: purple, hsv: [0.75,               1.0, 1.0]}
    - {name: orange, hsv: [0.0833333333333333, 1.0, 1.0]}
```
The colour sibling of `randomize_task_letters`. It owns the blocks whose env spec is
`type: cuboid` (spawned by `create_cuboid`); glyphs own `type: usd` blocks with an authored glyph.
The partition is by spec type, never by name (`block_b` is a letter block, `block_blue` a cuboid),
and a hard assert stops a run if both ever claim one block, so the two keys combine safely.

- The default palette is the six colours the generated env packages author, so a recoloured "red"
  is byte-identical to an authored red. HSV converts to linear RGB with no gamma, the units
  `UsdPreviewSurface.diffuseColor` takes. The mapping takes only `colors`; each entry needs exactly
  `name` and `hsv`, and one name cannot carry two colours.
- Drawn **with replacement**, independently per cuboid and per episode (keyed on `episode_index`),
  so two cuboids may share a colour ("the red block" can be ambiguous in a scene).
- `pddl_goal` and `task` are rewritten so the colour word matches the pixels, with tokens numbered
  in the dataset's style (`block_red1`, `block_red2`). A rewritten token can collide with another
  block's authored name — `block_orange` recoloured red becomes `block_red1` while the block
  authored `block_red1` turned blue — so look objects up through `block_variable_map` (keyed by the
  goal token), not by matching names to pose columns.
- Recorded per episode in the `cuboid_color_map` column and in `render_params.json`
  `episodes[].block_randomization` (`from`, `pose_column`, `color`, `hsv`, `rgb`).

### `randomize_block_faces` — tint the characters, reshuffle the symbols
```yaml
randomize_block_faces: true           # default off; both layers below with their defaults
randomize_block_faces:
  character_color:                    # front (+Y) and back (-Y) faces, one colour EACH
    hsv_range:                        # default; HSV floats in 0-1, each [lo, hi]
      h: [0.0, 1.0]
      s: [0.5, 1.0]
      v: [0.5, 0.95]
    no_color_probability: 0.0         # per face: keep the printed colour instead
    color_space: linear               # default; srgb: hsv_range is in display space (below)
    min_distance_from_wood: 0         # default off; redraw inks that look like the wood (below)
    # mix: [...]                      # weighted bands instead of one hsv_range (below)
    shader:                           # AlphabetDecalDuotone.mdl uniforms (ds1000 defaults)
      blend_factor: 0.5               # tint strength; 1.0 replaces the printed colour
      shade_lift: 0.5
      saturation_gate: 0.0
      opacity_threshold: 0.5
  symbols:                            # the other four faces
    exclusive: true                   # default false; each symbol at most once per scene
    rotate: false                     # default false; true: random 0/90/180/270 per symbol face
```
Runs after `randomize_task_letters` and never changes a letter or the text. Each glyph block keeps
its character on the front and back faces, each tinted independently, and its four other faces
are redrawn from the **144 symbol cells** of the atlas. Characters are never drawn as symbols and
never rotate. In a mapping each layer is opt-in, so leave one out to turn it off; `true` (or
`symbols: true`) means non-exclusive, unrotated symbols. `jitter` is rejected at load (not
implemented yet). Preset: `render_flags_allrand_texcache_glyphs_trainsplit_symmetric_facerand_polyhaven.yaml`.

`color_space: linear` hands the drawn HSV to the shader as linear RGB, like
`randomize_block_colors`. On screen that brightens and washes it out (linear `v` 0.5 shows at about
0.73), so the default range never renders a dark colour. `color_space: srgb` draws `hsv_range` in
display space, as a colour picker would, and decodes it to linear for the shader, so `v: 0.3`
renders dark and `s` keeps its saturation. With `shader.blend_factor: 1.0`, `shade_lift: 1.0` and
`saturation_gate: 0.0` the ink is exactly the drawn colour; a lower `shade_lift` keeps part of the printed ink's
light/dark structure, so its darkness leaks into the result.

The character sits on light wood (sRGB about 0.94, 0.76, 0.60), so dark inks stand out by
brightness and light ones only by colour. `min_distance_from_wood` redraws any colour closer than
this to the bare wood, measured in OKLab (distance x100; about 2 is barely noticeable, black is 85
away, white 17, pure gold 13, pure orange 16). It is a distance, not a hue band: dark browns and
oranges are kept at any threshold, and pale greys and olives at other hues are dropped. Bright
yellows and oranges sit close to the wood, so the threshold decides how many survive:

| threshold | redrawn | vivid yellows | vivid oranges | light (v > 0.85) | dark (v < 0.45) |
|---|---|---|---|---|---|
| 10 | 2% | 1% | 2% | 7% | 0% |
| 15 | 6% | 47% | 31% | 20% | 0% |
| 20 | 14% | 94% | 60% | 46% | 0% |

(sRGB `s [0.3, 1]`, `v [0.1, 1]`.) The guard checks the drawn colour, so it needs the shader to
render exactly that (`blend_factor` 1, `shade_lift` 1, `saturation_gate` 0) and is refused
otherwise; a range that almost never clears the threshold is refused at load too. The redraws
consume a variable number of draws, so turning it on also moves later draws in the scene, symbols
included. For light to near-black tints with every character readable:
```yaml
  character_color:
    color_space: srgb
    hsv_range: {h: [0.0, 1.0], s: [0.3, 1.0], v: [0.1, 1.0]}
    min_distance_from_wood: 20
    shader: {blend_factor: 1.0, shade_lift: 1.0}
```

`mix` blends looks: each character face picks one of several weighted bands, then draws inside it.
A band has its own `hsv_range` and may set `weight` (default 1, so bands without weights split
evenly), `color_space` and `min_distance_from_wood`, which otherwise default to the values beside
`mix`. Redraws stay inside the chosen band, so the shares hold. `hsv_range` goes inside each band,
not beside `mix`. The shader is shared by all bands, and a wood guard needs `shade_lift: 1.0`, which
renders a linear tint lighter than `shade_lift: 0.5` did (that darkened it by the printed ink, about
x0.65). So to get the muted mid-tones of a linear, `shade_lift 0.5` render, scale its `v` by about
0.65. For mostly vivid and dark tints plus 20% muted mid-tones, with a lighter guard on the muted
band, which sits nearer the wood:
```yaml
  character_color:
    min_distance_from_wood: 20
    mix:
      - {weight: 0.8, color_space: srgb, hsv_range: {s: [0.3, 1.0], v: [0.1, 1.0]}}
      - {weight: 0.2, color_space: linear, hsv_range: {s: [0.5, 1.0], v: [0.33, 0.62]},
         min_distance_from_wood: 10}
    shader: {blend_factor: 1.0, shade_lift: 1.0}
```

How it works: the decal mesh is six independent quads, so each face's `st` is rewritten to an
absolute atlas cell, keeping the asset's sub-cell framing. The faces own the decal while this key
is on: `texture_translate` stays at 0 and `randomize_task_letters` only supplies the letter.
Character faces are bound through `CharFront`/`CharBack` geom subsets to a per-(env, block)
duotone material; symbol faces keep the original `OmniPBR`. Cuboids are untouched.

| carrier | what happens |
|---|---|
| `block_variable_map` column | each glyph block's entry gains `letter` and `faces`: per face `quad`, `face`, `type`, `cell`, `rot90`, plus `glyph` and `color` (`hsv`, the linear `rgb` the shader got, with `space` and the display `srgb` under `color_space: srgb`, `wood_distance` under `min_distance_from_wood`, `band` and `space` under `mix`, or `null`) on characters, `symbol` and `source` on symbols |
| `render_params.json` | `episodes[].block_faces`, the same records keyed by block |
| `pddl_goal`, `task` | unchanged |

- Seeded from the episode's own seed and `episode_index`, salted per concern, so a shard renders
  the same faces as a full run, and the draw does not depend on the rest of the yaml.
- A scene needing more than 144 symbol faces (over 36 blocks) cannot be exclusive; it draws with
  replacement and logs it once.

### `couple_gi_to_env_sphere`
When only `env_sphere` defines a texture pool, take the wave's dome GI from the batch's **first**
env-sphere pick. If `skybox` also defines a pool the two stay independent and this is ignored.

## Debugging

- `[dr] WARNING skybox bucket resolved 0 textures` → your HDRI root is wrong; the backdrop will be
  black. Pass `--visual-dr.hdri-root`.
- An unknown key is only a warning — if a section seems to do nothing, check its spelling.
- Every applied value is recorded per episode in the output's `meta/render_params.json`
  (`episodes[].materials / skybox / env_sphere / exposure / scenario / camera_offsets`). That file,
  from the run that produced your reference frames, is the ground truth for any comparison.
