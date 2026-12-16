"""Per-face block randomization (flags.yaml ``randomize_block_faces``).

Every ``train_blocks_large`` block is one template whose decal mesh is SIX independent quads with a
faceVarying ``st`` primvar. Each quad samples one cell of a shared 16x16 atlas: 36 quadrants of
3x2 cells, 216 decals in all. Within every quadrant the local ``(0,0)`` and ``(1,1)`` cells are the
block's characters and the other four are symbols (animals, shapes, number variants), so the atlas
holds 72 characters and 144 symbols.

The quad roles are fixed by the template, verified on blocks A, M and 7:

    quad 5  +Y  front character   local (1,1)
    quad 4  -Y  back character    local (0,0)
    quads 0-3   the four symbol faces

So retargeting one face is rewriting that quad's four ``st`` values, which is the technique
``proc_blocks/simplified/alphabet_permutable.py`` bakes offline, applied per env at render time.

Two layers run after ``randomize_task_letters`` has chosen each block's letter:

* ``character_color``: an independent duotone tint on the front and on the back character.
* ``symbols``: each of the four other faces draws one of the 144 symbols, optionally never
  repeating within a scene and optionally rotated by a multiple of 90 degrees. Characters never
  rotate and are never drawn as symbols.

Ownership. With this key on, a block's glyphs are carried entirely by ``st``. The OmniPBR
``texture_translate`` that ``randomize_task_letters`` writes is ADDED to every face's ``st``, so
it is held at zero and the chosen letter is written into the front and back quads instead.
Letter sampling and the text rewrite are unchanged.

This file's first half is pure (no pxr, no Isaac) so it unit-tests on a CPU box; the USD half
imports lazily.
"""
from __future__ import annotations

import dataclasses
import math
import random
from collections.abc import Sequence

from .glyphs import ATLAS_GLYPHS

GRID = 16
QUAD_W, QUAD_H, COLS = 3, 2, 5

#: The cell each quad of the shared template samples, relative to its block's quadrant anchor.
QUAD_LOCAL: dict[int, tuple[int, int]] = {
    0: (2, 0), 1: (1, 0), 2: (2, 1), 3: (0, 1), 4: (0, 0), 5: (1, 1),
}
#: The template-local face each quad covers. The block's own pose is applied on top.
QUAD_FACE: dict[int, str] = {0: "-Z", 1: "+Z", 2: "-X", 3: "+X", 4: "-Y", 5: "+Y"}
FRONT_QUAD, BACK_QUAD = 5, 4
SYMBOL_QUADS: tuple[int, ...] = (0, 1, 2, 3)
CHARACTER_LOCALS = frozenset({(0, 0), (1, 1)})

# Atlas cell names in local order (0,0) (1,0) (2,0) (0,1) (1,1) (2,1), ported from
# proc_blocks/simplified/alphabet_permutable.py::_QUADRANT_GLYPHS.
_LOCAL_ORDER = ((0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1))
QUADRANT_GLYPHS: dict[str, tuple[str, ...]] = {
    "A": ("a", "apple", "airplane", "ant", "A", "1_circle_red"),
    "B": ("b", "bear", "bee", "banana", "B", "2_circle_orange"),
    "C": ("c", "cloud", "cherries", "cat", "C", "3_circle_blue"),
    "D": ("d", "dolphin", "dinosaur", "dog", "D", "4_circle_green"),
    "E": ("e", "egg", "eggplant", "elephant", "E", "5_circle_blue"),
    "F": ("f", "frog", "fox", "flamingo", "F", "6_circle_skyblue"),
    "G": ("g", "grapes", "grasshopper", "gift", "G", "7_circle_red"),
    "H": ("h", "hedgehog", "house", "hippo", "H", "8_circle_orange"),
    "I": ("i", "ice_cream", "igloo", "island", "I", "9_circle_blue"),
    "J": ("j", "jellyfish", "jet", "juice", "J", "0_circle_green"),
    "K": ("k", "koala", "kiwi", "key", "K", "star_face"),
    "L": ("l", "lion", "lemon", "lobster", "L", "triangle_face"),
    "M": ("m", "mushroom", "mango", "mouse", "M", "pentagon_face"),
    "N": ("n", "night", "nest", "nut", "N", "1_circle_orange"),
    "O": ("o", "octopus", "orange", "owl", "O", "2_circle_blue"),
    "P": ("p", "penguin", "panda", "peas", "P", "3_circle_green"),
    "Q": ("q", "quail", "queen", "quilt", "Q", "4_circle_skyblue"),
    "R": ("r", "rainbow", "rocket", "rabbit", "R", "5_circle_pink"),
    "S": ("s", "strawberry", "star", "squirrel", "S", "6_circle_red"),
    "T": ("t", "turtle", "tomato", "tiger", "T", "7_circle_orange"),
    "U": ("u", "unicorn", "uniform", "umbrella", "U", "8_circle_blue"),
    "V": ("v", "vegetables", "volcano", "violin", "V", "9_circle_green"),
    "W": ("w", "whale", "wool", "watermelon", "W", "0_circle_skyblue"),
    "X": ("x", "xmas_tree", "xylophone", "xray", "X", "heart_face"),
    "Y": ("y", "yatch", "yak", "yoyo", "Y", "square_face"),
    "Z": ("z", "zipper", "zebra", "circle_face", "Z", "zucchini"),
    "1": ("10_orange", "circle", "plus_orange", "1_snake", "1_orange", "hands_1"),
    "2": ("9_orange", "rectangle", "multiply_orange", "hands_9", "2_orange", "9_lion"),
    "3": ("8_red", "triangle", "equals_red", "3_snake", "3_red", "hands_3"),
    "4": ("7_green", "square", "multiply_green", "4_rhinoceros", "4_green", "hands_4"),
    "5": ("6_blue", "hexagon", "plus_blue", "hands_6", "5_blue", "6_giraffe"),
    "6": ("5_orange", "pentagon", "divide_orange", "hands_5", "6_orange", "5_zebra"),
    "7": ("4_red", "star_shape", "minus_red", "7_toucan", "7_red", "hands_7"),
    "8": ("3_green", "octagon", "equals_green", "8_pig", "8_green", "hands_8"),
    "9": ("2_blue", "oval", "minus_blue", "hands_2", "9_blue", "2_elephant"),
    "10": ("1_blue", "diamond", "divide_blue", "10_bear", "10_blue", "hands_10"),
}

SALT_KEY = "randomize_block_faces"


def quadrant_anchor(glyph: str) -> tuple[int, int]:
    """Top-left atlas cell (col, row) of ``glyph``'s 3x2 quadrant."""
    i = ATLAS_GLYPHS.index(str(glyph).strip().upper())
    return QUAD_W * (i % COLS), QUAD_H * (i // COLS)


def cell_name(glyph: str, local: tuple[int, int]) -> str:
    """The atlas name of one cell of ``glyph``'s quadrant."""
    return QUADRANT_GLYPHS[str(glyph).strip().upper()][_LOCAL_ORDER.index(tuple(local))]


def quad_cell(glyph: str, quad: int) -> tuple[int, int]:
    """The cell ``quad`` shows on an unmodified ``glyph`` block."""
    ax, ay = quadrant_anchor(glyph)
    lx, ly = QUAD_LOCAL[quad]
    return ax + lx, ay + ly


def _build_symbols() -> tuple[dict, ...]:
    out = []
    for g in ATLAS_GLYPHS:
        ax, ay = quadrant_anchor(g)
        for local in _LOCAL_ORDER:
            if local in CHARACTER_LOCALS:
                continue
            out.append({"symbol": cell_name(g, local), "source": f"{g}:{local[0]},{local[1]}",
                        "cell": (ax + local[0], ay + local[1])})
    return tuple(out)


#: The 144 symbol decals. Characters are excluded by construction: a letter on a side face would
#: make "the A block" ambiguous, and characters only move through randomize_task_letters.
SYMBOLS: tuple[dict, ...] = _build_symbols()


# --- spec ---------------------------------------------------------------------------------

_HSV_KEYS = ("h", "s", "v")
DEFAULT_HSV_RANGE = {"h": (0.0, 1.0), "s": (0.5, 1.0), "v": (0.5, 0.95)}
#: ds1000's duotone values (proc_blocks/dataset_config.json shader_values).
DEFAULT_SHADER = {"blend_factor": 0.5, "shade_lift": 0.5, "saturation_gate": 0.0,
                  "opacity_threshold": 0.5}


#: ``linear``: hsv_range is drawn in the shader's linear RGB, as randomize_block_colors does.
#: ``srgb``: drawn in display space (what a colour picker shows), then decoded to linear, so a
#: low ``v`` renders dark and ``s`` keeps its saturation on screen.
COLOR_SPACES = ("linear", "srgb")


@dataclasses.dataclass(frozen=True)
class ColorBand:
    """One weighted band of a ``character_color.mix``: its own range, space and wood guard."""
    weight: float
    hsv_range: dict[str, tuple[float, float]]
    color_space: str
    min_distance_from_wood: float


@dataclasses.dataclass(frozen=True)
class ColorSpec:
    hsv_range: dict[str, tuple[float, float]]
    no_color_probability: float
    shader: dict[str, float]
    color_space: str = "linear"
    min_distance_from_wood: float = 0.0
    mix: tuple[ColorBand, ...] = ()


@dataclasses.dataclass(frozen=True)
class SymbolSpec:
    exclusive: bool
    rotate: bool


@dataclasses.dataclass(frozen=True)
class FacesSpec:
    character_color: ColorSpec | None
    symbols: SymbolSpec | None


def _unit(v, where: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a number in [0, 1], got {v!r}") from None
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"{where} must be in [0, 1], got {f}")
    return f


def _only(d: dict, allowed: Sequence[str], where: str) -> None:
    extra = sorted(set(d) - set(allowed))
    if extra:
        raise ValueError(f"{where}: unknown key(s) {extra}; expected some of {sorted(allowed)}")


def _parse_space(v, where: str) -> str:
    if v not in COLOR_SPACES:
        raise ValueError(f"{where} must be one of {list(COLOR_SPACES)}, got {v!r}")
    return v


def _parse_hsv_range(rng_spec, where: str) -> dict[str, tuple[float, float]]:
    if not isinstance(rng_spec, dict):
        raise ValueError(f"{where} must be a mapping of h/s/v -> [lo, hi]")
    _only(rng_spec, _HSV_KEYS, where)
    out = {}
    for k in _HSV_KEYS:
        lo_hi = rng_spec.get(k, DEFAULT_HSV_RANGE[k])
        if not (isinstance(lo_hi, (list, tuple)) and len(lo_hi) == 2):
            raise ValueError(f"{where}.{k} must be [lo, hi], got {lo_hi!r}")
        lo = _unit(lo_hi[0], f"{where}.{k}[0]")
        hi = _unit(lo_hi[1], f"{where}.{k}[1]")
        if lo > hi:
            raise ValueError(f"{where}.{k} is backwards: [{lo}, {hi}]")
        out[k] = (lo, hi)
    return out


def _parse_min_wood(v, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 100.0:
        raise ValueError(f"{where} must be a number in [0, 100] (OKLab distance x100), got {v!r}")
    return float(v)


def _check_feasible(hsv_range, color_space: str, min_wood: float, where: str) -> None:
    """Refuse a range the redraw loop could barely satisfy, at load rather than mid-render."""
    r = random.Random(0)
    ok = sum(wood_distance(_color_record([r.uniform(*hsv_range[k]) for k in _HSV_KEYS],
                                         color_space)["rgb"]) >= min_wood
             for _ in range(_FEASIBILITY_DRAWS))
    if ok < _FEASIBILITY_DRAWS // 50:
        raise ValueError(f"{where}: only {100 * ok / _FEASIBILITY_DRAWS:.1f}% of hsv_range is at "
                         f"least {min_wood:g} from the wood; widen hsv_range or lower "
                         f"min_distance_from_wood")


def _parse_mix(raw, color_space: str, min_wood: float) -> tuple[ColorBand, ...]:
    """``mix``: weighted bands; each face picks one by weight, then draws inside it. A band's
    weight defaults to 1 (an even split); its color_space and min_distance_from_wood default to
    the character_color values."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("character_color.mix must be a non-empty list of bands")
    bands = []
    for i, b in enumerate(raw):
        where = f"character_color.mix[{i}]"
        if not isinstance(b, dict):
            raise ValueError(f"{where} must be a mapping, got {b!r}")
        _only(b, ("weight", "color_space", "hsv_range", "min_distance_from_wood"), where)
        w = b.get("weight", 1.0)
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 < w < math.inf:
            raise ValueError(f"{where}.weight must be a positive finite number, got {w!r}")
        bands.append(ColorBand(
            weight=float(w),
            hsv_range=_parse_hsv_range(b.get("hsv_range", DEFAULT_HSV_RANGE), f"{where}.hsv_range"),
            color_space=_parse_space(b.get("color_space", color_space), f"{where}.color_space"),
            min_distance_from_wood=_parse_min_wood(b.get("min_distance_from_wood", min_wood),
                                                   f"{where}.min_distance_from_wood")))
    if not math.isfinite(sum(b.weight for b in bands)):
        raise ValueError("character_color.mix: the weights overflow; use smaller weights")
    return tuple(bands)


def _parse_color(spec) -> ColorSpec | None:
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError(f"randomize_block_faces.character_color must be true or a mapping, "
                         f"got {spec!r}")
    if "jitter" in spec:
        # Refused rather than ignored: a key that silently does nothing is how the glyph swap
        # shipped broken. Jitter perturbs the PRINTED ink colour, which needs each cell's ink
        # sampled from the atlas first.
        raise ValueError("randomize_block_faces.character_color.jitter is not implemented yet; "
                         "remove it (hsv_range assigns a new colour per face)")
    _only(spec, ("hsv_range", "no_color_probability", "shader", "color_space",
                 "min_distance_from_wood", "mix"), "character_color")
    if "mix" in spec and "hsv_range" in spec:
        raise ValueError("character_color: give hsv_range inside each mix band, not beside mix")
    color_space = _parse_space(spec.get("color_space", "linear"), "character_color.color_space")
    min_wood = _parse_min_wood(spec.get("min_distance_from_wood", 0.0),
                               "character_color.min_distance_from_wood")
    hsv_range = _parse_hsv_range(spec.get("hsv_range", DEFAULT_HSV_RANGE),
                                 "character_color.hsv_range")
    shader = dict(DEFAULT_SHADER)
    sh = spec.get("shader") or {}
    if not isinstance(sh, dict):
        raise ValueError("character_color.shader must be a mapping")
    _only(sh, tuple(DEFAULT_SHADER), "character_color.shader")
    for k, v in sh.items():
        shader[k] = _unit(v, f"character_color.shader.{k}")
    out = ColorSpec(hsv_range=hsv_range,
                    no_color_probability=_unit(spec.get("no_color_probability", 0.0),
                                               "character_color.no_color_probability"),
                    shader=shader, color_space=color_space, min_distance_from_wood=min_wood,
                    mix=_parse_mix(spec["mix"], color_space, min_wood) if "mix" in spec else ())
    ranges = ([(b.hsv_range, b.color_space, b.min_distance_from_wood, f"character_color.mix[{i}]")
               for i, b in enumerate(out.mix)] if out.mix
              else [(hsv_range, color_space, min_wood, "character_color")])
    guarded = [where for _, _, mw, where in ranges if mw > 0]
    if guarded and (shader["blend_factor"], shader["shade_lift"],
                    shader["saturation_gate"]) != (1.0, 1.0, 0.0):
        # The guard measures the drawn colour; only this shader renders the ink as exactly that.
        raise ValueError(f"{guarded[0]}.min_distance_from_wood needs shader blend_factor 1.0, "
                         f"shade_lift 1.0 and saturation_gate 0.0: otherwise the printed ink "
                         f"mixes into the rendered colour and the distance it checks is not what "
                         f"renders")
    for hr, cs, mw, where in ranges:
        if mw > 0:
            _check_feasible(hr, cs, mw, where)
    return out


def _parse_symbols(spec) -> SymbolSpec | None:
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError(f"randomize_block_faces.symbols must be true or a mapping, got {spec!r}")
    _only(spec, ("exclusive", "rotate"), "symbols")
    for k in ("exclusive", "rotate"):
        if k in spec and not isinstance(spec[k], bool):
            raise ValueError(f"symbols.{k} must be true or false, got {spec[k]!r}")
    return SymbolSpec(exclusive=bool(spec.get("exclusive", False)),
                      rotate=bool(spec.get("rotate", False)))


def parse_spec(spec) -> FacesSpec | None:
    """``randomize_block_faces`` -> FacesSpec, or None when off. Raises on anything malformed.

    ``true`` turns on both layers with their defaults. In a mapping each layer is opt-in, and
    an absent layer is off.
    """
    if not spec:
        return None
    if spec is True:
        return FacesSpec(_parse_color(True), _parse_symbols(True))
    if not isinstance(spec, dict):
        raise ValueError(f"randomize_block_faces must be true or a mapping, got {spec!r}")
    _only(spec, ("character_color", "symbols"), "randomize_block_faces")
    out = FacesSpec(_parse_color(spec.get("character_color")),
                    _parse_symbols(spec.get("symbols")))
    if out.character_color is None and out.symbols is None:
        raise ValueError("randomize_block_faces is set but neither character_color nor symbols "
                         "is enabled")
    return out


# --- sampling -----------------------------------------------------------------------------

def hsv_to_rgb(hsv: Sequence[float]) -> tuple[float, float, float]:
    """Linear RGB, no gamma -- the same units randomize_block_colors writes."""
    from .block_colors import hsv_to_rgb as _hsv_to_rgb
    return tuple(float(c) for c in _hsv_to_rgb(tuple(hsv)))


def srgb_to_linear(c: float) -> float:
    """One sRGB-encoded channel (0-1) -> linear, the IEC 61966-2-1 transfer function."""
    c = float(c)
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


#: The bare wood around the characters: median sRGB of train_blocks_large's base albedo
#: (alphabet_block_large_base_albedotransparency.png, the same in every asset version).
WOOD_SRGB = (0.9373, 0.7569, 0.6039)
_MAX_REDRAWS = 1000
_FEASIBILITY_DRAWS = 4000


def _oklab(lin_rgb: Sequence[float]) -> tuple[float, float, float]:
    """Linear sRGB -> OKLab (Ottosson 2020), a space where distance tracks how different two
    colours look, whatever mix of lightness, chroma and hue separates them."""
    r, g, b = (max(0.0, float(c)) for c in lin_rgb)
    lc = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b) ** (1 / 3)
    mc = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b) ** (1 / 3)
    sc = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b) ** (1 / 3)
    return (0.2104542553 * lc + 0.7936177850 * mc - 0.0040720468 * sc,
            1.9779984951 * lc - 2.4285922050 * mc + 0.4505937099 * sc,
            0.0259040371 * lc + 0.7827717662 * mc - 0.8086757660 * sc)


def wood_distance(lin_rgb: Sequence[float]) -> float:
    """OKLab distance x100 between a linear-RGB ink colour and the block's bare wood.

    About 2 is barely noticeable side by side; the wood itself is 0. Measured on albedo, so the
    ink is compared with the face it is printed on under the same light.
    """
    return 100.0 * math.dist(_oklab(lin_rgb), _oklab([srgb_to_linear(c) for c in WOOD_SRGB]))


def _color_record(hsv: Sequence[float], color_space: str) -> dict:
    if color_space == "srgb":
        shown = hsv_to_rgb(hsv)
        return {"hsv": [round(c, 6) for c in hsv], "space": "srgb",
                "srgb": [round(c, 6) for c in shown],
                "rgb": [round(srgb_to_linear(c), 6) for c in shown]}
    return {"hsv": [round(c, 6) for c in hsv], "rgb": [round(c, 6) for c in hsv_to_rgb(hsv)]}


def _draw_in(rng, hsv_range, color_space: str, min_wood: float) -> dict:
    """One colour inside ``hsv_range``. With a wood guard, colours that look like the bare wood
    are redrawn (rejection sampling) inside the same range, so a mix keeps its band shares; the
    loop consumes a variable number of draws, so later draws in the scene move with it."""
    if min_wood <= 0:
        return _color_record([float(rng.uniform(*hsv_range[k])) for k in _HSV_KEYS], color_space)
    best, best_d = None, -1.0
    for _ in range(_MAX_REDRAWS):   # parse_spec guarantees >= 2% pass: exhausting is ~1e-9
        color = _color_record([float(rng.uniform(*hsv_range[k])) for k in _HSV_KEYS], color_space)
        d = wood_distance(color["rgb"])
        if d > best_d:
            best, best_d = color, d
        if d >= min_wood:
            break
    best["wood_distance"] = round(best_d, 2)
    return best


def _draw_color(rng, spec: ColorSpec) -> dict | None:
    """One character face's colour, from the single range or from a mix band picked by weight."""
    if spec.no_color_probability and float(rng.random()) < spec.no_color_probability:
        return None                         # this face keeps its printed colour
    if not spec.mix:
        return _draw_in(rng, spec.hsv_range, spec.color_space, spec.min_distance_from_wood)
    x, i = float(rng.random()) * sum(b.weight for b in spec.mix), 0
    while i < len(spec.mix) - 1 and x >= spec.mix[i].weight:   # the band x falls in
        x -= spec.mix[i].weight
        i += 1
    band = spec.mix[i]
    color = _draw_in(rng, band.hsv_range, band.color_space, band.min_distance_from_wood)
    return {**color, "band": i, "space": band.color_space}


def _character_face(glyph: str, quad: int, color) -> dict:
    local = QUAD_LOCAL[quad]
    return {"quad": quad, "face": QUAD_FACE[quad], "type": "character",
            "glyph": cell_name(glyph, local), "cell": list(quad_cell(glyph, quad)), "rot90": 0,
            "color": color}


def sample_block_faces(blocks: Sequence[str], letters: dict[str, str], rng,
                       spec: FacesSpec) -> tuple[dict[str, dict], bool]:
    """One SCENE's faces: ({block: record}, fell_back_to_replacement).

    ``letters`` is each block's letter after randomize_task_letters (its authored one otherwise);
    the front and back quads show that letter's own character pair. The draw order is fixed --
    colours for every block, then symbol cells, then rotations -- so a record reproduces from
    (seed, episode) alone.

    With ``symbols.exclusive`` every symbol appears at most once in the scene. A scene needing
    more symbol faces than there are symbols falls back to drawing with replacement, and says so.
    """
    blocks = sorted(blocks)
    out: dict[str, dict] = {}
    for b in blocks:
        g = letters[b]
        cs = spec.character_color
        front = _draw_color(rng, cs) if cs else None
        back = _draw_color(rng, cs) if cs else None
        out[b] = {"letter": g, "faces": [_character_face(g, FRONT_QUAD, front),
                                          _character_face(g, BACK_QUAD, back)]}

    fell_back = False
    sym = spec.symbols
    need = len(blocks) * len(SYMBOL_QUADS)
    if sym is None:
        picks = None
    elif sym.exclusive and need <= len(SYMBOLS):
        picks = [int(x) for x in rng.choice(len(SYMBOLS), size=need, replace=False)]
    else:
        fell_back = bool(sym.exclusive)
        picks = [int(x) for x in rng.integers(0, len(SYMBOLS), size=need)]
    rots = ([int(x) for x in rng.integers(0, 4, size=need)]
            if (sym is not None and sym.rotate) else [0] * need)

    for j, b in enumerate(blocks):
        g = out[b]["letter"]
        for k, quad in enumerate(SYMBOL_QUADS):
            n = j * len(SYMBOL_QUADS) + k
            if picks is None:
                # Symbols off: the face keeps its letter's own symbol, exactly what a whole-quadrant
                # letter swap would have shown.
                local = QUAD_LOCAL[quad]
                rec = {"symbol": cell_name(g, local), "source": f"{g}:{local[0]},{local[1]}",
                       "cell": list(quad_cell(g, quad)), "rot90": 0}
            else:
                s = SYMBOLS[picks[n]]
                rec = {"symbol": s["symbol"], "source": s["source"], "cell": list(s["cell"]),
                       "rot90": rots[n]}
            out[b]["faces"].append({"quad": quad, "face": QUAD_FACE[quad], "type": "symbol",
                                    **rec})
        out[b]["faces"].sort(key=lambda f: f["quad"])
    return out, fell_back


def sample_wave_faces(wave, active, block_names, letters_by_slot, base_seed: int,
                      spec: FacesSpec) -> tuple[dict[int, dict[str, dict]], list[int]]:
    """{env_slot: {block: record}} for one wave, plus the slots that fell back to replacement.

    Keyed on the episode's OWN index, like the glyph draw, so a shard rendering episode 300 alone
    draws the same faces as a full run.
    """
    from .seeds import _stable_seed_salt, episode_rng

    salt = _stable_seed_salt(SALT_KEY)
    out: dict[int, dict[str, dict]] = {}
    fell_back: list[int] = []
    for i in active:
        names = block_names.get(i) or []
        if not names:
            continue
        rng = episode_rng(int(base_seed) ^ salt, int(wave[i]["episode_index"]))
        out[i], fb = sample_block_faces(names, letters_by_slot.get(i) or {}, rng, spec)
        if fb:
            fell_back.append(i)
    return out, fell_back


# --- UV retargeting (ported from alphabet_permutable) -----------------------------------------

#: Rotate a unit-cell corner (lu, lv) in {0,1}^2 by k * 90 degrees about the cell centre.
_ROT = (
    lambda u, v: (u, v),
    lambda u, v: (1 - v, u),
    lambda u, v: (1 - u, 1 - v),
    lambda u, v: (v, 1 - u),
)


def quad_cell_from_uv(quad_uv: Sequence[Sequence[float]]) -> tuple[int, int]:
    """The atlas cell (col, row) one quad's ``st`` samples."""
    us = [float(p[0]) for p in quad_uv]
    vs = [float(p[1]) for p in quad_uv]
    return int((min(us) + max(us)) / 2 * GRID), int((1 - (min(vs) + max(vs)) / 2) * GRID)


def quad_corner_pattern(quad_uv: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    """Each corner's (lu, lv) in {0,1} within the quad's own authored cell.

    Must be computed from the AUTHORED ``st``: from an already-rotated one, a second rotation
    would compound across waves.
    """
    us = [float(p[0]) for p in quad_uv]
    vs = [float(p[1]) for p in quad_uv]
    c0, r0 = quad_cell_from_uv(quad_uv)
    out = []
    for u, v in zip(us, vs):
        lu = min(1, max(0, round(u * GRID - c0)))
        lv = min(1, max(0, round((v - (1 - (r0 + 1) / GRID)) * GRID)))
        out.append((int(lu), int(lv)))
    return out


def _corner_uv(cell: Sequence[int], ru: int, rv: int) -> tuple[float, float]:
    c, r = int(cell[0]), int(cell[1])
    return (c + ru) / GRID, 1 - (r + 1 - rv) / GRID


def corner_offsets(quad_uv: Sequence[Sequence[float]]) -> dict[tuple[int, int], tuple[float, float]]:
    """The asset's sub-cell framing: each CELL CORNER's offset from the exact cell boundary.

    The shipped UVs sit up to ~1.4 atlas px off the exact boundaries. Keyed by corner position,
    not by vertex, so a rotated face keeps the same framing of its cell.
    """
    pattern = quad_corner_pattern(quad_uv)
    cell = quad_cell_from_uv(quad_uv)
    out = {}
    for (lu, lv), uv in zip(pattern, quad_uv):
        eu, ev = _corner_uv(cell, lu, lv)
        out[(lu, lv)] = (float(uv[0]) - eu, float(uv[1]) - ev)
    return out


def retarget(pattern: Sequence[tuple[int, int]], cell: Sequence[int], k: int,
             offsets: dict[tuple[int, int], tuple[float, float]] | None = None
             ) -> list[tuple[float, float]]:
    """``st`` for one quad showing ``cell`` rotated by ``k`` quarter turns.

    ``offsets`` (from :func:`corner_offsets`) reproduces the asset's sub-cell framing; without it
    the corners land exactly on cell boundaries, as proc_blocks' offline bake does.
    """
    out = []
    for lu, lv in pattern:
        ru, rv = _ROT[int(k) % 4](int(lu), int(lv))
        u, v = _corner_uv(cell, ru, rv)
        du, dv = (offsets or {}).get((ru, rv), (0.0, 0.0))
        out.append((u + du, v + dv))
    return out


def build_st(authored_st: Sequence[Sequence[float]], record: dict) -> list[tuple[float, float]]:
    """The full 24-value faceVarying ``st`` for a block showing ``record``'s faces."""
    if len(authored_st) != 24:
        raise ValueError(f"expected the 6-quad decal template (24 st values), got "
                         f"{len(authored_st)}")
    by_quad = {int(f["quad"]): f for f in record["faces"]}
    out: list[tuple[float, float]] = []
    for q in range(6):
        quad = authored_st[4 * q:4 * q + 4]
        f = by_quad[q]
        out.extend(retarget(quad_corner_pattern(quad), f["cell"], f.get("rot90", 0),
                            corner_offsets(quad)))
    return out


def face_mapping_entry(record: dict) -> dict:
    """What block_variable_map carries for one block: the letter plus every face's contents."""
    return {"letter": record["letter"], "faces": [dict(f) for f in record["faces"]]}


# --- USD half (lazy imports; needs a live Isaac stage) -----------------------------------------

DECAL_MESH_HINT = "decals"
FACE_LOOKS = "BlockFaceLooks"
MDL_NAME = "AlphabetDecalDuotone"


def mdl_path() -> str:
    from pathlib import Path
    return str(Path(__file__).resolve().parent / "mdl" / f"{MDL_NAME}.mdl")


def find_decal_mesh(env_idx: int, object_name: str):
    """The decal Mesh prim of one block in one env, or None."""
    import omni.usd
    from pxr import Usd

    from .glyphs import block_prim_path

    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath(block_prim_path(env_idx, object_name))
    if not (root and root.IsValid()):
        return None
    for p in Usd.PrimRange(root):
        if p.GetTypeName() == "Mesh" and DECAL_MESH_HINT in p.GetName().lower():
            return p
    return None


def authored_st(st_attr):
    """The asset's own ``st``, read beneath any runtime override this module wrote earlier."""
    from pxr import Usd
    stack = st_attr.GetPropertyStack(Usd.TimeCode.Default())
    for spec in reversed(stack):
        if spec.default is not None:
            return [tuple(v) for v in spec.default]
    return [tuple(v) for v in st_attr.Get()]


def _ensure_duotone(stage, path: str, texture, shader_values: dict[str, float]):
    """A per-face duotone material at ``path``, created once and then only re-parameterised."""
    from pxr import Sdf, UsdShade

    mat = UsdShade.Material.Get(stage, path)
    if mat and mat.GetPrim().IsValid():
        return UsdShade.Shader.Get(stage, f"{path}/Shader")
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
    sh.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
    sh.SetSourceAsset(Sdf.AssetPath(mdl_path()), "mdl")
    sh.SetSourceAssetSubIdentifier(MDL_NAME, "mdl")
    sh.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(texture)
    sh.CreateInput("enable_opacity", Sdf.ValueTypeNames.Bool).Set(True)
    for k in ("shade_lift", "saturation_gate", "opacity_threshold"):
        sh.CreateInput(k, Sdf.ValueTypeNames.Float).Set(float(shader_values[k]))
    sh.CreateInput("blend_factor", Sdf.ValueTypeNames.Float).Set(0.0)
    sh.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f)
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"),
              mat.CreateVolumeOutput("mdl")):
        o.ConnectToSource(out)
    return sh


def _ensure_face_subset(mesh, name: str, quad: int, material):
    from pxr import UsdGeom, UsdShade

    m = UsdGeom.Mesh(mesh)
    path = mesh.GetPath().AppendChild(name)
    sub = UsdGeom.Subset.Get(mesh.GetStage(), path)
    if not (sub and sub.GetPrim().IsValid()):
        sub = UsdGeom.Subset.CreateGeomSubset(m, name, UsdGeom.Tokens.face, [quad],
                                              familyName="materialBind")
        UsdGeom.Subset.SetFamilyType(m, "materialBind", UsdGeom.Tokens.nonOverlapping)
    UsdShade.MaterialBindingAPI.Apply(sub.GetPrim()).Bind(material)
    return sub


def apply_block_faces(env_idx: int, block: str, record: dict, spec: FacesSpec) -> bool:
    """Write one block's faces onto the live stage. False when its decal could not be found."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    from .glyphs import find_decal_shader

    mesh = find_decal_mesh(env_idx, block)
    pbr = find_decal_shader(env_idx, block)
    if mesh is None or pbr is None:
        return False
    st_attr = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st").GetAttr()
    st = build_st(authored_st(st_attr), record)
    st_attr.Set([Gf.Vec2f(float(u), float(v)) for u, v in st])

    # st now carries the glyph absolutely; any translate would shift every face.
    t = pbr.GetAttribute("inputs:texture_translate")
    if not t:
        t = pbr.CreateAttribute("inputs:texture_translate", Sdf.ValueTypeNames.Float2)
    t.Set(Gf.Vec2f(0.0, 0.0))

    cs = spec.character_color
    if cs is not None:
        stage = mesh.GetStage()
        tex = pbr.GetAttribute("inputs:diffuse_texture").Get()
        # The template stores the texture relative to the block's USD. Our material lives in
        # another layer, where that relative path would resolve against the wrong directory.
        if getattr(tex, "resolvedPath", None):
            tex = Sdf.AssetPath(tex.resolvedPath)
        looks = mesh.GetParent().GetParent().GetPath().AppendChild(FACE_LOOKS)
        by_quad = {f["quad"]: f for f in record["faces"]}
        for name, quad in (("CharFront", FRONT_QUAD), ("CharBack", BACK_QUAD)):
            sh = _ensure_duotone(stage, str(looks.AppendChild(name)), tex, cs.shader)
            _ensure_face_subset(mesh, name, quad, UsdShade.Material(sh.GetPrim().GetParent()))
            color = by_quad[quad].get("color")
            # No colour drawn for this face: blend 0 returns the printed texel unchanged, which
            # keeps the binding stable instead of swapping materials per wave.
            sh.GetInput("blend_factor").Set(float(cs.shader["blend_factor"]) if color else 0.0)
            rgb = color["rgb"] if color else (1.0, 1.0, 1.0)
            sh.GetInput("diffuse_tint").Set(Gf.Vec3f(*map(float, rgb)))
    return True


def apply_wave_faces(assignment: dict[int, dict[str, dict]], spec: FacesSpec, *,
                     verbose: bool = True) -> dict[int, dict[str, dict]]:
    """Apply one wave's faces. Returns what was APPLIED, dropping blocks whose decal was missing."""
    applied: dict[int, dict[str, dict]] = {}
    missing: list[str] = []
    for env_idx, per_block in sorted(assignment.items()):
        got = {}
        for block, rec in sorted(per_block.items()):
            if apply_block_faces(env_idx, block, rec, spec):
                got[block] = rec
            else:
                missing.append(f"env{env_idx}/{block}")
        applied[env_idx] = got
    if verbose:
        n = sum(len(m) for m in applied.values())
        layers = [x for x, on in (("character_color", spec.character_color),
                                  ("symbols", spec.symbols)) if on]
        print(f"[render] randomize_block_faces: set {n} block-env pair(s) across "
              f"{len(applied)} env(s) ({', '.join(layers)})")
    if missing:
        print(f"[render] randomize_block_faces: DECAL NOT FOUND for {len(missing)} block-env "
              f"pair(s) {missing[:8]}; those blocks keep their authored faces while the record "
              f"and block_variable_map describe the sampled ones.")
    return applied
