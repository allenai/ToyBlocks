"""randomize_block_faces: spec, sampling, UV retargeting and the block_variable_map payload."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from toyblocks.domain_randomization import block_faces as bf
from toyblocks.domain_randomization.block_variables import block_variable_map

COLOR = {"character_color": True}
SYMBOLS_X = {"symbols": {"exclusive": True}}


def _faces(rec, kind):
    return [f for f in rec["faces"] if f["type"] == kind]


# --- spec -----------------------------------------------------------------------------------

def test_true_turns_on_both_layers_with_defaults():
    s = bf.parse_spec(True)
    assert s.character_color.hsv_range == bf.DEFAULT_HSV_RANGE
    assert s.character_color.shader == bf.DEFAULT_SHADER
    assert s.symbols == bf.SymbolSpec(exclusive=False, rotate=False)


def test_off_values_mean_off():
    for v in (None, False, {}):
        assert bf.parse_spec(v) is None


def test_a_mapping_turns_on_only_the_layers_it_names():
    s = bf.parse_spec(COLOR)
    assert s.character_color is not None and s.symbols is None
    s = bf.parse_spec(SYMBOLS_X)
    assert s.character_color is None and s.symbols.exclusive


@pytest.mark.parametrize("spec, msg", [
    ({"character_color": {"jitter": {"h": 0.1}}}, "not implemented"),
    ({"character_color": {"hsv_range": {"h": [0.9, 0.1]}}}, "backwards"),
    ({"character_color": {"hsv_range": {"h": [0, 2]}}}, r"\[0, 1\]"),
    ({"character_color": {"hue": 1}}, "unknown key"),
    ({"symbols": {"exclusive": "yes"}}, "true or false"),
    ({"bogus": True}, "unknown key"),
    ({"character_color": False, "symbols": False}, "neither"),
])
def test_malformed_specs_fail_loudly(spec, msg):
    with pytest.raises(ValueError, match=msg):
        bf.parse_spec(spec)


# --- atlas ----------------------------------------------------------------------------------

def test_there_are_144_distinct_symbols_and_no_characters_among_them():
    cells = [tuple(s["cell"]) for s in bf.SYMBOLS]
    assert len(cells) == 144 and len(set(cells)) == 144
    for s in bf.SYMBOLS:
        glyph, local = s["source"].split(":")
        assert tuple(int(x) for x in local.split(",")) not in bf.CHARACTER_LOCALS, s


def test_character_faces_show_the_letters_own_front_and_back():
    rec, _ = bf.sample_block_faces(["b"], {"b": "M"}, np.random.default_rng(0),
                                   bf.parse_spec(COLOR))
    front, back = (next(f for f in rec["b"]["faces"] if f["quad"] == q)
                   for q in (bf.FRONT_QUAD, bf.BACK_QUAD))
    assert (front["glyph"], front["face"]) == ("M", "+Y")
    assert (back["glyph"], back["face"]) == ("m", "-Y")


# --- sampling -------------------------------------------------------------------------------

BLOCKS = [f"block_{c.lower()}" for c in "ABCDEFGHIJKLMNOPQRSTUV"]          # 22, like the dataset
LETTERS = {b: b[-1].upper() for b in BLOCKS}


def test_exclusive_symbols_never_repeat_within_a_scene():
    rec, fell_back = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(3),
                                           bf.parse_spec(SYMBOLS_X))
    cells = [tuple(f["cell"]) for r in rec.values() for f in _faces(r, "symbol")]
    assert len(cells) == 4 * len(BLOCKS) and len(set(cells)) == len(cells)
    assert not fell_back


def test_exclusive_falls_back_when_the_scene_needs_more_than_144():
    many = [f"block_{i}" for i in range(40)]                              # 160 symbol faces
    rec, fell_back = bf.sample_block_faces(many, {b: "A" for b in many},
                                           np.random.default_rng(0), bf.parse_spec(SYMBOLS_X))
    assert fell_back and sum(len(_faces(r, "symbol")) for r in rec.values()) == 160


def test_symbols_are_only_drawn_from_the_symbol_set():
    rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(1),
                                   bf.parse_spec({"symbols": True}))
    allowed = {tuple(s["cell"]) for s in bf.SYMBOLS}
    assert all(tuple(f["cell"]) in allowed for r in rec.values() for f in _faces(r, "symbol"))


def test_rotation_is_symbols_only_and_off_by_default():
    off, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(1),
                                   bf.parse_spec({"symbols": True}))
    assert {f["rot90"] for r in off.values() for f in r["faces"]} == {0}
    on, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(1),
                                  bf.parse_spec({"symbols": {"rotate": True}}))
    assert {f["rot90"] for r in on.values() for f in _faces(r, "symbol")} == {0, 1, 2, 3}
    assert {f["rot90"] for r in on.values() for f in _faces(r, "character")} == {0}


def test_symbols_off_keeps_each_letters_own_symbols():
    rec, _ = bf.sample_block_faces(["b"], {"b": "A"}, np.random.default_rng(0),
                                   bf.parse_spec(COLOR))
    assert sorted(f["symbol"] for f in _faces(rec["b"], "symbol")) == \
        sorted(["apple", "airplane", "ant", "1_circle_red"])


def test_colours_respect_the_range_and_no_color_probability():
    spec = bf.parse_spec({"character_color": {"hsv_range": {"h": [0.2, 0.3], "s": [0.6, 0.7],
                                                             "v": [0.8, 0.9]}}})
    rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(2), spec)
    for r in rec.values():
        for f in _faces(r, "character"):
            h, s_, v = f["color"]["hsv"]
            assert 0.2 <= h <= 0.3 and 0.6 <= s_ <= 0.7 and 0.8 <= v <= 0.9
    none = bf.parse_spec({"character_color": {"no_color_probability": 1.0}})
    rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(2), none)
    assert all(f["color"] is None for r in rec.values() for f in _faces(r, "character"))


def test_srgb_draws_the_same_hsv_and_hands_the_shader_its_linear_value():
    lin = bf.parse_spec(COLOR)
    srgb = bf.parse_spec({"character_color": {"color_space": "srgb"}})
    assert lin.character_color.color_space == "linear"
    assert srgb.character_color.color_space == "srgb"
    a, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(5), lin)
    b, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(5), srgb)
    for blk in a:
        for fa, fb in zip(_faces(a[blk], "character"), _faces(b[blk], "character")):
            assert fa["color"]["hsv"] == fb["color"]["hsv"]     # switching space keeps the draw
            assert "space" not in fa["color"] and fb["color"]["space"] == "srgb"
            assert fb["color"]["srgb"] == fa["color"]["rgb"]     # same hsv -> rgb arithmetic
            np.testing.assert_allclose(fb["color"]["rgb"],
                                       [bf.srgb_to_linear(c) for c in fb["color"]["srgb"]], atol=1e-5)
    assert bf.srgb_to_linear(0.0) == 0.0 and abs(bf.srgb_to_linear(1.0) - 1.0) < 1e-12
    assert abs(bf.srgb_to_linear(0.5) - 0.214041) < 1e-6      # mid-grey shows at ~21% linear
    with pytest.raises(ValueError, match="color_space"):
        bf.parse_spec({"character_color": {"color_space": "rec709"}})


WIDE = {"color_space": "srgb", "hsv_range": {"s": [0.3, 1.0], "v": [0.1, 1.0]},
        "shader": {"blend_factor": 1.0, "shade_lift": 1.0}}


def test_min_distance_from_wood_redraws_colours_that_look_like_the_wood():
    assert bf.wood_distance([bf.srgb_to_linear(c) for c in bf.WOOD_SRGB]) == 0.0
    assert bf.wood_distance([0, 0, 0]) > 80 > 20 > bf.wood_distance([1, 1, 1])   # white ~ wood
    plain = bf.parse_spec({"character_color": WIDE})
    guard = bf.parse_spec({"character_color": {**WIDE, "min_distance_from_wood": 20}})
    near, n = 0, 0
    for seed in range(20):
        a, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(seed), plain)
        b, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(seed), guard)
        for blk in a:
            for f in _faces(a[blk], "character"):
                near += bf.wood_distance(f["color"]["rgb"]) < 20
                assert "wood_distance" not in f["color"]
            for f in _faces(b[blk], "character"):
                n += 1
                assert f["color"]["wood_distance"] >= 20
                assert abs(bf.wood_distance(f["color"]["rgb"]) - f["color"]["wood_distance"]) < 0.01
    assert near > 0 and n == 20 * len(BLOCKS) * 2       # the guard had something to redraw
    again, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(19), guard)
    assert again == b                                   # still reproducible from the seed


def test_min_distance_from_wood_off_keeps_the_draws_unchanged():
    a, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(7),
                                 bf.parse_spec({"character_color": WIDE}))
    b, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(7),
                                 bf.parse_spec({"character_color": {**WIDE,
                                                                    "min_distance_from_wood": 0}}))
    assert a == b


@pytest.mark.parametrize("value", [-1, 101, "20", True])
def test_min_distance_from_wood_must_be_a_distance(value):
    with pytest.raises(ValueError, match="min_distance_from_wood"):
        bf.parse_spec({"character_color": {**WIDE, "min_distance_from_wood": value}})


@pytest.mark.parametrize("shader", [{}, {"blend_factor": 0.9, "shade_lift": 1.0},
                                    {"blend_factor": 1.0, "shade_lift": 0.5},
                                    {"blend_factor": 1.0, "shade_lift": 1.0, "saturation_gate": 0.2}])
def test_the_guard_needs_a_shader_that_renders_the_drawn_colour(shader):
    with pytest.raises(ValueError, match="needs shader blend_factor 1.0"):
        bf.parse_spec({"character_color": {**WIDE, "shader": shader, "min_distance_from_wood": 20}})


def test_a_range_that_hugs_the_wood_is_refused_at_load():
    with pytest.raises(ValueError, match="widen hsv_range"):
        bf.parse_spec({"character_color": {
            "color_space": "srgb", "min_distance_from_wood": 30, "shader": WIDE["shader"],
            "hsv_range": {"h": [0.06, 0.10], "s": [0.3, 0.4], "v": [0.9, 1.0]}}})


MIX = {"shader": {"blend_factor": 1.0, "shade_lift": 1.0}, "min_distance_from_wood": 20,
       "mix": [{"weight": 0.7, "color_space": "srgb",
                "hsv_range": {"s": [0.3, 1.0], "v": [0.1, 1.0]}},
               {"weight": 0.3, "color_space": "linear", "min_distance_from_wood": 10,
                "hsv_range": {"s": [0.5, 1.0], "v": [0.5, 0.95]}}]}


def test_a_mix_draws_each_face_from_one_band_at_its_weight():
    spec = bf.parse_spec({"character_color": MIX})
    b0, b1 = spec.character_color.mix
    assert (b0.weight, b0.color_space, b0.min_distance_from_wood) == (0.7, "srgb", 20.0)
    assert (b1.weight, b1.color_space, b1.min_distance_from_wood) == (0.3, "linear", 10.0)
    faces = []
    for seed in range(120):
        rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(seed), spec)
        faces += [f["color"] for r in rec.values() for f in _faces(r, "character")]
    share = np.mean([c["band"] == 1 for c in faces])
    assert abs(share - 0.3) < 0.04, share
    for c in faces:
        band = spec.character_color.mix[c["band"]]
        assert c["space"] == band.color_space and ("srgb" in c) == (band.color_space == "srgb")
        assert all(band.hsv_range[k][0] <= x <= band.hsv_range[k][1]
                   for k, x in zip("hsv", c["hsv"]))
        assert c["wood_distance"] >= band.min_distance_from_wood
    again, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(119), spec)
    assert [f["color"] for r in again.values() for f in _faces(r, "character")] == faces[-len(BLOCKS) * 2:]


def test_mix_bands_inherit_the_top_level_space_and_guard():
    even = bf.parse_spec({"character_color": {"mix": [{}, {"color_space": "srgb"}]}})
    assert [b.weight for b in even.character_color.mix] == [1.0, 1.0]   # no weight: even split
    spec = bf.parse_spec({"character_color": {
        "color_space": "srgb", "mix": [{"weight": 1}, {"weight": 2, "color_space": "linear"}]}})
    b0, b1 = spec.character_color.mix
    assert (b0.color_space, b1.color_space) == ("srgb", "linear")
    assert b0.hsv_range == bf.DEFAULT_HSV_RANGE and b0.min_distance_from_wood == 0.0
    rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(0), spec)
    assert all("wood_distance" not in f["color"] for r in rec.values() for f in _faces(r, "character"))


@pytest.mark.parametrize("cc, msg", [
    ({"mix": []}, "non-empty list"),
    ({"mix": {"weight": 1}}, "non-empty list"),
    ({"mix": [{"weight": 0}]}, "weight must be a positive"),
    ({"mix": [{"weight": True}]}, "weight must be a positive"),
    ({"mix": [{"weight": None}]}, "weight must be a positive"),
    ({"mix": [{"weight": float("inf")}, {"weight": 1}]}, "weight must be a positive finite"),
    ({"mix": [{"weight": 1e308}, {"weight": 1e308}]}, "overflow"),
    ({"mix": [{"weight": 1, "hue": 1}]}, "unknown key"),
    ({"mix": [{"weight": 1}], "hsv_range": {"v": [0, 1]}}, "inside each mix band"),
    ({"mix": [{"weight": 1, "color_space": "rec709"}]}, r"mix\[0\]\.color_space"),
    ({"mix": [{"weight": 1}, {"weight": 1, "min_distance_from_wood": 20}]},
     r"mix\[1\]\.min_distance_from_wood needs shader"),
    ({"shader": {"blend_factor": 1.0, "shade_lift": 1.0},
      "mix": [{"weight": 1}, {"weight": 1, "min_distance_from_wood": 30, "color_space": "srgb",
                               "hsv_range": {"h": [0.06, 0.1], "s": [0.3, 0.4], "v": [0.9, 1.0]}}]},
     r"mix\[1\]: only"),
])
def test_malformed_mixes_fail_loudly(cc, msg):
    with pytest.raises(ValueError, match=msg):
        bf.parse_spec({"character_color": cc})


def test_front_and_back_colours_are_drawn_independently():
    rec, _ = bf.sample_block_faces(BLOCKS, LETTERS, np.random.default_rng(4),
                                   bf.parse_spec(COLOR))
    assert any(_faces(r, "character")[0]["color"] != _faces(r, "character")[1]["color"]
               for r in rec.values())


def test_a_scene_reproduces_from_seed_and_episode_alone():
    wave = [{"episode_index": 300}, {"episode_index": 7}]
    names = {0: BLOCKS[:5], 1: BLOCKS[5:9]}
    letters = {i: {b: LETTERS[b] for b in n} for i, n in names.items()}
    spec = bf.parse_spec(True)
    full, _ = bf.sample_wave_faces(wave, [0, 1], names, letters, 11, spec)
    alone, _ = bf.sample_wave_faces([wave[0]], [0], {0: names[0]}, {0: letters[0]}, 11, spec)
    assert full[0] == alone[0], "episode 300 must not depend on who shares its wave"


# --- UV retargeting -------------------------------------------------------------------------

def _template_st(glyph):
    """An authored st with the shipped template's corner order and a sub-cell offset."""
    out = []
    pattern = [(0, 0), (1, 0), (1, 1), (0, 1)]
    for q in range(6):
        off = {(lu, lv): (0.0003 * (1 if lu == 0 else -1), 0.0002 * (1 if lv == 1 else -1))
               for lu, lv in pattern}
        out.extend(bf.retarget(pattern, bf.quad_cell(glyph, q), 0, off))
    return out


def test_an_unchanged_block_reproduces_its_authored_st():
    for g in ("A", "M", "7", "10"):
        rec, _ = bf.sample_block_faces(["b"], {"b": g}, np.random.default_rng(0),
                                       bf.parse_spec(COLOR))
        assert np.allclose(bf.build_st(_template_st(g), rec["b"]), _template_st(g), atol=1e-9)


def test_a_full_turn_is_the_identity_and_quarter_turns_permute_the_corners():
    pattern = [(0, 0), (1, 0), (1, 1), (0, 1)]
    cell = (5, 8)
    assert bf.retarget(pattern, cell, 4) == bf.retarget(pattern, cell, 0)
    corners = {tuple(round(c, 9) for c in uv) for uv in bf.retarget(pattern, cell, 0)}
    for k in (1, 2, 3):
        turned = bf.retarget(pattern, cell, k)
        assert {tuple(round(c, 9) for c in uv) for uv in turned} == corners
        assert turned != bf.retarget(pattern, cell, 0)


_ASSETS = Path.home() / ".toyblocks/objects/train_blocks_large/usd"


@pytest.mark.skipif(not _ASSETS.is_dir(), reason="train_blocks_large not installed")
def test_every_shipped_letter_reproduces_exactly_from_any_block():
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    root = sorted(p for p in _ASSETS.iterdir() if p.is_dir())[-1]

    def st_of(g):
        s = Usd.Stage.Open(str(root / f"{g}.usda"))
        m = next(p for p in s.Traverse() if p.GetTypeName() == "Mesh" and "Decals" in p.GetName())
        return [tuple(v) for v in UsdGeom.PrimvarsAPI(m).GetPrimvar("st").Get()]

    base = st_of("A")
    for g in bf.ATLAS_GLYPHS:
        rec, _ = bf.sample_block_faces(["b"], {"b": g}, np.random.default_rng(0),
                                       bf.parse_spec(COLOR))
        assert np.allclose(bf.build_st(base, rec["b"]), st_of(g), atol=1e-6), g


# --- block_variable_map ---------------------------------------------------------------------

def test_faces_ride_on_the_swapped_token():
    rec, _ = bf.sample_block_faces(["block_a"], {"block_a": "M"}, np.random.default_rng(0),
                                   bf.parse_spec(True))
    bvm = block_variable_map({"block_a": "M"}, face_mapping=rec)
    entry = bvm["block_m"]
    assert entry["from"] == "block_a" and entry["letter"] == "M"
    assert {f["quad"] for f in entry["faces"]} == set(range(6))


def test_an_unswapped_block_keeps_its_own_name_as_the_key():
    rec, _ = bf.sample_block_faces(["block_a"], {"block_a": "A"}, np.random.default_rng(0),
                                   bf.parse_spec(SYMBOLS_X))
    bvm = block_variable_map(face_mapping=rec)
    assert set(bvm) == {"block_a"} and bvm["block_a"]["kind"] == "glyph"
    assert len(_faces(bvm["block_a"], "symbol")) == 4
