from toyblocks.tamp.blocks.glyph_blocks import (
    DIGIT_TYPE,
    LETTER_TYPE,
    block_name,
    block_type,
    glyph_usd_subpath,
)


def test_block_10_resolves_to_the_large_library_usd() -> None:
    assert block_name("10") == "block_10"
    assert block_type("10") == DIGIT_TYPE
    assert glyph_usd_subpath("block_10", "train_blocks_large") == "train_blocks_large/usd/10.usda"
    assert glyph_usd_subpath("block_10_2", "train_blocks_large") == "train_blocks_large/usd/10.usda"


def test_single_character_glyphs_are_unchanged() -> None:
    assert glyph_usd_subpath("block_1", "train_blocks_large") == "train_blocks_large/usd/1.usda"
    assert glyph_usd_subpath("block_1_2", "train_blocks_large") == "train_blocks_large/usd/1.usda"
    assert glyph_usd_subpath("block_a") == "train_blocks_large/usd/A.usda"
    assert block_type("a") == LETTER_TYPE
    assert block_type("1") == DIGIT_TYPE
    # color cuboids and other numbers are not glyphs
    assert glyph_usd_subpath("block_red1") is None
    assert glyph_usd_subpath("block_11") is None
