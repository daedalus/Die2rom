import hashlib
import json
import shutil
import subprocess
import zlib

import cv2
import numpy as np
import pytest

from die2rom import rom
from die2rom.rom import (
    ALIKE,
    CHIP_LAYOUTS,
    LOCAL_GAIN,
    ODD,
    PAIR_LAYOUTS,
    POOR,
    RELEARN_LIMIT,
    TMC0350_STRAPS,
    TMC0430_STRAPS,
    TMS6125_STRAPS,
    UNSURE,
    N,
    _add_outlines,
    _check_halves,
    _features,
    _file_cells,
    _find_grid,
    _local_contrast,
    _outvote_dirt,
    _relearn,
    _tilt,
    _to_file,
    code_check,
    d8041_bytes,
    dmg_bytes,
    flatten,
    hp35_words,
    kr3600_words,
    mcs6530_bytes,
    mk51_words,
    msp430_bytes,
    myk82_words,
    parse_dump,
    parse_known,
    parse_parity,
    pic7040_bytes,
    read_bits,
    read_pairs,
    read_rom,
    read_sides,
    repair_bits,
    solve_layout,
    tmc0350_bytes,
    tmc0430_bytes,
    tms0800_words,
    tms0980_words,
    tms1000_bytes,
    tms1000c_bytes,
    tms1400_bytes,
    tms1700_bytes,
    tms6125_bytes,
    ucom4_bytes,
    verilog,
    z8611_bytes,
)


def _bits(rows, cols, seed=0, share=0.4):
    return np.random.default_rng(seed).random((rows, cols)) < share


def _photo(bits, pitch=10, group=16, gap=9, margin=0, noise=12, seed=1):
    """Draw outlined bright pads on dull wiring, with a ground line in mid-group."""
    rng = np.random.default_rng(seed)
    rows, cols = bits.shape
    xs = margin + pitch // 2 + np.arange(cols) * pitch + (np.arange(cols) + group // 2) // group * gap
    ys = margin + 7 + np.arange(rows) * 14
    image = np.full((ys[-1] + 8 + margin, xs[-1] + pitch // 2 + 1 + margin, 3), (60, 120, 150), float)
    image[:, ::5] -= 25
    for r, c in np.argwhere(bits):
        cv2.rectangle(image, (int(xs[c]) - 4, int(ys[r]) - 4), (int(xs[c]) + 4, int(ys[r]) + 4),
                      (20, 40, 60), -1)
        cv2.rectangle(image, (int(xs[c]) - 3, int(ys[r]) - 3), (int(xs[c]) + 3, int(ys[r]) + 3),
                      (110, 190, 240), -1)
    image += rng.normal(0, noise, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8), 0, 255).astype(np.uint8)


def test_reads_noisy_array_with_ground_lines():
    bits = _bits(32, 64)
    z, xs, ys, _, missed = read_bits(_photo(bits), 32, 64)
    assert ((z > 0) == bits).all() and missed == []
    assert len(xs) == 64 and len(ys) == 32


def test_reads_dark_marks():
    bits = _bits(32, 64, seed=3)
    z, *_ = read_bits(255 - _photo(bits), 32, 64)
    assert ((z > 0) == bits).all()


def test_warns_when_the_grid_leaves_marks_out():
    bits = _bits(33, 64, seed=4)
    *_, missed = read_bits(_photo(bits), 32, 64)
    assert set(missed) & {"top", "bottom", "a row gap"}


def test_reports_a_blank_edge_column(tmp_path):
    bits = _bits(32, 64, seed=7)
    for name, first in (("full", bits[:, 0]), ("blank", False)):
        bits[:, 0] = first
        cv2.imwrite(str(tmp_path / f"{name}.png"), _photo(bits))
        *_, report = read_rom(tmp_path / f"{name}.png", tmp_path / name, 32, 64)
        assert report["blank_edge"] == (name == "blank")


def test_damaged_cells_are_reported():
    bits = _bits(32, 64, seed=5)
    photo = _photo(bits)
    photo[100:160, 200:300] = np.random.default_rng(6).integers(0, 256, (60, 100, 3))
    z, _, _, oddness, _ = read_bits(photo, 32, 64)
    wrong = (z > 0) != bits
    clean = np.ones_like(bits)
    clean[6:12, 17:30] = False
    assert not wrong[clean].any()
    doubt = (np.abs(z) < UNSURE) | (oddness > ODD)
    assert doubt[wrong].mean() > 0.8 and doubt[clean].mean() < 0.02


@pytest.mark.parametrize("rows, cols", [(32, 64), (64, 128)])
def test_flags_cells_half_under_dirt(rows, cols):
    bits = _bits(rows, cols, seed=14)
    xs, ys = 8 + np.arange(cols) * 12, 8 + np.arange(rows) * 14
    clean = _uneven_photo(bits, xs, ys)
    photo = clean.copy()
    dirty = np.zeros_like(bits)
    for r, c in [(r, c) for r in range(3, rows - 2, 6) for c in range(3, cols - 4, 8)]:
        dirty[r, c] = True
        cv2.ellipse(photo, (int(xs[c]) - 4, int(ys[r])), (4, 6), 0, 0, 360, (15, 25, 30), -1)
    doubts = []
    for image in (photo, clean):
        z, _, _, oddness, _ = read_bits(image, rows, cols)
        doubts.append((np.abs(z) < UNSURE) | (oddness > ODD))
        assert ((z > 0) == bits)[~dirty].all()
    assert doubts[0][dirty].mean() > 0.9 and doubts[0][~dirty].mean() < 0.02
    # Falsification: the same photo without dirt raises next to no doubt.
    assert doubts[1].mean() < 0.02


def test_doubts_cells_whose_halves_disagree():
    bits, other = _bits(32, 64, seed=16), _bits(32, 64, seed=17)
    rng = np.random.default_rng(18)

    def cells(values):
        raw = rng.normal(0, 0.3, (values.size, N, N, 5))
        raw[values.ravel()] += 1
        return raw

    raw, z = cells(bits), np.where(bits, 1.0, -1.0)
    # Falsification: halves that agree leave the confidence alone.
    assert (_check_halves(raw, z) == z).all()
    torn = np.zeros(bits.size, bool)
    torn[::250] = True
    split = raw.copy()
    split[torn, :, N // 2:] = cells(~bits)[torn, :, N // 2:]
    checked = _check_halves(split, z)
    assert ((np.abs(checked).ravel() < UNSURE) == torn).all()
    assert (np.sign(checked) == z).all()
    # Adversarial: a side that shows another array altogether must not raise doubt.
    split = raw.copy()
    split[:, :, N // 2:] = cells(other)[:, :, N // 2:]
    assert (_check_halves(split, z) == z).mean() > 0.98


def test_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        read_bits(np.zeros((60, 60, 3), np.uint8), 32, 64)
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="--box"):
        read_rom(path, tmp_path, 8, 8, box=(50, 50, 80, 10))
    with pytest.raises(ValueError):
        read_rom(path, tmp_path, 8, 8)


def test_known_gap_helps_when_half_the_columns_are_blank():
    bits = _bits(32, 64, seed=9)
    bits[:, np.arange(64) % 16 >= 8] = False
    bits[::3, 8::16] = True
    z, xs, *_ = read_bits(_photo(bits), 32, 64, column_gap=(16, 8))
    assert ((z > 0) == bits).all()
    assert (np.nonzero(np.diff(xs) > 14)[0] == [7, 23, 39, 55]).all()


def _uneven_photo(bits, xs, ys, wired=False, noise=12, seed=1):
    """Draw _photo's pads at given places; wired rows have a wire above or below in turn."""
    rng = np.random.default_rng(seed)
    image = np.full((int(ys[-1]) + 8, int(xs[-1]) + 6, 3), (60, 120, 150), float)
    if wired:
        for r, y in enumerate(ys):
            side = -5 if r % 2 else 5
            cv2.line(image, (0, int(y) + side), (image.shape[1], int(y) + side), (150, 30, 60), 3)
    for r, c in np.argwhere(bits):
        x, y = int(xs[c]), int(ys[r])
        cv2.rectangle(image, (x - 4, y - 4), (x + 4, y + 4), (20, 40, 60), -1)
        cv2.rectangle(image, (x - 3, y - 3), (x + 3, y + 3), (110, 190, 240), -1)
    image += rng.normal(0, noise, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("turned", [False, True])
def test_regression_alternate_rows_hide_the_bits(turned):
    # As on the TI TMS0119, where the read sorted rows, not bits.
    bits = _bits(32, 48, seed=11)
    photo = _uneven_photo(bits, 7 + np.arange(48) * 12, 7 + np.arange(32) * 14, wired=True)
    if turned:
        bits, photo = bits.T, photo.transpose(1, 0, 2)
    z, *_ = read_bits(photo, *bits.shape)
    assert ((z > 0) == bits).all()


def test_reports_poor_quality_without_marks(tmp_path):
    # Falsification: with no marks at all, a read can only show the wires.
    ys = 7 + np.arange(32) * 14
    for name, bits in (("empty", np.zeros((32, 48), bool)), ("marked", _bits(32, 48, seed=11))):
        cv2.imwrite(str(tmp_path / f"{name}.png"),
                    _uneven_photo(bits, 7 + np.arange(48) * 12, ys, wired=True))
        *_, report = read_rom(tmp_path / f"{name}.png", tmp_path / name, 32, 48)
        assert (report["quality"] < POOR) == (name == "empty")


def test_real_alternate_rows_are_kept():
    # Adversarial: rows that really are mostly full and mostly empty in turn.
    bits = _bits(32, 48, seed=12, share=0.2)
    bits[::2] ^= True
    photo = _uneven_photo(bits, 7 + np.arange(48) * 12, 7 + np.arange(32) * 14)
    z, *_ = read_bits(photo, 32, 48)
    assert min(((z > 0) != bits).sum(), ((z > 0) == bits).sum()) == 0


@pytest.mark.parametrize("change", ["pairs", "wide gaps", "strap", "gap in the middle"])
def test_reads_uneven_grids(change):
    bits = _bits(32, 64, seed=13)
    i, j = np.arange(64), np.arange(32)
    xs, ys = 8 + i * 12, 8 + j * 14
    if change == "pairs":                         # HP-35: 27 and 48 px in turn
        xs = 8 + i // 2 * 28 + i % 2 * 10
    elif change == "wide gaps":                   # 1986VE91T: 4.5 extra columns every 16
        xs = xs + (i + 8) // 16 * 54
    elif change == "strap":                       # HP-35: one extra line between the rows
        ys = ys + j // 16 * 13
    else:                                         # TMS0119: both, in pairs of rows
        xs, ys = xs + i // 32 * 17, 8 + j // 2 * 30 + j % 2 * 11
    z, found_x, found_y, _, missed = read_bits(_uneven_photo(bits, xs, ys), 32, 64)
    assert ((z > 0) == bits).all() and missed == []
    # No line may sit nearer to its neighbour's place than to its own.
    assert np.abs(found_x - xs).max() < 5 and np.abs(found_y - ys).max() < 5.5


def test_tms1000_layout():
    # Positions from Sean Riddle's published map of the ROM array.
    bits = np.zeros((128, 128), bool)
    bits[3, 0] = bits[35, 127] = bits[64 + 3, 16] = True
    data = tms1000_bytes(bits)
    assert data[0] == 1 and data[8 * 64 + 8] == 0x80 and data[0x400] == 2
    assert np.unpackbits(tms1000_bytes(_bits(128, 128))).sum() == _bits(128, 128).sum()
    with pytest.raises(ValueError):
        tms1000_bytes(np.zeros((32, 64), bool))


def test_tms1000c_layout():
    # Positions from a read that matches MAME's SHA-1, XL 25.
    bits = np.zeros((64, 128), bool)
    bits[0, 0] = bits[1, 127] = bits[63, 16 + 9] = True
    data = tms1000c_bytes(bits)
    assert len(data) == 1024 and np.count_nonzero(data) == 3
    assert data[0] == 0x80 and data[15 * 64 + 1] == 1 and data[9 * 64 + 63] == 0x40


def test_tms1000c_is_not_the_tms1000_order():
    # Falsification: the arrays have one shape, so only the order tells the two chips apart.
    bits = _bits(64, 128, seed=12)
    assert not np.array_equal(tms1000c_bytes(bits), tms1000_bytes(bits))
    for turned in (bits[::-1], bits[:, ::-1], ~bits):
        assert not np.array_equal(tms1000c_bytes(bits), tms1000c_bytes(turned))


def test_tms1000c_rejects_a_tms1100():
    # Adversarial: two TMS1000C arrays stacked look like a TMS1100, which tms1000 takes.
    with pytest.raises(ValueError, match="tms1000c"):
        tms1000c_bytes(np.zeros((128, 128), bool))


def test_tms1400_layout():
    # Positions from reads that match MAME's SHA-1, such as Dark Tower.
    bits = np.zeros((128, 256), bool)
    bits[3, 0] = bits[67, 254] = bits[3, 48] = True
    data = tms1400_bytes(bits)
    assert len(data) == 4096 and np.count_nonzero(data) == 3
    assert data[0] == 1 and data[0xC00 + 9 * 64] == 0x80 and data[0x800] == 2


def test_tms1700_layout():
    # Positions from reads that match MAME's SHA-1, such as Pocket Repeat.
    bits = np.zeros((32, 128), bool)
    bits[3, 0] = bits[30, 13] = bits[3, 7 * 16 + 7] = True
    data = tms1700_bytes(bits)
    assert len(data) == 512 and np.count_nonzero(data) == 3
    assert data[0] == 1 and data[2 * 64 + 63] == 1 and data[7 * 64] == 0x80


def test_tms0980_layout():
    # Positions from reads that match MAME's SHA-1, such as the TI-30.
    bits = np.zeros((128, 144), bool)
    bits[0, 0] = bits[3, 136] = bits[126, 16] = True
    words = tms0980_words(bits)
    assert len(words) == 2048 and np.count_nonzero(words) == 3
    assert words[0] == 1 and words[15 * 128 + 1] == 0x100 and words[127] == 2


def test_myk82_layout():
    # Positions from two photos that agree with Travis Goodspeed's published dump.
    bits = np.zeros((256, 544), bool)
    bits[0, 16] = bits[1, 1] = bits[255, 542] = bits[:, 0] = True
    words = myk82_words(bits)
    assert len(words) == 4096 and np.count_nonzero(words) == 3
    assert words[0] == 1 and words[31] == 1 and words[255 * 16] == 1 << 31


# Marked cells and the words they must give, worked out by hand. The orders come from reads that
# match a dump or listing; the Z8611's from its published decoder.
PLACES = {
    # Page 14 is leftmost, page 0 rightmost; the address counts up from the bottom row.
    "ucom4": (ucom4_bytes, 2048, [(127, 0), (126, 15), (0, 127)], {14 * 128: 0x80, 1: 0x80, 127: 1}),
    # Blocks 8 to 15, then 7 down to 0.
    "d8041": (d8041_bytes, 1024, [(0, 0), (63, 15), (5, 112 + 8)], {8 * 64: 0x80, 63: 0x80, 7 * 64 + 5: 1}),
    "dmg": (dmg_bytes, 256, [(0, 0), (1, 0), (0, 127)], {0: 0x80, 1: 0x80, 240: 1}),
    # Two bytes of a word lie side by side, the low one to the right.
    "msp430": (msp430_bytes, 1024, [(0, 15), (0, 7), (63, 112)], {0: 0x80, 1: 0x80, 1023: 1}),
    "mk51": (mk51_words, 1024, [(0, 0), (1, 351), (63, 1)], {0: 1, 15 * 64 + 1: 1 << 21, 127: 1}),
    # Bits run up in tens of 8 columns from the right; words run down the rows.
    "hp35": (hp35_words, 256, [(0, 0), (31, 79), (1, 1)], {0: 1, 255: 1 << 9, 9: 1}),
    # The first two rows are the maker's test ROM; rows 4 and 5 are swapped.
    "z8611": (z8611_bytes, 4096, [(0, 0), (2, 30), (5, 128 + 1), (4, 0)], {0: 1, 64: 0x10, 96 + 15: 1}),
    # Bit 0 is the top block of 16 rows; its lower 8 rows run backwards.
    "mcs6530": (mcs6530_bytes, 1024, [(0, 0), (8, 0), (15, 63), (112, 1)],
                {0: 1, 15 * 64: 1, 8 * 64 + 63: 1, 1: 0x80}),
    # Ten words a row, one block of 10 columns per bit.
    "kr3600": (kr3600_words, 360, [(0, 0), (35, 99), (1, 12)], {0: 1, 359: 1 << 9, 12: 2}),
    # Address 0 is at the right; the top bit's rows run page 4 to 0, the next bit's 0 to 4.
    "tms0800": (tms0800_words, 320, [(4, 63), (5, 63), (50, 0)], {0: 0x600, 4 * 64 + 63: 1}),
    # Page 2 is leftmost in each bit's 48 columns; the last strap splits a group of 24.
    "tmc0430": (tmc0430_bytes, 6144, [(127, 50), (0, 0), (127, 399)],
                {0: 1, 47 * 128: 0x40, 6143: 0x80}),
    # Address 0 is at the bottom right; bit 7 is the leftmost block, after the strap at the edge.
    "tms6125": (tms6125_bytes, 4096, [(127, 260), (0, 1), (127, 229)], {0: 1, 31 * 128: 1, 4095: 0x80}),
    "tmc0350": (tmc0350_bytes, 16384, [(255, 515), (0, 0), (255, 452)], {0: 1, 63 * 256: 1, 16383: 0x80}),
    "pic7040": (pic7040_bytes, 4096, [(4, 65), (37, 65), (244, 2)], {0: 3, 0xB01: 0x80}),
}


@pytest.mark.parametrize("name", PLACES)
def test_chip_layout_places(name):
    reorder, size, cells, expected = PLACES[name]
    bits = np.zeros(SHAPES[name], bool)
    bits[tuple(np.transpose(cells))] = True
    words = reorder(bits)
    assert len(words) == size
    assert {int(a): int(words[a]) for a in np.flatnonzero(words)} == expected


def test_same_size_layouts_differ():
    # Falsification: these arrays have one size, so only the order tells the chips apart.
    same = [n for n in CHIP_LAYOUTS if SHAPES[n] == (64, 128)]
    bits = _bits(64, 128, seed=13)
    assert len(same) >= 4
    assert len({CHIP_LAYOUTS[n][0](bits).tobytes() for n in same}) == len(same)


def test_z8611_needs_the_test_rows():
    # Adversarial: a box without the two test ROM rows would shift every address.
    with pytest.raises(ValueError, match="z8611"):
        z8611_bytes(np.zeros((128, 256), bool))


def test_mcs6530_rejects_a_turned_array():
    # Adversarial: a photo on its side has as many bits, but they would come out scrambled.
    with pytest.raises(ValueError, match="mcs6530"):
        mcs6530_bytes(np.zeros((64, 128), bool))


def _grid_read(bits, shift):
    """A photo, and what a grid that lies shift px beside its columns makes of it."""
    photo = _uneven_photo(bits, 10 + np.arange(bits.shape[1]) * 10, 10 + np.arange(len(bits)) * 14)
    stack = _features(photo, 10)
    xs, ys = 10.0 + np.arange(bits.shape[1]) * 10 + shift, 10.0 + np.arange(len(bits)) * 14
    _, z, _, oddness = rom._classify_lines(rom._patches(stack, xs, ys, 10), bits.shape)
    return stack, (0.0, z, xs, ys, oddness, [])


def test_regression_grid_half_a_cell_off():
    # On the edges between cells a mark darkens two of them; TMC0430: 6394 of 7640 known bits were wrong.
    bits = _bits(32, 64, seed=21)
    stack, (_, z, xs, *rest) = _grid_read(bits, -5)
    left = np.pad(bits, ((0, 0), (1, 0)))[:, :-1]
    best = 0.0, np.where(bits | left, 1.0, -1.0), xs, *rest
    assert rom._lone(best[1] > 0, 1) < rom.LONE
    _, z, xs, *_ = rom._step_half(stack, best, 10)
    assert xs[0] == 10 and ((z > 0) == bits).all()


def test_right_grid_does_not_step():
    # Falsification: a grid on the cells stays where it is.
    stack, best = _grid_read(_bits(32, 64, seed=22), 0)
    assert rom._step_half(stack, best, 10) is best


def test_paired_columns_do_not_step():
    # Adversarial: here every run really is two cells long, and half a cell on that does not change.
    bits = np.repeat(_bits(32, 32, seed=23), 2, axis=1)
    stack, best = _grid_read(bits, 0)
    assert rom._lone(best[1] > 0, 1) < rom.LONE
    assert rom._step_half(stack, best, 10) is best


def test_kr3600_rejects_a_missing_mode_row():
    # Adversarial: one row short would shift every later key by a mode.
    with pytest.raises(ValueError, match="kr3600"):
        kr3600_words(np.zeros((35, 100), bool))


def test_kr3600_is_not_packed_words():
    # Falsification: taking each 10 columns as one word is another order.
    bits = _bits(36, 100, seed=18)
    packed = bits.reshape(360, 10) @ (1 << np.arange(10))
    assert (kr3600_words(bits) != packed).any()


def test_tms0800_rejects_strap_rows():
    # Adversarial: the five strap rows counted as bits would shift the words.
    with pytest.raises(ValueError, match="tms0800"):
        tms0800_words(np.zeros((60, 64), bool))


def test_tms0800_pages_alternate():
    # Falsification: the pages do not run the same way for every bit.
    bits = np.zeros((55, 64), bool)
    bits[::5] = True
    words = tms0800_words(bits)
    assert (words[:64] == 0b01010101010).all() and (words[256:] == 0b10101010101).all()


def test_tmc0430_needs_the_straps():
    # Adversarial: 384 columns are the bits alone, whose grid is uneven.
    with pytest.raises(ValueError, match="tmc0430"):
        tmc0430_bytes(np.zeros((128, 384), bool))


def test_tmc0430_ignores_the_straps():
    # Falsification: whatever a strap looks like, it is no bit.
    bits = np.zeros((128, 400), bool)
    bits[:, list(TMC0430_STRAPS)] = True
    assert not tmc0430_bytes(bits).any()


def test_tms6125_needs_the_straps():
    # Adversarial: 256 columns are the bits alone, whose grid is uneven.
    with pytest.raises(ValueError, match="tms6125"):
        tms6125_bytes(np.zeros((128, 256), bool))


def test_tmc0350_needs_the_straps():
    # Adversarial: 512 columns are the bits alone, whose grid is uneven.
    with pytest.raises(ValueError, match="tmc0350"):
        tmc0350_bytes(np.zeros((256, 512), bool))


def test_tmc0350_ignores_the_straps():
    # Falsification: what stands in a strap column is not a bit.
    bits = np.zeros((256, 516), bool)
    bits[:, TMC0350_STRAPS] = True
    assert not tmc0350_bytes(bits).any()


def test_pic7040_needs_the_straps_left_out():
    # Adversarial: with its seven strap rows the array has 263 rows.
    with pytest.raises(ValueError, match="pic7040"):
        pic7040_bytes(np.zeros((263, 128), bool))


def test_pic7040_keeps_data_bits_apart():
    # Falsification: each block of 32 rows holds one data bit of every byte and no other.
    for bit in range(8):
        bits = np.zeros((256, 128), bool)
        bits[32 * bit:32 * bit + 32] = True
        assert (pic7040_bytes(bits) == 1 << bit).all()


def test_tms6125_ignores_the_straps():
    # Falsification: whatever a strap looks like, it is no bit.
    bits = np.zeros((128, 261), bool)
    bits[:, list(TMS6125_STRAPS)] = True
    assert not tms6125_bytes(bits).any()


def _read_by_row_gap(tmp_path, monkeypatch, missed, noise):
    """read_rom with a reader that says what a plain grid misses, and how noisy the read is with the gap."""
    seen = []

    def read(image, rows, cols, column_gap=None, row_gap=None):
        seen.append(row_gap)
        blur = np.random.default_rng(3).normal(0, noise if row_gap else 0.3, (128, 144))
        return (np.where(_bits(128, 144), 1.0, -1.0) + blur, np.arange(144) * 5, np.arange(128) * 5,
                np.zeros((128, 144)), [] if row_gap else missed)

    monkeypatch.setattr(rom, "read_bits", read)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((640, 720, 3), np.uint8))
    return seen, read_rom(tmp_path / "die.png", tmp_path, 128, 144, layout="tms0980")[2]


def test_regression_strap_read_as_a_row(tmp_path, monkeypatch):
    # TI Programmer: the strap after row 64 was taken for a row, and the last row fell out.
    seen, report = _read_by_row_gap(tmp_path, monkeypatch, ["bottom"], 0.1)
    assert seen == [None, (64, 64)] and report["row_gap"] == [64, 64] and report["marks_missed"] == []


def test_row_strap_is_not_assumed(tmp_path, monkeypatch):
    # Falsification: some chips of the family have no strap; a grid that misses nothing stays.
    seen, report = _read_by_row_gap(tmp_path, monkeypatch, [], 0.1)
    assert seen == [None] and report["row_gap"] is None


def test_row_strap_must_read_clearer(tmp_path, monkeypatch):
    # Adversarial: marks past the edge may be another circuit; then the gap reads worse.
    seen, report = _read_by_row_gap(tmp_path, monkeypatch, ["bottom"], 0.5)
    assert len(seen) == 2 and report["row_gap"] is None


@pytest.mark.parametrize("share, warns", [(0.5, True), (0.3, False)])
def test_warns_of_even_shares(tmp_path, monkeypatch, capsys, share, warns):
    # TMC0805: 47% marks, and the read came out turned over against that of the TMS0855.
    bits = _bits(16, 16, seed=5, share=share)
    monkeypatch.setattr(rom, "read_bits", lambda *_: (
        np.where(bits, 1.0, -1.0), np.arange(16) * 10, np.arange(16) * 10, np.zeros(bits.shape), []))
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((160, 160, 3), np.uint8))
    monkeypatch.setattr("sys.argv", ["rom", str(tmp_path / "die.png"), "--rows", "16", "--cols", "16",
                                     "--out", str(tmp_path / "out")])
    rom.main()
    assert ("--invert" in capsys.readouterr().out) == warns


def _strapped_rows(seed=1):
    """Rows in fives with a narrow and a wide gap in turn, as on the TMS0855; every other five is nearly blank."""
    row = np.arange(40)
    bits = _bits(40, 32, seed=seed)
    bits[row % 10 >= 5] &= _bits(40, 32, seed=99, share=0.15)[row % 10 >= 5]
    ys = 8 + row * 10 + (row // 5 + 1) // 2 * 5 + row // 10 * 11
    return bits, _uneven_photo(bits, 8 + np.arange(32) * 10, ys)


def test_row_gap_places_the_rows():
    bits, photo = _strapped_rows()
    z, *_ = read_bits(photo, 40, 32, row_gap=(5, 5))
    assert ((z > 0) == bits).all()


def test_rows_slip_without_their_gap():
    # Falsification: the gap makes the difference; without it 230 of 1280 bits came out wrong.
    bits, photo = _strapped_rows()
    z, *_ = read_bits(photo, 40, 32)
    assert ((z > 0) != bits).mean() > 0.1


@pytest.mark.parametrize("gap", [(8, 0), (8, 9)])
def test_rejects_a_bad_row_gap(gap):
    # Adversarial: the first gap must lie within the first group.
    with pytest.raises(ValueError, match="FIRST"):
        read_bits(_photo(_bits(32, 64)), 32, 64, row_gap=gap)


def test_layout_sets_the_row_gap(tmp_path, monkeypatch):
    # The layout knows its rows' gaps, and the report says which were used.
    seen = []

    def read(image, rows, cols, column_gap=None, row_gap=None):
        seen.append(row_gap)
        return (np.where(_bits(55, 64), 1.0, -1.0), np.arange(64) * 10, np.arange(55) * 10,
                np.zeros((55, 64)), [])

    monkeypatch.setattr(rom, "read_bits", read)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((550, 640, 3), np.uint8))
    for given, used in ((None, (5, 5)), ((10, 10), (10, 10))):
        report = read_rom(tmp_path / "die.png", tmp_path, 55, 64, layout="tms0800", row_gap=given)[2]
        assert seen[-1] == used and report["row_gap"] == list(used)


def test_mcs6530_is_not_a_plain_count():
    # Falsification: reading the 16 rows of each block straight down gives other bytes.
    bits = _bits(128, 64, seed=17)
    plain = np.packbits(bits.reshape(8, 1024), axis=0, bitorder="little")[0]
    data = mcs6530_bytes(bits)
    assert (data[:512] == plain[:512]).all() and (data[512:] != plain[512:]).any()


SHAPES = {"tms1000": (64, 128), "tms1000c": (64, 128), "tms1400": (128, 256),
          "tms1700": (32, 128), "tms0980": (128, 144), "myk82": (256, 544),
          "ucom4": (128, 128), "d8041": (64, 128), "dmg": (16, 128), "msp430": (64, 128),
          "mk51": (64, 352), "hp35": (32, 80), "z8611": (130, 256),
          "mcs6530": (128, 64), "kr3600": (36, 100), "tms0800": (55, 64),
          "tmc0430": (128, 400), "tms6125": (128, 261),
          "tmc0350": (256, 516), "pic7040": (256, 128)}


@pytest.mark.parametrize("name", CHIP_LAYOUTS)
def test_chip_layout_uses_every_cell_once(name):
    reorder, width = CHIP_LAYOUTS[name]
    shape = SHAPES[name]
    cells = np.arange(shape[0] * shape[1]).reshape(shape)
    # Read each cell's number back one binary digit at a time.
    found = sum(((reorder(cells >> k & 1 > 0).astype(int)[:, None] >> np.arange(width)) & 1) << k
                for k in range(18))
    if name == "myk82":
        cells = cells[:, (np.arange(544) % 34 > 0) & (np.arange(544) % 34 < 33)]   # no guards
    if name == "z8611":
        cells = cells[2:]   # no test ROM
    if name == "tmc0430":
        cells = np.delete(cells, TMC0430_STRAPS, axis=1)
    if name == "tms6125":
        cells = np.delete(cells, TMS6125_STRAPS, axis=1)
    if name == "tmc0350":
        cells = np.delete(cells, TMC0350_STRAPS, axis=1)
    assert sorted(found.ravel()) == sorted(cells.ravel())


@pytest.mark.parametrize("name", CHIP_LAYOUTS)
def test_chip_layout_rejects_other_arrays(name):
    rows, cols = SHAPES[name]
    for shape in ((rows, cols - 1), (rows - 1, cols), (cols, rows + 1), (0, cols)):
        with pytest.raises(ValueError, match=name):
            CHIP_LAYOUTS[name][0](np.zeros(shape, bool))


def test_nine_bit_words_in_the_files(tmp_path, monkeypatch):
    bits = _bits(128, 144, seed=11)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((1280, 1440, 3), np.uint8))
    # The photo reader has its own tests; hand over a clean read here.
    read = (np.where(bits, 1.0, -1.0), np.arange(144) * 10, np.arange(128) * 10,
            np.ones(bits.shape), [])
    monkeypatch.setattr("die2rom.rom.read_bits", lambda *_: read)
    read_rom(tmp_path / "die.png", tmp_path, 128, 144, layout="tms0980")
    words = tms0980_words(bits)
    data = (tmp_path / "rom.bin").read_bytes()
    assert [data[i] << 8 | data[i + 1] for i in range(0, 4096, 2)] == words.tolist()
    assert max(data[::2]) == 1
    text = (tmp_path / "rom.v").read_text()
    assert "[10:0] addr" in text and f"11'd2047: data <= 9'h{words[2047]:03x};" in text


def test_wrong_shape_fails_before_the_read(tmp_path):
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((50, 50, 3), np.uint8))
    with pytest.raises(ValueError, match="tms1400"):
        read_rom(tmp_path / "die.png", tmp_path / "out", 64, 128, layout="tms1400")


def test_files_agree(tmp_path):
    bits = _bits(64, 128, seed=7)
    photo = cv2.copyMakeBorder(_photo(bits), 30, 10, 20, 15, cv2.BORDER_CONSTANT)
    h, w = photo.shape[:2]
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    got, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 64, 128,
                              box=(20, 30, w - 35, h - 40), layout="tms1000")
    assert (got == bits).all()
    assert (tmp_path / "out/rom.bin").read_bytes() == tms1000_bytes(bits).tobytes()
    saved = json.loads((tmp_path / "out/rom.json").read_text())
    assert saved["uncertain_count"] == len(saved["uncertain"]) == report["uncertain_count"]
    assert (tmp_path / "out/rom_overlay.png").exists()


@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")
def test_verilog_returns_the_words(tmp_path):
    words = [int(v) for v in np.random.default_rng(8).integers(0, 1 << 60, 100)]
    (tmp_path / "rom.v").write_text(verilog(words, 70, ["note"]))
    (tmp_path / "tb.v").write_text("""module tb; reg clk=0; reg [6:0] a; wire [69:0] d; integer i;
      die2rom r(clk,a,d);
      initial for (i=0;i<100;i=i+1) begin a=i; #1 clk=1; #1 clk=0; $display("%h", d); end
    endmodule""")
    subprocess.run(["iverilog", "-o", "sim", "rom.v", "tb.v"], cwd=tmp_path, check=True)
    out = subprocess.run(["vvp", "sim"], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert [int(v, 16) for v in out.stdout.split()] == words


def _lay(data, h, w, layout):
    """Write bytes onto an h x w grid the way zorrom's layout names describe, bit 0 leftmost."""
    grid = np.zeros((h, w), bool)
    cols = w // 8
    for offset, value in enumerate(data):
        for bit in range(8):
            across = offset % cols
            if layout == "cols-right":
                col, row = bit * cols + across, offset // cols
            elif layout == "cols-left":
                col, row = bit * cols + cols - 1 - across, offset // cols
            elif layout == "squeeze-lr":
                side = across if bit % 2 == 0 else 2 * cols - 1 - across
                col, row = (bit - bit % 2) * cols + side, offset // cols
            elif layout == "cols-downl":
                col, row = bit * cols + offset // h, offset % h
            else:
                col, row = bit * cols + cols - 1 - offset // h, offset % h
            grid[row, col] = value >> bit & 1
    return grid


def _on_die(grid):
    """Undo rotate 90 clockwise then flip rows, so the solver must find r-90_flipx-1."""
    return np.rot90(np.flipud(grid), 1)


def _known(data, count=4):
    return ",".join(f"{v:#04x}" for v in data[:count])


@pytest.mark.parametrize("layout", ["cols-right", "cols-left", "squeeze-lr", "cols-downl",
                                    "cols-downr"])
def test_solver_finds_the_layout(layout):
    data = np.random.default_rng(10).integers(0, 256, 32 * 64 // 8)
    found = solve_layout(_on_die(_lay(data, 32, 64, layout)), parse_known(_known(data)))
    exact = [c["layout"] for c in found if c["exact"]]
    assert exact == [f"r-90_flipx-1_invert-0_{layout}"]
    assert (found[0]["words"] == data).all() and found[0]["score"] == 1.0


def test_solver_finds_inverted_bits():
    data = np.random.default_rng(11).integers(0, 256, 32 * 64 // 8)
    found = solve_layout(~_lay(data, 32, 64, "cols-left"), parse_known(_known(data)))
    assert found[0]["layout"] == "r-0_flipx-0_invert-1_cols-left" and found[0]["exact"]


def test_solver_rejects_words_from_another_array():
    data, other = (np.random.default_rng(s).integers(0, 256, 256) for s in (12, 13))
    found = solve_layout(_lay(data, 32, 64, "cols-right"), parse_known(_known(other, 8)))
    assert not any(c["exact"] for c in found) and found[0]["score"] < 1


def test_solver_reports_every_layout_that_fits():
    # A blank array matches a zero byte under every layout that is not inverted.
    found = solve_layout(np.zeros((16, 16), bool), parse_known("0"))
    assert sum(c["exact"] for c in found) >= 2


def test_cols_down_when_height_is_not_a_word_multiple():
    # zorrom skips these layouts unless the height is a multiple of 8; only the width matters.
    data = np.random.default_rng(14).integers(0, 256, 12 * 64 // 8)
    found = solve_layout(_lay(data, 12, 64, "cols-downr"), parse_known(_known(data)))
    assert found[0]["layout"] == "r-0_flipx-0_invert-0_cols-downr" and found[0]["exact"]


def test_solver_rejects_bad_input():
    with pytest.raises(ValueError, match="multiple of 8"):
        solve_layout(np.zeros((7, 13), bool), parse_known("0"))
    with pytest.raises(ValueError, match="past the end"):
        solve_layout(np.zeros((16, 16), bool), parse_known("0x20:1"))
    with pytest.raises(ValueError):
        solve_layout(np.zeros((16, 16), bool), {})


def test_parse_known():
    assert parse_known("0x31,0xfe,0x10:0x80:0x80, 2") == {
        0: (0x31, 0xff), 1: (0xfe, 0xff), 16: (0x80, 0x80), 17: (2, 0xff)}
    for bad in ("", "0x100", "1:2:3:4", "0:1:0", "0:1,0:2", "x", "-1:2", "0:1:0x100"):
        with pytest.raises(ValueError):
            parse_known(bad)


def test_read_rom_solves_the_layout(tmp_path):
    data = np.random.default_rng(15).integers(0, 256, 64 * 32 // 8)
    bits = _on_die(_lay(data, 64, 32, "squeeze-lr"))
    cv2.imwrite(str(tmp_path / "die.png"), _photo(bits))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 32, 64, layout="solve",
                              known=_known(data))
    # The reader takes marks to be the minority, so half-full data may read inverted.
    flipped = not (got == bits).all()
    assert (got == bits ^ flipped).all()
    assert report["solved_layout"] == f"r-90_flipx-1_invert-{int(flipped)}_squeeze-lr"
    assert report["exact_matches"] == 1
    assert (tmp_path / "out/rom.bin").read_bytes() == data.astype(np.uint8).tobytes()
    saved = json.loads((tmp_path / "out/rom.json").read_text())
    assert saved["candidates"][0]["layout"] == report["solved_layout"]
    with pytest.raises(ValueError, match="--known"):
        read_rom(tmp_path / "die.png", tmp_path / "out", 32, 64, layout="solve")


def _pair_photo(bits, pitch=11, gaps=(), tilt=0.0, seam=(0, 0), noise=6, seed=1):
    """Draw contacts that each reach a wire above and below; a mark is a bridge to it."""
    rows, cols = bits.shape
    xs = 12 + np.arange(cols) * pitch + sum((np.arange(cols) >= g) * 9 for g in gaps)
    ys = 16 + np.arange(rows // 2 + 1) * 20
    image = np.full((ys[-1] + 16, xs[-1] + 12, 3), (70, 190, 240), float)
    for y in ys[:-1]:
        image[y + 9:y + 12] = (40, 110, 180)
    for r, c in np.argwhere(bits):
        y = ys[r // 2] + 3 if r % 2 == 0 else ys[r // 2 + 1] - 9
        image[y:y + 7, xs[c] - 2:xs[c] + 3] = (50, 130, 200)
    for y in ys:
        for x in xs:
            cv2.circle(image, (int(x), int(y)), 3, (20, 60, 120), -1)
    h, w = image.shape[:2]
    # The right half is another photo, stitched a little out of place.
    image[:, w // 2:] = np.roll(image, seam, (1, 0))[:, w // 2:]
    turn = cv2.getRotationMatrix2D((w / 2, h / 2), tilt, 1)
    image = cv2.warpAffine(image, turn, (w, h), borderMode=cv2.BORDER_REPLICATE)
    image += np.random.default_rng(seed).normal(0, noise, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 1), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("change", [{}, {"gaps": (8, 16, 40)}, {"tilt": 0.4}, {"seam": (0, 4)},
                                    {"pitch": 18}])
def test_pairs_reads_shared_contacts(change):
    bits = _bits(64, 64, seed=21, share=0.3)
    z, xs, ys, _, missed = read_pairs(_pair_photo(bits, **change), 64, 64)
    # A column of contacts cut by the seam cannot be read reliably.
    assert ((z > 0) != bits).mean() <= (0.01 if "seam" in change else 0) and missed == []
    assert xs.shape == ys.shape == bits.shape


def test_pairs_does_not_read_plain_contacts():
    # Contacts without a single bridge hold no bits, so nothing may be read as sure.
    photo = _pair_photo(np.zeros((64, 64), bool))
    try:
        z, _, _, oddness, _ = read_pairs(photo, 64, 64)
    except ValueError:
        return
    assert ((np.abs(z) < UNSURE) | (oddness > ODD)).mean() > 0.05      # the tool warns


def test_pairs_warns_when_contacts_are_left_out():
    photo = _pair_photo(_bits(64, 64, seed=22, share=0.3))
    assert set(read_pairs(photo, 60, 64)[-1]) & {"top", "bottom"}
    assert set(read_pairs(photo, 64, 62)[-1]) & {"left", "right"}


def test_pairs_ignores_a_wire_past_the_array():
    photo = _pair_photo(_bits(64, 64, seed=24, share=0.3))
    photo = cv2.copyMakeBorder(photo, 0, 20, 0, 0, cv2.BORDER_REPLICATE)
    photo[673:679] = (20, 60, 120)      # one contact pitch below the last row
    assert read_pairs(photo, 64, 64)[-1] == []


def test_pairs_rejects_bad_input(tmp_path):
    flat = np.full((400, 400, 3), 90, np.uint8)
    for rows, cols in ((63, 64), (2, 64), (64, 3), (64, 200), (32, 32)):
        with pytest.raises(ValueError):
            read_pairs(flat, rows, cols)
    cv2.imwrite(str(tmp_path / "die.png"), flat)
    with pytest.raises(ValueError, match="--pairs"):
        read_rom(tmp_path / "die.png", tmp_path, 256, 544, layout="myk82")
    with pytest.raises(ValueError, match="--column-gap"):
        read_rom(tmp_path / "die.png", tmp_path, 32, 32, pairs=True, column_gap=(16, 8))


def test_pairs_files_agree(tmp_path, monkeypatch):
    bits = _bits(256, 544, seed=23)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((520, 1100, 3), np.uint8))
    xs, ys = np.meshgrid(np.arange(544) * 2.0, np.arange(256) * 2.0)
    read = (np.where(bits, 1.0, -1.0), xs, ys, np.ones(bits.shape), [])
    monkeypatch.setattr("die2rom.rom.read_pairs", lambda *_: read)
    *_, report = read_rom(tmp_path / "die.png", tmp_path, 256, 544, layout="myk82", pairs=True)
    words = myk82_words(bits)
    assert (tmp_path / "rom.bin").read_bytes() == b"".join(int(w).to_bytes(4, "big") for w in words)
    assert f"12'd4095: data <= 32'h{words[4095]:08x};" in (tmp_path / "rom.v").read_text()
    assert len(report["column_x"]) == 544 and len(report["row_y"]) == 256
    assert "myk82" in PAIR_LAYOUTS and (tmp_path / "rom_overlay.png").exists()


def _side_photo(bits, plain=(), noise=6, seed=1):
    """Draw a contact on a bright line where either neighbor is a mark, with a dark gap toward each mark."""
    rows, cols = bits.shape
    image = np.full((rows * 16 + 16, cols * 14 + 16, 3), (150, 150, 130), float)
    for r in range(rows):
        y = 16 + 16 * r
        image[y - 2:y + 3] = (225, 235, 235)
        for c in range(0, cols, 2):
            x = 22 + 14 * c
            if not bits[r, c:c + 2].any() and (r, c) not in plain:
                continue
            for k, side in ((0, -1), (1, 1)):
                if bits[r, c + k]:
                    near, far = sorted((x + side * 4, x + side * 10))
                    image[y - 7:y - 2, near:far] = image[y + 3:y + 8, near:far] = (60, 60, 50)
            cv2.circle(image, (x, y), 4, (60, 70, 160), -1)
    image += np.random.default_rng(seed).normal(0, noise, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 1), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("share", [0.15, 0.3, 0.4])
def test_sides_reads_shared_contacts(share):
    # Measured on the NEC V20 microcode: 3 of 29,928 bits wrong, all 3 listed as uncertain.
    bits = _bits(48, 64, seed=31, share=share)
    z, xs, ys, _, _ = read_sides(_side_photo(bits), 48, 64)
    assert ((z > 0) == bits).all()
    assert len(xs) == 64 and len(ys) == 48 and (np.diff(xs) > 0).all()


def test_sides_does_not_read_plain_contacts():
    # Falsification: contacts without a gap on either side hold no bits, so nothing may pass as sure.
    marks = _bits(48, 32, seed=32, share=0.4)
    photo = _side_photo(np.zeros((48, 64), bool), {(int(r), 2 * int(c)) for r, c in np.argwhere(marks)})
    try:
        z, _, _, oddness, _ = read_sides(photo, 48, 64)
    except ValueError:
        return
    assert ((np.abs(z) < UNSURE) | (oddness > ODD)).mean() > 0.05


def test_sides_lone_plain_contacts_keep_marks():
    # Adversarial: a few contacts that serve nothing must not turn all marks into blanks.
    bits = _bits(48, 64, seed=33, share=0.3)
    bits[5, 10:12] = bits[20, 30:32] = bits[33, 50:52] = False
    z, *_ = read_sides(_side_photo(bits, {(5, 10), (20, 30), (33, 50)}), 48, 64)
    assert ((z > 0) == bits).all()


@pytest.mark.parametrize("share", [0.5, 0.6])
def test_sides_refuses_a_slipped_grid(share):
    # Adversarial: so many marks that the grid settles between the contacts; that once passed as sure.
    bits = _bits(48, 64, seed=31, share=share)
    with pytest.raises(ValueError, match="serve"):
        read_sides(_side_photo(bits), 48, 64)


def test_sides_rejects_bad_input(tmp_path):
    flat = np.full((400, 400, 3), 90, np.uint8)
    for rows, cols in ((3, 64), (32, 63), (32, 6), (32, 32)):
        with pytest.raises(ValueError):
            read_sides(flat, rows, cols)
    cv2.imwrite(str(tmp_path / "die.png"), flat)
    with pytest.raises(ValueError, match="--sides"):
        read_rom(tmp_path / "die.png", tmp_path, 32, 32, pairs=True, sides=True)


def test_sides_reads_two_banks(tmp_path):
    left, right = (_bits(48, 64, seed=s, share=0.3) for s in (34, 35))
    photos = [_side_photo(bits, seed=s) for s, bits in enumerate((left, right))]
    h, w = photos[0].shape[:2]
    cv2.imwrite(str(tmp_path / "die.png"), np.hstack([photos[0], np.full((h, 60, 3), 90, np.uint8), photos[1]]))
    bits, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 48, 64, sides=True,
                               box=[(0, 0, w, h), (w + 60, 0, w, h)])
    assert (bits == np.hstack([left, right])).all() and report["sides"]


def _bank_photo(grid, space=120, **options):
    """Draw banks of bits apart from each other; returns the photo and one box per bank."""
    photos = [[_photo(bits, margin=4, seed=10 * r + c, **options) for c, bits in enumerate(line)]
              for r, line in enumerate(grid)]
    h, w = photos[0][0].shape[:2]
    image = np.full((len(grid) * (h + space), len(grid[0]) * (w + space), 3), (60, 120, 150), np.uint8)
    boxes = []
    for r, line in enumerate(photos):
        for c, photo in enumerate(line):
            y, x = r * (h + space) + 20, c * (w + space) + 30
            image[y:y + h, x:x + w] = photo
            boxes.append([x, y, w, h])
    return image, boxes


def _read_banks(tmp_path, image, boxes, rows=16, cols=32, **options):
    cv2.imwrite(str(tmp_path / "die.png"), image)
    return read_rom(tmp_path / "die.png", tmp_path / "out", rows, cols, boxes, **options)


def test_joins_banks_as_they_lie_on_the_die(tmp_path):
    grid = [[_bits(16, 32, seed=10 * r + c) for c in range(3)] for r in range(2)]
    image, boxes = _bank_photo(grid)
    # The order in which the boxes are given does not matter.
    bits, _, report = _read_banks(tmp_path, image, [boxes[i] for i in (4, 0, 5, 2, 1, 3)])
    assert (bits == np.block(grid)).all()
    assert (report["rows"], report["cols"], report["banks"]) == (32, 96, [2, 3])
    assert report["boxes_xywh"] == boxes and len(report["bank_quality"]) == 6
    assert len(report["column_x"]) == 96 and np.all(np.diff(report["column_x"]) > 0)
    assert boxes[4][0] < report["column_x"][32] < boxes[4][0] + 20


def test_a_bank_full_of_marks_keeps_its_polarity(tmp_path):
    # Read alone, the rarer kind is the mark, so the second bank would come out inverted.
    grid = [[_bits(16, 32, seed=1, share=0.3)], [_bits(16, 32, seed=2, share=0.75)], [_bits(16, 32, seed=3, share=0.3)]]
    image, boxes = _bank_photo(grid)
    x, y, w, h = boxes[1]
    alone, *_ = read_bits(image[y:y + h, x:x + w], 16, 32)
    assert ((alone > 0) != grid[1][0]).all()
    bits, *_ = _read_banks(tmp_path, image, boxes)
    assert (bits == np.block(grid)).all()


def test_mirrored_and_recoloured_banks_agree(tmp_path):
    grid = [[_bits(16, 32, seed=4, share=0.3), _bits(16, 32, seed=5, share=0.65)]]
    image, boxes = _bank_photo(grid)
    x, y, w, h = boxes[1]
    image[y:y + h, x:x + w] = np.clip(image[y:y + h, x:x + w][::-1, ::-1] * 0.8 + 30, 0, 255)
    bits, *_ = _read_banks(tmp_path, image, boxes)
    assert (bits == np.hstack([grid[0][0], grid[0][1][::-1, ::-1]])).all()


def test_one_box_reads_as_before(tmp_path):
    bits = _bits(16, 32, seed=6)
    image, boxes = _bank_photo([[bits]])
    *_, one = _read_banks(tmp_path, image, boxes[0])
    *_, listed = _read_banks(tmp_path, image, boxes)
    assert one == listed and one["banks"] == [1, 1] and one["box_xywh"] == boxes[0]


@pytest.mark.parametrize("change, message", [
    (lambda b: b[:3], "same number"), (lambda b: b[:3] + [b[0]], "overlap"),
    (lambda b: [[-5, *b[0][1:]], b[1]], "inside"),
    (lambda b: [b[0], [b[1][0] - 60, b[1][1] + 260, *b[1][2:]]], "line up")])
def test_banks_must_form_a_grid(tmp_path, change, message):
    grid = [[_bits(16, 32, seed=c) for c in range(2)] for _ in range(2)]
    image, boxes = _bank_photo(grid)
    with pytest.raises(ValueError, match=message):
        _read_banks(tmp_path, image, change(boxes))


def test_names_the_bank_that_cannot_be_read(tmp_path):
    grid = [[_bits(16, 32, seed=1), _bits(16, 32, seed=2)]]
    image, boxes = _bank_photo(grid)
    x, y, w, h = boxes[1]
    image[y:y + h, x:x + w] = 90
    with pytest.raises(ValueError, match="bank 2"):
        _read_banks(tmp_path, image, boxes)


def test_banks_fit_a_chip_layout(tmp_path):
    bits = _bits(64, 128, seed=8)
    image, boxes = _bank_photo([[bits[:, :64], bits[:, 64:]]])
    _read_banks(tmp_path, image, boxes, 64, 64, layout="tms1000")
    assert (tmp_path / "out" / "rom.bin").read_bytes() == tms1000_bytes(bits).tobytes()


def _film_banks(grid, pitch=16, space=60, noise=30, outline=0.7):
    """Banks under an uneven film: the colors in and around marks drift, only their outline stays."""
    rows, cols = grid[0][0].shape
    h, w = rows * pitch + 8, cols * pitch + 8
    image = np.full((len(grid) * (h + space), len(grid[0]) * (w + space), 3), 120, np.uint8)
    y, x = np.mgrid[:h, :w]
    boxes = []
    for i, bits in enumerate(bits for line in grid for bits in line):
        rng = np.random.default_rng(i)

        def film(rng=rng):
            return np.dstack([130 + 60 * np.sin(rng.uniform(-1, 1) * x / 40 + rng.uniform(-1, 1) * y / 40
                                                + rng.uniform(0, 6)) for _ in range(3)])
        around, inside = film(), film()
        for r, c in np.argwhere(bits):
            area = np.s_[r * pitch + 7:r * pitch + 17, c * pitch + 7:c * pitch + 17]
            around[area] *= outline
            core = np.s_[area[0].start + 2:area[0].stop - 2, area[1].start + 2:area[1].stop - 2]
            around[core] = inside[core]
        photo = np.clip(cv2.GaussianBlur(around + rng.normal(0, noise, around.shape), (0, 0), 0.8), 0, 255)
        top, left = i // len(grid[0]) * (h + space) + 10, i % len(grid[0]) * (w + space) + 10
        image[top:top + h, left:left + w] = photo
        boxes.append([left, top, w, h])
    return image, boxes


def test_banks_under_thin_film_help_each_other(tmp_path):
    grid = [[_bits(8, 24, seed=10 * r + c, share=0.35) for c in range(2)] for r in range(3)]
    image, boxes = _film_banks(grid)
    alone = [read_bits(image[y:y + h, x:x + w], 8, 24)[0] > 0 for x, y, w, h in boxes]
    alone = np.block([alone[i:i + 2] for i in range(0, 6, 2)])
    assert (alone != np.block(grid)).sum() > 30         # 41 wrong; more than 50 without local contrast
    bits, _, report = _read_banks(tmp_path, image, boxes, 8, 24)
    assert (bits != np.block(grid)).sum() <= 2 and report["banks_alike"] >= ALIKE


def test_banks_without_marks_are_doubted(tmp_path):
    image, boxes = _bank_photo([[np.zeros((8, 24), bool) for _ in range(2)] for _ in range(3)], noise=25)
    try:
        *_, report = _read_banks(tmp_path, image, boxes, 8, 24)
    except ValueError:
        return
    assert report["banks_alike"] < ALIKE or report["quality"] < POOR


def _fading_photo(bits, faintest, noise, seed=1, pitch=14):
    """Pads whose contrast falls from left to right, as under thinning glass or poor focus."""
    rows, cols = bits.shape
    image = np.full((rows * pitch, cols * pitch), 110.0)
    for r, c in np.argwhere(bits):
        x, y = int(c) * pitch + 3, int(r) * pitch + 3
        level = 110 + 90 * float(np.linspace(1, faintest, cols)[c])
        cv2.rectangle(image, (x, y), (x + 7, y + 7), level, -1)
    image += np.random.default_rng(seed).normal(0, noise, image.shape)
    image = np.clip(cv2.GaussianBlur(image, (0, 0), 0.8), 0, 255).astype(np.uint8)
    return np.dstack([image] * 3)


@pytest.mark.parametrize("faintest, noise", [(0.3, 3), (0.15, 1), (0.15, 6)])
def test_reads_marks_that_fade_across_the_photo(faintest, noise):
    # Without local contrast 538, 550 and 129 of these 1152 bits were wrong.
    bits = _bits(24, 48, seed=3)
    z = read_bits(_fading_photo(bits, faintest, noise), 24, 48)[0]
    assert ((z > 0) == bits).all()


def test_local_contrast_ignores_light_but_not_shape():
    # Falsification: brightness and contrast of the photo change nothing, inverting it flips the sign.
    marks = _fading_photo(_bits(12, 12, seed=5), 1, 0)
    plain = _local_contrast(marks, 14)
    dimmed = _local_contrast((marks * 0.5 + 60).astype(np.uint8), 14)
    assert np.corrcoef(plain.ravel(), dimmed.ravel())[0, 1] > 0.98
    assert np.corrcoef(plain.ravel(), _local_contrast(255 - marks, 14).ravel())[0, 1] < -0.98


def test_local_contrast_does_not_turn_noise_into_marks():
    # Adversarial: grain on an empty photo stays far weaker than a faint pad under the same grain.
    empty = _fading_photo(np.zeros((12, 12), bool), 1, 3)
    faint = _fading_photo(np.ones((12, 12), bool), 0.3, 3)
    assert np.abs(_local_contrast(empty, 14)).max() < 1
    assert _local_contrast(faint, 14)[:, -14:].max() > 1
    assert not _local_contrast(np.full((50, 50, 3), 90, np.uint8), 14).any()


def test_keeps_the_plain_read_unless_local_contrast_is_clearly_better():
    # Adversarial: here local contrast alone settles half a cell off, with 508 bits wrong,
    # at a quality just below that of the right read.
    bits = _bits(32, 48, seed=12, share=0.2)
    bits[::2] ^= True
    photo = _uneven_photo(bits, 7 + np.arange(48) * 12, 7 + np.arange(32) * 14)
    stack = _features(photo, 12)
    plain = _find_grid(stack, 32, 48, 12)[0]
    local = _find_grid(np.dstack([_local_contrast(photo, 12), stack]), 32, 48, 12)[0]
    assert local < plain + LOCAL_GAIN


def _strap_photo(gap_row):
    """32 rows of bits with a strap after 16, and one more row of marks past the bottom.

    The first row below the strap lies in the wide gap (MP2139), or the strap has the gap alone.
    """
    marks = _bits(34, 48, seed=15)
    marks[16] = False
    marks[16, ::16] = True                         # the strap's own few contacts
    rows = np.arange(34)
    ys = 8 + rows * 14 + (rows >= 16) * 2 + (rows >= 17) * gap_row
    return _uneven_photo(marks, 7 + np.arange(48) * 12, ys), np.delete(marks, 16, axis=0)[:32]


@pytest.mark.parametrize("gap_row", [2, 5])
def test_regression_row_hidden_beside_strap(gap_row):
    # The last 16 rows were read one row too low: the extra row at the bottom took the place.
    photo, bits = _strap_photo(gap_row)
    z, *_ = read_bits(photo, 32, 48)
    assert ((z > 0) == bits).all()


@pytest.mark.parametrize("layout", ["tms1000", "tms1000c"])
def test_regression_layout_sets_the_column_gap(tmp_path, layout):
    # Monkey See: half the columns are blank, so the marks do not show where the ground lines are.
    bits = _bits(64, 128, seed=9)
    bits[:, np.arange(128) % 16 >= 8] = False
    bits[::3, 8::16] = True
    path = tmp_path / "rom.png"
    cv2.imwrite(str(path), _photo(bits))
    read, _, report = read_rom(path, tmp_path / "out", 64, 128, layout=layout)
    assert (read == bits).all() and report["column_gap"] == [16, 8]


def test_full_strap_is_never_a_silent_slip():
    # Adversarial: a strap as full of contacts as the rows, a pitch from its neighbor, looks like a row.
    marks = _bits(33, 48, seed=16)
    ys = 8 + np.arange(33) * 14 + (np.arange(33) >= 17) * 10
    z, _, found_y, _, missed = read_bits(_uneven_photo(marks, 7 + np.arange(48) * 12, ys), 32, 48)
    kept = np.delete(marks, 16, axis=0)
    assert ((z > 0) == kept).all() or missed


def test_layout_gap_is_not_used_where_marks_show_it(tmp_path):
    # Falsification: with marks in every column the photo decides, whatever the layout says.
    bits = _bits(64, 128, seed=17)
    cv2.imwrite(str(tmp_path / "rom.png"), _photo(bits, group=32))
    read, _, report = read_rom(tmp_path / "rom.png", tmp_path / "out", 64, 128, layout="tms1000")
    assert (read == bits).all() and report["column_gap"] is None


def _marked_patches(shape=(64, 128), seed=1):
    """Noisy patches in which marks are brighter in the middle."""
    rng = np.random.default_rng(seed)
    bits = _bits(*shape, seed=seed)
    raw = rng.normal(0, 0.5, (bits.size, N, N, 1))
    raw[bits.ravel(), 2:7, 2:7] += 2
    return bits, raw


def test_relearning_fixes_unsure_cells():
    bits, raw = _marked_patches()
    first = np.where(bits, 1.0, -1.0)
    slips = np.random.default_rng(2).random(bits.shape) < 0.008
    first[slips] *= -0.2
    z = _relearn(raw, first)
    assert slips.sum() >= 15 and ((z > 0) != bits).sum() <= 2
    # A cell that changed sides stays marked as uncertain.
    assert (np.abs(z[(z > 0) != (first > 0)]) < UNSURE).all()


def test_relearning_does_not_invent_marks():
    # Patches of pure noise say nothing about the first read, which has to stand.
    raw = np.random.default_rng(3).normal(0, 1, (64 * 128, N, N, 1))
    first = np.where(_bits(64, 128, seed=4), 1.0, -1.0)
    assert (_relearn(raw, first) == first).all()


def test_relearning_never_hides_doubt():
    # Dirt that looks like a clear mark: whatever is read there, the doubt has to stay.
    bits, raw = _marked_patches(seed=5)
    first = np.where(bits, 1.0, -1.0)
    dirty = np.zeros(bits.shape, bool)
    dirty[10:12, 20:26] = True
    raw[dirty.ravel(), 2:7, 2:7] = 2
    first[dirty] = 0.1
    z = _relearn(raw, first)
    assert (np.abs(z[dirty]) < UNSURE).all()
    changed = ((z > 0) != (first > 0)).mean()
    assert changed <= RELEARN_LIMIT


def test_small_arrays_are_relearned():
    # Measured on 2048-cell windows of 6 photos with known contents: 35 wrong bits became 23, unlisted ones 14 became 7.
    bits, raw = _marked_patches((32, 80))
    first = np.where(bits, 1.0, -1.0)
    slips = np.random.default_rng(2).random(bits.shape) < 0.008
    first[slips] *= -0.2
    z = _relearn(raw, first)
    assert slips.sum() >= 10 and ((z > 0) != bits).sum() <= 2
    assert (np.abs(z[(z > 0) != (first > 0)]) < UNSURE).all()


def test_small_noise_teaches_nothing():
    # Falsification: patches of pure noise say nothing about the first read.
    raw = np.random.default_rng(3).normal(0, 1, (32 * 80, N, N, 1))
    first = np.where(_bits(32, 80, seed=4), 1.0, -1.0)
    assert (_relearn(raw, first) == first).all()


def test_small_dirt_stays_doubted():
    # Adversarial: dirt that looks like clear marks must not become sure or spoil clean cells.
    bits, raw = _marked_patches((32, 80), seed=5)
    first = np.where(bits, 1.0, -1.0)
    dirty = np.zeros(bits.shape, bool)
    dirty[10:12, 20:26] = True
    raw[dirty.ravel(), 2:7, 2:7] = 2
    first[dirty] = 0.1
    z = _relearn(raw, first)
    assert (np.abs(z[dirty]) < UNSURE).all()
    assert ((z > 0) == bits)[~dirty].all()


def test_relearning_leaves_tiny_arrays_alone():
    bits, raw = _marked_patches((16, 16))
    first = np.where(bits, 0.9, -0.8)
    assert (_relearn(raw, first) == first).all()


def _outlined_patches(shape=(64, 128), seed=6):
    """Noisy patches in which marks have a bright middle and a dark outline, on striped wiring."""
    rng = np.random.default_rng(seed)
    bits = _bits(*shape, seed=seed)
    raw = rng.normal(0, 0.3, (bits.size, N, N, 2))
    raw[:, :, ::4] += 0.5
    raw[bits.ravel()] -= 3
    raw[bits.ravel(), 2:-2, 2:-2] += 6
    return bits, raw


def test_regression_dirty_marks_read_as_blank():
    bits, raw = _outlined_patches()
    first = np.where(bits, 1.0, -1.0)
    dirty = bits & (np.random.default_rng(7).random(bits.shape) < 0.02)
    # Dirt darkens the middle; the outline still shows.
    raw[dirty.ravel(), 3:-3, 3:-3] = -9
    first[dirty] = -0.9
    z = _outvote_dirt(raw, first)
    assert dirty.sum() >= 30 and (z > 0)[dirty].mean() > 0.9
    assert (np.abs(z[dirty]) < UNSURE).all()
    assert (z == first)[~dirty].all()


def test_dirt_on_blanks_does_not_make_marks():
    # Adversarial: the same spot of dirt, a dark blot over all, or half a mark, each on blanks.
    bits, raw = _outlined_patches(seed=8)
    first = np.where(bits, 1.0, -1.0)
    spots = np.flatnonzero(~bits)[::60]
    raw[spots[0::3], 3:-3, 3:-3] = -9
    raw[spots[1::3]] = -9
    raw[spots[2::3], :, N // 2 + 1:] = raw[np.flatnonzero(bits)[0], :, N // 2 + 1:]
    assert ((_outvote_dirt(raw, first) > 0) == bits).all()


def test_dirt_vote_allows_for_shade():
    # In a shaded corner every blank leans to the marks; only a real dirty mark may turn.
    bits, raw = _outlined_patches(seed=12)
    first = np.where(bits, 1.0, -1.0)
    down, right = np.indices(bits.shape)
    shade = np.exp(-(down ** 2 + right ** 2) / 200)
    mark, blank = (raw[bits.ravel() == kind].mean(axis=0) for kind in (True, False))
    raw += (0.7 * shade * ~bits).ravel()[:, None, None, None] * (mark - blank)
    dirty = np.zeros(bits.shape, bool)
    dirty[tuple(np.argwhere(bits & (shade > 0.5))[20])] = True
    raw[dirty.ravel(), 3:-3, 3:-3] = -9
    first[dirty] = -0.9
    assert ((_outvote_dirt(raw, first) > 0) == bits).all()


def test_dirt_vote_needs_marks_that_look_different():
    # Falsification: patches of pure noise, or an array without marks, change nothing.
    raw = np.random.default_rng(9).normal(0, 1, (32 * 64, N, N, 2))
    for first in (np.where(_bits(32, 64, seed=9), 1.0, -1.0), np.full((32, 64), -1.0)):
        assert ((_outvote_dirt(raw, first) > 0) == (first > 0)).all()


def test_reads_marks_with_a_dirty_middle():
    bits = _bits(64, 128, seed=10)
    xs, ys = 10 + np.arange(128) * 14, 10 + np.arange(64) * 16
    photo = _uneven_photo(bits, xs, ys)
    dirty = bits & (np.random.default_rng(11).random(bits.shape) < 0.01)
    for r, c in np.argwhere(dirty):
        cv2.circle(photo, (int(xs[c]), int(ys[r])), 3, (15, 25, 30), -1)
    z, *_ = read_bits(photo, 64, 128)
    assert dirty.sum() >= 15 and ((z > 0) == bits).all()


def _outlined_array():
    bits = _bits(32, 64, seed=20)
    xs, ys = 10 + np.arange(64) * 14, 10 + np.arange(32) * 16
    return bits, _uneven_photo(bits, xs, ys), xs.astype(float), ys.astype(float)


def test_outlines_add_hidden_marks():
    bits, photo, xs, ys = _outlined_array()
    first = np.where(bits, 1.0, -1.0)
    hidden = bits & (np.random.default_rng(21).random(bits.shape) < 0.02)
    first[hidden] = -0.2
    z = _add_outlines(photo, xs, ys, first)
    assert hidden.sum() >= 5 and ((z > 0) == bits).all()
    assert (np.abs(z[hidden]) < UNSURE).all() and (z == first)[~hidden].all()


def test_outlines_leave_sure_blanks_alone():
    # Falsification: a blank that was read clearly stays one, whatever its outline.
    bits, photo, xs, ys = _outlined_array()
    first = np.where(bits, 1.0, -1.0)
    first[tuple(np.argwhere(bits)[5])] = -1
    assert (_add_outlines(photo, xs, ys, first) == first).all()


def test_outlines_that_disagree_add_nothing():
    # Adversarial: outlines that show something else than the marks must not add any.
    _, photo, xs, ys = _outlined_array()
    other = np.where(_bits(32, 64, seed=22), 1.0, -0.2)
    assert (_add_outlines(photo, xs, ys, other) == other).all()


def _dump(bits, layout):
    data = _to_file(bits, layout)
    return f"{zlib.crc32(data):08x}", hashlib.sha1(data).hexdigest()


@pytest.mark.parametrize("layout", ["raw", *CHIP_LAYOUTS])
def test_file_cells_undo_the_layout(layout):
    shape = SHAPES.get(layout, (10, 13))
    bits = _bits(*shape, seed=20)
    cells = _file_cells(shape, layout)
    data = np.frombuffer(_to_file(bits, layout), np.uint8)
    stored = np.unpackbits(data[:, None], axis=1, bitorder="little").ravel() > 0
    # Padding is never set and never offered for repair.
    assert not stored[cells < 0].any()
    assert (stored[cells >= 0] == bits.ravel()[cells[cells >= 0]]).all()


def test_dump_repairs_misread_bits(tmp_path, monkeypatch):
    bits = _bits(64, 128, seed=21)
    z = np.where(bits, 1.0, -1.0)
    wrong = [(3, 5), (20, 100), (63, 127)]
    for r, c in wrong:
        z[r, c] *= -0.2
    read = (z, np.arange(128) * 10, np.arange(64) * 10, np.ones(bits.shape), [])
    monkeypatch.setattr("die2rom.rom.read_bits", lambda *_: read)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((640, 1280, 3), np.uint8))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, 64, 128, layout="tms1000",
                              dump=_dump(bits, "tms1000"))
    assert (got == bits).all() and report["matches_dump"]
    assert [(f["row"], f["col"]) for f in report["repaired"]] == wrong
    assert all(f["read"] != f["now"] for f in report["repaired"])
    assert (tmp_path / "rom.bin").read_bytes() == tms1000_bytes(bits).tobytes()

    # Falsification: another chip's checksums must leave the read alone and say so.
    other = _dump(_bits(64, 128, seed=22), "tms1000")
    monkeypatch.setattr("die2rom.repair.ONE_MORE", (20,))   # the full search takes half a minute
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, 64, 128, layout="tms1000", dump=other)
    assert (got == (z > 0)).all() and not report["matches_dump"] and not report["repaired"]
    assert "Not verified" in (tmp_path / "rom.v").read_text()


def test_repair_starts_at_the_doubtful_cells():
    # Adversarial: six errors can only be found together if the doubt puts them first.
    bits = _bits(128, 144, seed=23)
    spoiled, doubt = bits.copy(), np.zeros(bits.shape)
    wrong = [(0, 0), (5, 143), (60, 70), (61, 70), (100, 3), (127, 143)]
    for r, c in wrong:
        spoiled[r, c] ^= True
        doubt[r, c] = 2
    dump = parse_dump(*_dump(bits, "tms0980"))
    assert repair_bits(spoiled, doubt, "tms0980", dump) == wrong


def test_repair_tries_every_measure_of_doubt():
    # Twelve errors that the first measure thinks sure, but the second does not.
    bits = _bits(128, 144, seed=24)
    spoiled, odd = bits.copy(), np.zeros(bits.shape)
    wrong = [(r * 9 + 2, r * 11 + 5) for r in range(12)]
    for r, c in wrong:
        spoiled[r, c] ^= True
        odd[r, c] = 1
    dump = parse_dump(*_dump(bits, "tms0980"))
    assert repair_bits(spoiled, np.zeros(bits.shape), "tms0980", dump, (np.zeros(bits.shape), odd)) == wrong


@pytest.mark.parametrize("axis", ["rows", "cols"])
def test_parity_repairs_the_read(tmp_path, monkeypatch, axis):
    bits = _bits(72, 128, seed=24)
    bits[-8:] ^= bits.reshape(9, 8, 128).sum(axis=0) % 2 == 0
    if axis == "cols":
        bits = bits.T
    z = np.where(bits, 1.0, -1.0)
    wrong = [(3, 5), (20, 70), (63, 71)]
    for r, c in wrong:
        z[r, c] *= -0.2
    rows, cols = bits.shape
    read = (z, np.arange(cols) * 10, np.arange(rows) * 10, np.ones(bits.shape), [])
    monkeypatch.setattr("die2rom.rom.read_bits", lambda *_: read)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((rows * 10, cols * 10, 3), np.uint8))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, rows, cols, parity=("odd", "9", axis))
    assert (got == bits).all() and report["parity_failed"] == 0 and report["parity_words"] == 1024
    assert [(f["row"], f["col"]) for f in report["parity_repaired"]] == wrong
    assert (tmp_path / "rom.bin").read_bytes() == np.packbits(bits, axis=1).tobytes()


@pytest.mark.parametrize("parity", [("none", "9", "rows"), ("odd", "x", "rows"), ("odd", "9", "words"),
                                    ("odd", "1", "rows"), ("odd", "9", "cols")])
def test_bad_parity_fails(parity):
    with pytest.raises(ValueError, match="--parity"):
        parse_parity(*parity, (72, 128))


@pytest.mark.parametrize("dump", [("123", "0" * 40), ("0" * 8, "0" * 39), ("0" * 8, "g" * 40)])
def test_bad_checksums_fail(dump):
    with pytest.raises(ValueError, match="--dump"):
        parse_dump(*dump)


def test_code_check_tells_the_order():
    # A page of load page and branch in turn, in the order the counter runs.
    steps = [0]
    while len(steps) < 64:
        at = steps[-1]
        new = 1 if at == 0x1F else 0 if at == 0x3F else 1 - ((at >> 5 ^ at >> 4) & 1)
        steps.append((at << 1 | new) & 63)
    assert len(set(steps)) == 64
    page = np.zeros(64, np.uint8)
    page[steps[::2]], page[steps[1::2]] = 0x15, 0x80
    assert code_check(np.tile(page, 16)) == (512, 1.0)
    # Falsification: the same bytes counted straight up are not followed by a branch as often.
    assert code_check(np.tile(page[np.argsort(steps)], 16))[1] < 0.9
    # Adversarial: an empty ROM has nothing to count.
    assert code_check(np.zeros(1024, np.uint8)) == (0, None)


def _tilted(bits, degrees):
    """A photo turned about its middle, and where the corners of the array went."""
    photo = _photo(bits)
    h, w = photo.shape[:2]
    pad = 80
    photo = cv2.copyMakeBorder(photo, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    turn = cv2.getRotationMatrix2D((w / 2 + pad, h / 2 + pad), degrees, 1)
    corners = np.array([[(pad, pad), (pad + w, pad), (pad + w, pad + h), (pad, pad + h)]], float)
    return (cv2.warpAffine(photo, turn, photo.shape[1::-1], borderMode=cv2.BORDER_REPLICATE),
            cv2.transform(corners, turn)[0].round().astype(int))


@pytest.mark.parametrize("degrees", [-3, 2])
def test_corners_straighten_a_tilted_photo(tmp_path, degrees):
    bits = _bits(16, 48, seed=24)
    photo, corners = _tilted(bits, degrees)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    got, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 16, 48,
                              corners=corners.ravel().tolist())
    assert (got == bits).all()
    assert report["corners_xy"] == corners.tolist()


def test_bad_corners_fail(tmp_path):
    image = np.zeros((100, 200, 3), np.uint8)
    square = [10, 10, 90, 10, 90, 60, 10, 60]
    assert flatten(image, square).shape == (50, 80, 3)
    # Adversarial: counterclockwise, crossed, flat and outside.
    for bad in ([10, 10, 10, 60, 90, 60, 90, 10], [10, 10, 90, 60, 90, 10, 10, 60],
                [10, 10, 50, 10, 90, 10, 10, 60], [10, 10, 290, 10, 290, 60, 10, 60]):
        with pytest.raises(ValueError, match="--corners"):
            flatten(image, bad)
    cv2.imwrite(str(tmp_path / "die.png"), image)
    with pytest.raises(ValueError, match="--corners or --box"):
        read_rom(tmp_path / "die.png", tmp_path, 8, 8, box=(0, 0, 80, 80), corners=square)


def test_tilt_is_only_reported_when_there():
    bits = _bits(32, 64, seed=25)
    assert _tilt(_photo(bits), 32, 64) == 0
    photo, _ = _tilted(bits, 1.5)
    assert _tilt(photo, 32, 64) >= 0.5


def test_regression_middle_shows_a_mark_with_odd_edges():
    # Computer Gin: marks with a bright rim where the others have a dark one read as sure blanks.
    bits, raw = _outlined_patches(seed=26)
    first = np.where(bits, 1.0, -1.0)
    odd = bits & (np.random.default_rng(27).random(bits.shape) < 0.02)
    rim = np.ones((N, N), bool)
    rim[2:-2, 2:-2] = False
    raw[np.flatnonzero(odd)[:, None], rim.nonzero()[0], rim.nonzero()[1]] += 4
    first[odd] = -0.7
    z = _outvote_dirt(raw, first)
    assert odd.sum() >= 30 and (np.abs(z[odd]) < UNSURE).mean() > 0.9
    # Only a doubt: nothing else changes, and a sure blank stays one.
    assert (z == first)[~odd].all()
    first[odd] = -1.0
    assert (_outvote_dirt(raw, first) == first)[odd].mean() > 0.9


@pytest.mark.parametrize("better", [True, False])
def test_known_gap_is_tried_when_marks_are_left_out(tmp_path, monkeypatch, better):
    # Game Boy: the grid put its gaps one column early, and only said that marks were left out.
    bits = _bits(16, 128, seed=29)
    clear, vague = np.where(bits, 1.0, -1.0), np.where(np.roll(bits, 1, axis=1), 0.5, -0.5)
    first, second = (vague, clear) if better else (clear, vague)
    gaps = []

    def read(image, rows, cols, column_gap=None, row_gap=None):
        gaps.append(column_gap)
        return (second if column_gap else first, np.arange(128) * 10, np.arange(16) * 10,
                np.ones(bits.shape), ["a column gap"])

    monkeypatch.setattr("die2rom.rom.read_bits", read)
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((160, 1280, 3), np.uint8))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, 16, 128, layout="dmg")
    assert gaps == [None, (8, 8)] and (got == bits).all()
    assert report["column_gap"] == ([8, 8] if better else None)


def _two_banks(degrees, seed=30, apart=260):
    """Two banks far apart in one tilted photo: (bits, photo, corners of each)."""
    bits = _bits(16, 64, seed=seed)
    parts = [_photo(bits[:, :32], seed=1), _photo(bits[:, 32:], seed=2)]
    h, w = parts[0].shape[:2]
    pad = 90
    photo = np.full((h + 2 * pad, 2 * w + apart + 2 * pad, 3), (60, 120, 150), np.uint8)
    corners = []
    for i, part in enumerate(parts):
        x = pad + i * (w + apart)
        photo[pad:pad + h, x:x + w] = part
        corners.append([(x, pad), (x + w, pad), (x + w, pad + h), (x, pad + h)])
    size = np.array(photo.shape[1::-1])
    turn = cv2.getRotationMatrix2D(tuple(size / 2.0), degrees, 1)
    if degrees == 90:
        turn[:, 2] += (size[::-1] - size) / 2
        size = size[::-1]
    photo = cv2.warpAffine(photo, turn, tuple(int(v) for v in size), borderMode=cv2.BORDER_REPLICATE)
    return bits, photo, cv2.transform(np.array(corners, float), turn).round().astype(int).reshape(2, 8).tolist()


@pytest.mark.parametrize("degrees", [0, 3, 90])
def test_corners_for_each_bank(tmp_path, degrees):
    # Wersi Z8611: the decoder between the halves is wider than any gap the grid search tries.
    bits, photo, corners = _two_banks(degrees)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    # Banks are joined as they lie, whatever the order they are given in.
    got, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 16, 32, corners=corners[::-1])
    assert (got == bits).all()
    assert report["banks"] == [1, 2] and report["cols"] == 64
    assert np.array(report["corners_xy"]).shape == (2, 4, 2)


def test_bad_bank_corners_fail(tmp_path):
    # Falsification: the same bank twice is not two banks; adversarial: one of them is crossed.
    _, photo, (first, second) = _two_banks(0)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    with pytest.raises(ValueError, match="overlap"):
        read_rom(tmp_path / "die.png", tmp_path, 16, 32, corners=[first, first])
    with pytest.raises(ValueError, match="clockwise"):
        read_rom(tmp_path / "die.png", tmp_path, 16, 32, corners=[first, second[2:4] + second[:2] + second[4:]])
    with pytest.raises(ValueError, match="several banks"):
        read_rom(tmp_path / "die.png", tmp_path, 16, 32, corners=[first, second], also=[("x.png",)])


def test_regression_array_too_wide_for_opencv():
    # OpenCV cannot sample more than 32767 points across; the refit of 516 columns takes 37152.
    stack = np.random.default_rng(3).random((16, 500, 2), np.float32)
    xs, ys = np.linspace(4, 495, 4000), np.arange(3) * 4 + 4.0
    wide = rom._patches(stack, xs, ys, 4).reshape(3, 4000, -1)
    assert np.array_equal(wide[:, -20:], rom._patches(stack, xs[-20:], ys, 4).reshape(3, 20, -1))
