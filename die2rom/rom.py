"""Read the bits of a mask ROM from a die photo and write them as Verilog.

Works where each programmed cell shows a visible mark (a gate, contact or
implant). It reads marks, so what a mark means electrically is the user's call.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

from die2rom import combine, ledger, pipeline
from die2rom.repair import PARITY_DOUBT, find_flips, parity_errors, solve_flips

N = 9                  # samples per patch side
PATTERNS = 30          # leading appearance patterns used to tell cells apart
FLAT = 4.0             # grey levels added to the local spread, so that film grain does not count
STRONGEST = 3.0        # local contrast is cut off at this many spreads
UNSURE = 0.4           # |confidence| below this is reported; clean cells sit near 1
ODD = 4.0              # a cell this many times less typical than the median is suspect
DRIFT = 0.35           # cells may drift this far, in cells, from an even grid
GAP_STEP = 0.15        # extra column and row gaps are tried in steps of this many cells
MAX_GAP = 5.1          # and are at most this wide
GAP_SHARE = 0.5        # all gaps together stay below this share of the cells' own width
KEEP = 6               # best spacings that are tried again in finer steps
TWINS = np.arange(-7, 8) * 0.05  # how far every second line may sit from midway, in cells
TWIN_COST = 0.05       # what such pairs have to earn, in standard deviations of the profile
CLEAN = 0.4            # spread below which lines read apart are believed
POOR = 0.3             # quality below which a read is doubtful as a whole
CLEAR = 0.7            # quality from which a photo is not searched again with local contrast
LOCAL_GAIN = 0.05      # how much better local contrast has to make it
GOOD = 0.5             # quality from which alternate lines need not be read apart
APART_GAIN = 0.1       # how much better reading them apart has to be
HALF_LIMIT = 0.01      # a half that reads more of all cells differently proves nothing
HALF_SURE = 0.1        # confidence left to a cell that one of its halves contradicts
RELEARN_CELLS = 8192   # smaller arrays are too few examples to bend the line; they get a straight one
RELEARN_FEW = 512      # and below this even a straight line is not taught
RELEARN_FEW_DAMP = 100   # keeps single odd cells of a small array from steering it
RELEARN_FEW_FOLDS = 8    # more parts, so that each part is taught by more of the few cells
RELEARN_AXES = 60      # leading appearance patterns the second pass looks at
RELEARN_WAVES = 600    # random cosines that let it bend the line between marks and blanks
RELEARN_BEND = 0.7     # how sharply they bend it
RELEARN_LINEAR = 5     # weight of the plain patterns beside the cosines
RELEARN_DAMP = 20      # keeps single odd cells from steering it
RELEARN_FOLDS = 3      # a cell is judged only by what the other parts taught
RELEARN_ROUNDS = 3     # passes, each taught by the one before
RELEARN_SKIP = 0.02    # share of the least certain cells that teach nothing
RELEARN_LIMIT = 0.01   # a second pass that changes more of all cells is not believed
VOTE_LIMIT = 3.0       # most that one spot of a cell can say for either kind
VOTE_STRANGE = 4.0     # a spot this many spreads from both kinds is dirt and says nothing
VOTE_AROUND = 11       # cells across the area whose blanks a cell is compared with
VOTE_MARK = 0.3        # vote (-1 blank, 1 mark) from which a cell read as blank becomes a mark
VOTE_DOUBT = 0.2       # and from which it is at least uncertain
OUTLINE_ALIKE = 0.985  # share of cells the outlines must read the same to add marks of their own
OUTLINE_MARK = 0.1     # confidence from which an outline is a mark
CENTER = 1             # spots around the middle that show a mark whose edges look unusual
CENTER_SURE = 0.9      # a blank more certain than this is not doubted for its middle
LONE = 0.1             # fewer lone cells than this: the grid lies between the cells
LONE_AGAIN = 0.2       # share of them that shows a grid moved by half a cell to be right
HIDES = 2.5            # a gap of this many pitches has room for a strap and a line
LINE_COST = 0.05       # quality that a line moved into such a gap may cost
WIDE = 1.4             # a gap of this many pitches could hide a line
SIDE_MISSED = 0.2      # what marks just past a side take off a grid's quality
GAP_MISSED = 0.1       # the same for marks in a gap, where a strap may have contacts of its own
MAX_CELL = 24          # px; photos with larger cells are reduced first
SAMPLE_WIDTH = 32000   # most points sampled across at once; OpenCV stops at 32767
PAIR_CELL = 14         # px per column; photos of shared contacts are reduced to this first
MAX_SLOPE = 0.03       # px per px; how far a photo of shared contacts may be tilted
STRIPS = 32            # strips compared to find that slope
STEP_SLACK = 0.15      # contacts may stray this share of the pitch from one to the next
GAP_MAX = 7            # widest gap between contacts, in pitches
GAP_COST = 0.5         # what a gap has to earn, in standard deviations of the profile
EVEN_OUT = 6           # lines of contacts, either side, a line is rated against
BAND = 24              # rows of contacts used to place the columns
DRIFT_BLOCK = (6, 8)   # rows and columns of contacts that drift together, as in a stitched photo
SIDE_BLUR = 0.12       # blur before the sides of contacts are compared, in rows; rough metal misleads
SIDE_TALL = 0.7        # half the height compared beside it, in rows
SIDE_IDLE = 0.05       # a wrong read leaves more contacts idle, or makes fewer differ on one side
PAIR_DRIFT = 0.45      # how far a block may move from its neighbours, in pitches
BLANK = 0.05            # a column with a smaller share of marks counts as nearly blank
MANY_BLANK = 0.1       # share of such columns from which ground lines are hard to place
ALIKE = 0.6             # marks of two banks that look less alike than this were not both read right
SAME = 0.9             # banks at least this alike need not be read together
LEADS = 3              # best banks whose grid is tried on all others
IN_VIEW = 0.99         # share of the array another photo must show where it is read as a whole
EVEN = 0.45            # from this share of marks on, which kind is the rarer one is chance
TILTED = 0.5           # warn when a line leaves its row by this many cells across the array
WORD_BITS = 8          # bits per word the layout solver assembles
SOLVE_LIST = 10        # best solver candidates kept in rom.json
# Bit orders tried by the solver, with the names John McMaster's zorrom gives them.
LAYOUTS = ("cols-right", "cols-left", "squeeze-lr", "cols-downl", "cols-downr")

# TMS1000 family: which physical row holds each program-counter value, and
# columns by bit then page (0-7, then 15-8). Published by Sean Riddle.
_TMS_ROWS = [3, 4, 11, 12, 19, 20, 27, 28, 35, 36, 43, 44, 51, 52, 59, 60,
             0, 7, 8, 15, 16, 23, 24, 31, 32, 39, 40, 47, 48, 55, 56, 63,
             2, 5, 10, 13, 18, 21, 26, 29, 34, 37, 42, 45, 50, 53, 58, 61,
             1, 6, 9, 14, 17, 22, 25, 30, 33, 38, 41, 46, 49, 54, 57, 62]


# TMS1700: which entry of _TMS_ROWS holds each value of the low five counter bits.
_TMS1700_ENTRY = [(pc >> 3 & 1) * 32 + (pc >> 4 & 1) * 16 + (pc & 7) for pc in range(32)]
# TMS0980 family: the row is the exclusive or of these, one per set counter bit.
_TMS0980_ROW_BITS = (3, 4, 8, 16, 32, 64, 1)
# uCOM-4: the page held by each of the 16 columns of a block.
_UCOM4_PAGES = (14, 15, 13, 12, 10, 11, 9, 8, 6, 7, 5, 4, 2, 3, 1, 0)


# Where the ground lines sit, as in --column-gap.
LAYOUT_GAPS = {"tms1000": (16, 8), "tms1000c": (16, 8), "dmg": (8, 8), "mcs6530": (16, 8)}
# The same for rows, as in --row-gap.
LAYOUT_ROW_GAPS = {"tms0800": (5, 5)}
# Gaps between rows that only some chips of a family have; tried where the first grid leaves out marks.
SOME_ROW_GAPS = {"tms0980": (64, 64)}
# Strap columns of the TMC0430, one after every 24 bits and one amid the last 24.
TMC0430_STRAPS = (*range(24, 375, 25), 387)
# Strap columns of the CD2610, a TMS6125 speech memory, counted from its left strap.
TMS6125_STRAPS = (0, 65, 130, 195, 228)
# Strap columns of the TMC0350 (CD2319).
TMC0350_STRAPS = (128, 257, 386, 451)
# TMS1000 code: pages of 64 bytes, of which 0x10-0x1F load a page and 0x80 up branch or call.
CODE_LAYOUTS = ("tms1000", "tms1000c", "tms1400")
PAGE_BYTES = 64
LOAD_PAGE = 1          # high half of the opcode
BRANCH = 0x80


def _need(name, fits, size):
    if not fits:
        raise ValueError(f"the {name} layout needs {size}")


def _gather(bits, row, col, width, spacing):
    """Words whose bit b lies spacing * b columns right of (row, col)."""
    return sum(bits[row, col + spacing * b].astype(np.uint16) << b for b in range(width))


def _page_column(page):
    # Pages 0-7 run left to right, then 15-8.
    return np.where(page < 8, page, 23 - page)


def tms1000_bytes(bits):
    """Reorder a TMS1000 (64 x 128) or TMS1100 (128 x 128) array into bytes."""
    rows, cols = bits.shape
    _need("tms1000", cols == 128 and rows and rows % 64 == 0,
          "128 columns and a multiple of 64 rows")
    address = np.arange(rows * 16)
    chapter, page, pc = address >> 10, (address >> 6) & 15, address & 63
    row = chapter * 64 + np.array(_TMS_ROWS)[pc]
    return _gather(bits, row, _page_column(page), 8, 16).astype(np.uint8)


def tms1000c_bytes(bits):
    """Reorder a TMS1000C (CMOS, 64 x 128) array into bytes."""
    _need("tms1000c", bits.shape == (64, 128), "64 rows and 128 columns")
    address = np.arange(1024)
    page, pc = address >> 6, address & 63
    # Rows and pages run straight; the high bit is leftmost.
    return _gather(bits, pc, 7 * 16 + page, 8, -16).astype(np.uint8)


def tms1400_bytes(bits):
    """Reorder a TMS1400, TMS1470 or TMS1670 array (128 x 256) into bytes."""
    _need("tms1400", bits.shape == (128, 256), "128 rows and 256 columns")
    address = np.arange(4096)
    chapter, page, pc = address >> 10, (address >> 6) & 15, address & 63
    # Chapters 0 and 1 are stacked; 2 and 3 lie 16 columns to their right.
    row = (chapter & 1) * 64 + np.array(_TMS_ROWS)[pc]
    col = 16 * (chapter >> 1) + _page_column(page)
    return _gather(bits, row, col, 8, 32).astype(np.uint8)


def tms1700_bytes(bits):
    """Reorder a TMS1700 array (32 x 128) into bytes."""
    _need("tms1700", bits.shape == (32, 128), "32 rows and 128 columns")
    address = np.arange(512)
    page, pc = address >> 6, address & 63
    # The upper half of each page is mirrored into the other eight columns.
    row = np.array(_TMS_ROWS)[np.array(_TMS1700_ENTRY)[pc & 31]]
    col = np.where(pc < 32, page, 15 - page)
    return _gather(bits, row, col, 8, 16).astype(np.uint8)


def tms0980_words(bits):
    """Reorder a TMS0980, TMS1980 or TMS0270 array (128 x 144) into 9 bit words."""
    _need("tms0980", bits.shape == (128, 144), "128 rows and 144 columns")
    address = np.arange(2048)
    page, pc = address >> 7, address & 127
    row = np.zeros_like(pc)
    for i, flip in enumerate(_TMS0980_ROW_BITS):
        row ^= (pc >> i & 1) * flip
    return _gather(bits, row, _page_column(page), 9, 16)


def myk82_words(bits):
    """Reorder a Mykotronx MYK-82 array (256 x 544) into 32 bit words."""
    _need("myk82", bits.shape == (256, 544), "256 rows and 544 columns")
    # Every 32 columns of bits have a guard column on either side.
    bits = bits[:, np.isin(np.arange(544) % 34, (0, 33), invert=True)]
    address = np.arange(4096)
    row, col = address >> 4, 15 - (address & 15)
    return sum(bits[row, col + 16 * b].astype(np.uint32) << b for b in range(32))


def ucom4_bytes(bits):
    """Reorder a NEC uCOM-4 (D557L, D650C) array (128 x 128) into bytes."""
    _need("ucom4", bits.shape == (128, 128), "128 rows and 128 columns")
    address = np.arange(2048)
    page, pc = address >> 7, address & 127
    # The address counts up from the bottom row; the high bit is leftmost.
    col = np.argsort(_UCOM4_PAGES)[page]
    return _gather(bits, 127 - pc, 7 * 16 + col, 8, -16).astype(np.uint8)


def d8041_bytes(bits):
    """Reorder a NEC D8041A array (64 x 128) into bytes."""
    _need("d8041", bits.shape == (64, 128), "64 rows and 128 columns")
    address = np.arange(1024)
    page, row = address >> 6, address & 63
    # Blocks 8-15 run left to right, then 7-0; the high bit is leftmost.
    col = np.where(page < 8, 15 - page, page - 8)
    return _gather(bits, row, 7 * 16 + col, 8, -16).astype(np.uint8)


def dmg_bytes(bits):
    """Reorder the Game Boy DMG-CPU boot ROM (16 x 128) into bytes."""
    _need("dmg", bits.shape == (16, 128), "16 rows and 128 columns")
    address = np.arange(256)
    # The address runs down each column; the high bit is leftmost.
    return _gather(bits, address & 15, 7 * 16 + (address >> 4), 8, -16).astype(np.uint8)


def msp430_bytes(bits):
    """Reorder the MSP430F149 boot loader (64 x 128) into bytes, low byte of a word first."""
    _need("msp430", bits.shape == (64, 128), "64 rows and 128 columns")
    address = np.arange(1024)
    word = address >> 1
    # Low bytes lie in the right half of each block; the high bit is leftmost.
    col = 7 - (word >> 6) + np.where(address & 1, 0, 8)
    return _gather(bits, word & 63, 7 * 16 + col, 8, -16).astype(np.uint8)


def mk51_words(bits):
    """Reorder an Elektronika MK51 or Casio FX-2500 array (64 x 352) into 22 bit words."""
    _need("mk51", bits.shape == (64, 352), "64 rows and 352 columns")
    address = np.arange(1024)
    row, col = address & 63, address >> 6
    return sum(bits[row, col + 16 * b].astype(np.uint32) << b for b in range(22))


def hp35_words(bits):
    """Reorder an HP-35 ROM (1818-0006 type, 32 x 80) into 10 bit words."""
    _need("hp35", bits.shape == (32, 80), "32 rows and 80 columns")
    address = np.arange(256)
    return _gather(bits, address >> 3, address & 7, 10, 8)


def z8611_bytes(bits):
    """Reorder a Zilog Z8611 array (130 x 256) into bytes, without the maker's test ROM."""
    _need("z8611", bits.shape == (130, 256), "130 rows and 256 columns")
    # The top two rows are the 64 byte test ROM.
    address = np.arange(4096) + 64
    row, word = address >> 5, address & 31
    # Every second pair of rows is swapped.
    row = np.where(row & 2, row, row ^ 1)
    # The five word bits select columns in reverse, and the upper four data bits are mirrored.
    col = sum((word >> i & 1) << (4 - i) for i in range(5))
    return sum(bits[row, 32 * b + (col ^ (30 if b < 4 else 1))].astype(np.uint8) << b for b in range(8))


def mcs6530_bytes(bits):
    """Reorder a MOS 6530 array (128 x 64) into bytes."""
    _need("mcs6530", bits.shape == (128, 64), "128 rows and 64 columns")
    address = np.arange(1024)
    # Each data bit has 16 rows, bit 0 at the top; their lower 8 run backwards.
    row = _page_column(address >> 6)
    return sum(bits[16 * b + row, address & 63].astype(np.uint8) << b for b in range(8))


def kr3600_words(bits):
    """Reorder an SMC KR3600 keyboard encoder (36 x 100) into 10 bit words, one per key and mode."""
    _need("kr3600", bits.shape == (36, 100), "36 rows and 100 columns")
    address = np.arange(360)
    return _gather(bits, address // 10, address % 10, 10, 10)


def tms0800_words(bits):
    """Reorder a TI TMS0801 or TMS0855 calculator array (55 x 64) into 11 bit words."""
    _need("tms0800", bits.shape == (55, 64), "55 rows and 64 columns")
    address = np.arange(320)
    page, col = address >> 6, 63 - (address & 63)
    # Each bit has five rows, one per page, the top bit first; every other bit counts them backwards.
    return sum(bits[5 * k + (page if k % 2 else 4 - page), col].astype(np.uint16) << (10 - k) for k in range(11))


def tmc0430_bytes(bits):
    """Reorder a TI TMC0430 GROM (128 x 400, straps counted as columns) into bytes."""
    _need("tmc0430", bits.shape == (128, 400), "128 rows and 400 columns, straps included")
    bits = np.delete(bits, TMC0430_STRAPS, axis=1)
    # Rows, columns, the three pages of 2048 and the data bits all run backwards.
    address = np.arange(6144)
    row, col = 127 - (address & 127), 383 - (address >> 7)
    return sum(bits[row, col - 48 * b].astype(np.uint8) << b for b in range(8))


def tms6125_bytes(bits):
    """Reorder a TI TMS6125 speech memory (128 x 261, straps counted as columns) into bytes."""
    _need("tms6125", bits.shape == (128, 261), "128 rows and 261 columns, straps included")
    bits = np.delete(bits, TMS6125_STRAPS, axis=1)
    # Rows, columns and the data bits all run backwards.
    address = np.arange(4096)
    row, col = 127 - (address & 127), 255 - (address >> 7)
    return sum(bits[row, col - 32 * b].astype(np.uint8) << b for b in range(8))


def tmc0350_bytes(bits):
    """Reorder a TI TMC0350 speech memory (256 x 516, straps counted as columns) into bytes."""
    _need("tmc0350", bits.shape == (256, 516), "256 rows and 516 columns, straps included")
    bits = np.delete(bits, TMC0350_STRAPS, axis=1)
    # Rows, columns and the data bits all run backwards.
    address = np.arange(16384)
    row, col = 255 - (address & 255), 511 - (address >> 8)
    return sum(bits[row, col - 64 * b].astype(np.uint8) << b for b in range(8))


def pic7040_bytes(bits):
    """Reorder a GI PIC7040 (TMS7040 type) array (256 x 128, no straps) into bytes."""
    _need("pic7040", bits.shape == (256, 128), "256 rows and 128 columns, straps left out")
    a = np.arange(4096)[:, None] >> np.arange(12) & 1
    col = sum(line << k for k, line in enumerate(
        (1 ^ a[:, 8] ^ a[:, 10], a[:, 8], a[:, 4], a[:, 5], a[:, 6], a[:, 7], 1 ^ a[:, 11])))
    # Within the 32 rows of a data bit, the low address bits are mirrored at every level.
    row = sum(line << k for k, line in enumerate(
        (1 ^ a[:, 9], a[:, 1] ^ a[:, 2] ^ a[:, 3], 1 ^ a[:, 1] ^ a[:, 2], a[:, 1], a[:, 0])))
    # The rows of every other data bit are swapped in pairs.
    return sum(bits[32 * b + (row ^ (b + 1 & 1)), col].astype(np.uint8) << b for b in range(8))


# Known chip orders: how to reorder the bits, and the word width.
CHIP_LAYOUTS = {"tms1000": (tms1000_bytes, 8), "tms1000c": (tms1000c_bytes, 8),
                "tms1400": (tms1400_bytes, 8), "tms1700": (tms1700_bytes, 8),
                "tms0980": (tms0980_words, 9), "myk82": (myk82_words, 32),
                "ucom4": (ucom4_bytes, 8), "d8041": (d8041_bytes, 8), "dmg": (dmg_bytes, 8),
                "msp430": (msp430_bytes, 8), "mk51": (mk51_words, 22), "hp35": (hp35_words, 10),
                "z8611": (z8611_bytes, 8), "mcs6530": (mcs6530_bytes, 8),
                "kr3600": (kr3600_words, 10), "tms0800": (tms0800_words, 11),
                "tmc0430": (tmc0430_bytes, 8), "tms6125": (tms6125_bytes, 8),
                "tmc0350": (tmc0350_bytes, 8), "pic7040": (pic7040_bytes, 8)}
PAIR_LAYOUTS = ("myk82",)  # chips whose contacts each serve two bits


def _counter_order():
    """The order in which a TMS1000 steps through the 64 bytes of a page."""
    order = [0]
    while len(order) < PAGE_BYTES:
        at = order[-1]
        # The top two bits are compared, except at the ends of the two runs.
        new = {0x1F: 1, 0x3F: 0}.get(at, (at >> 5 ^ at >> 4) & 1 ^ 1)
        order.append((at << 1 | new) & 63)
    return order


def code_check(data):
    """How often a load page instruction is followed by a branch: (count, share or None).

    Real TMS1000 code nearly always does so; bits in a wrong order seldom do.
    """
    steps = np.asarray(data).reshape(-1, PAGE_BYTES)[:, _counter_order()]
    loads = steps[:, :-1] >> 4 == LOAD_PAGE
    count = int(loads.sum())
    return count, round(float((steps[:, 1:][loads] >= BRANCH).mean()), 2) if count else None


def _check_code(bits):
    """code_check for every TMS1000 layout that takes an array of this size."""
    found = {}
    for name in CODE_LAYOUTS:
        try:
            data = CHIP_LAYOUTS[name][0](bits)
        except ValueError:
            continue
        loads, share = code_check(data)
        found[name] = {"load_page": loads, "then_branch": share}
    return found


def _to_file(bits, layout):
    """The bytes of rom.bin for these bits, by a chip layout or as they lie on the die."""
    if layout not in CHIP_LAYOUTS:
        return np.packbits(bits, axis=1).tobytes()
    reorder, width = CHIP_LAYOUTS[layout]
    # Words wider than a byte take two or four, high byte first, as in MAME's files.
    kind = np.uint8 if width == 8 else ">u2" if width <= 16 else ">u4"
    return reorder(bits).astype(kind).tobytes()


def _file_cells(shape, layout):
    """Which cell each bit of rom.bin comes from, as [byte * 8 + bit]; -1 for padding."""
    def file_bits(bits):
        data = np.frombuffer(_to_file(bits, layout), np.uint8)
        return np.unpackbits(data[:, None], axis=1, bitorder="little").ravel().astype(int)

    # Send each cell's number through the layout, one binary digit at a time.
    cells = np.arange(shape[0] * shape[1]).reshape(shape)
    number = sum(file_bits(cells >> k & 1 > 0) << k for k in range(cells.size.bit_length()))
    return np.where(file_bits(np.ones(shape, bool)), number, -1)


def repair_bits(bits, doubt, layout, dump, others=()):
    """Cells to flip so that rom.bin gets the CRC-32 and SHA-1 in dump, or None.

    doubt is higher for less certain cells; others are further ways to measure it.
    """
    cells = _file_cells(bits.shape, layout)
    used = np.flatnonzero(cells >= 0)
    data = _to_file(bits, layout)

    def by(doubt):
        return used[np.argsort(-doubt.ravel()[cells[used]], kind="stable")]

    # The quick solver only sees the most doubtful cells, so try every measure of doubt first.
    flips = None
    for other in others:
        flips = flips or solve_flips(data, *dump, by(other))
    flips = flips or find_flips(data, *dump, by(doubt))
    if flips is None:
        return None
    return sorted((int(cells[i]) // bits.shape[1], int(cells[i]) % bits.shape[1]) for i in flips)


def parse_parity(kind, count, axis, shape):
    """Check --parity against the array; return (whether the 1s are odd in number, bits, axis)."""
    if kind not in ("odd", "even") or axis not in ("rows", "cols") or not str(count).isdigit():
        raise ValueError("--parity needs odd or even, the bits per word, and rows or cols")
    lines = shape[axis == "cols"]
    if int(count) < 2 or lines % int(count):
        raise ValueError(f"--parity: {lines} {axis} do not split into {count} equal blocks, one per bit")
    return kind == "odd", int(count), axis


def repair_parity(bits, z, oddness, parity):
    """Chance that each cell is misread, where bit k of all words lies in block k of rows or cols."""
    odd, count, axis = parity
    turn = np.transpose if axis == "cols" else np.asarray
    shape = turn(bits).shape
    chance = parity_errors(*(turn(v).reshape(count, -1) for v in (bits, np.abs(z), oddness)), odd)
    return turn(chance.reshape(shape))


def parse_dump(crc, sha1):
    """Check the two checksums of a known dump; return (CRC-32 as a number, SHA-1)."""
    crc, sha1 = crc.lower().removeprefix("0x"), sha1.lower()
    if not re.fullmatch("[0-9a-f]{8}", crc) or not re.fullmatch("[0-9a-f]{40}", sha1):
        raise ValueError("--dump needs a CRC-32 (8 hex digits) and a SHA-1 (40 hex digits)")
    return int(crc, 16), sha1


def parse_known(text, word_bits=WORD_BITS):
    """Parse known words as zorrom's --bytes does: VALUE, ADDR:VALUE or ADDR:VALUE:MASK.

    Returns {address: (value, mask)}. A bare VALUE takes the address after the one
    before it (zorrom counts constraints instead, which differs after an ADDR:VALUE).
    """
    full = (1 << word_bits) - 1
    known, address = {}, 0
    for item in text.split(","):
        parts = item.strip().split(":")
        if len(parts) > 3:
            raise ValueError(f"--known: too many fields in {item!r}")
        try:
            numbers = [int(p, 0) for p in parts]
        except ValueError:
            raise ValueError(f"--known: not a number in {item!r}") from None

        # A bare value continues from the previous address.
        if len(numbers) > 1:
            address = numbers.pop(0)
        value, mask = numbers[0], numbers[1] if len(numbers) > 1 else full
        if address < 0 or not 0 <= value <= full or not 0 < mask <= full:
            raise ValueError(f"--known: {item!r} is out of range for {word_bits}-bit words")
        if address in known:
            raise ValueError(f"--known: address {address} given twice")
        known[address] = (value, mask)
        address += 1
    return known


def _layout_index(h, w, layout, word_bits):
    """(row, col) on an h x w grid of every (word, bit), bit 0 in the leftmost block.

    Each bit has its own block of w / word_bits columns. The layouts differ in
    how words move through a block. Returns None if the layout does not fit.
    """
    if layout == "squeeze-lr" and word_bits % 2:
        return None
    cols = w // word_bits
    offset = np.arange(h * cols)[:, None]
    bit = np.arange(word_bits)[None, :]
    across, down = offset % cols, offset // cols

    # Rows first: left to right, right to left, or even bits one way and odd the other.
    if layout == "cols-right":
        return np.broadcast_arrays(down, bit * cols + across)
    if layout == "cols-left":
        return np.broadcast_arrays(down, bit * cols + cols - 1 - across)
    if layout == "squeeze-lr":
        side = np.where(bit % 2 == 0, across, 2 * cols - 1 - across)
        return np.broadcast_arrays(down, (bit - bit % 2) * cols + side)

    # Columns first, down each one, starting at the left or the right of the block.
    column = offset // h
    if layout == "cols-downr":
        column = cols - 1 - column
    return np.broadcast_arrays(offset % h, bit * cols + column)


def solve_layout(bits, known, word_bits=WORD_BITS):
    """Find how the bits form words, given some known words (a port of zorrom's solver).

    Tries the 8 rotations and flips, inverted or not, with every layout. Names
    match zorrom's: r-<clockwise degrees>_flipx-<rows reversed>_invert-<0|1>_<layout>.
    Returns candidates, best first, each {layout, score, exact, words}; score is
    the share of known bits that agree.
    """
    if not known:
        raise ValueError("--known needs at least one word")
    if bits.shape[0] % word_bits and bits.shape[1] % word_bits:
        raise ValueError(f"neither side of the array is a multiple of {word_bits} bits")
    if max(known) >= bits.size // word_bits:
        raise ValueError(f"--known: address {max(known)} is past the end of the "
                         f"{bits.size // word_bits}-word array")
    address = np.array(list(known))
    expect, mask = (np.array(v) for v in zip(*known.values()))
    checked = sum(int(m).bit_count() for m in mask)
    weights = 1 << np.arange(word_bits)

    found = []
    for invert in (0, 1):
        for rotate in (0, 90, 180, 270):
            # Words run along rows after the turn, so its width must split into bits.
            turned = np.rot90(bits, -rotate // 90)
            if turned.shape[1] % word_bits:
                continue
            for flipx in (0, 1):
                grid = (np.flipud(turned) if flipx else turned) ^ bool(invert)
                for layout in LAYOUTS:
                    index = _layout_index(*grid.shape, layout, word_bits)
                    if index is None:
                        continue
                    words = grid[index].astype(np.int64) @ weights
                    agree = ~(words[address] ^ expect) & mask
                    score = sum(int(a).bit_count() for a in agree) / checked
                    found.append({"layout": f"r-{rotate}_flipx-{flipx}_invert-{invert}_{layout}",
                                  "score": score, "exact": score == 1.0, "words": words})

    # Stable sort: ties keep the order above, so the result is repeatable.
    found.sort(key=lambda c: -c["score"])
    return found


def _gap_steps(n, group, k):
    """How many extra gaps lie before each of n lines."""
    steps = (np.arange(n) + k) // group
    return steps - steps[0]


def _place(profile, n, gap=None):
    """Place n cells on a 1-D profile: an even pitch, plus an optional extra gap every
    2^k cells (ground lines), lines that may sit in pairs, then a small smooth drift.
    gap = (every, first) fixes where the extra gaps are. Returns positions."""
    length = len(profile)
    p = (profile - profile.mean()) / max(float(profile.std()), 1e-9)
    padded = np.r_[p, p[-1]]           # rounding may step one past the end
    mean = length / n
    i = np.arange(n)
    starts = np.arange(0, 1.3 * mean, mean / 8)
    best = (-np.inf, None)

    def fit(steps, extra, twin=0.0):
        """Best pitch and start for one spacing: (value, positions)."""
        pitch = length / (n + extra * steps[-1])
        pitches = np.arange(pitch * (1 - 1.6 / n), pitch * (1 + 0.6 / n), 0.15 * mean / n)
        base = np.outer(pitches, i + extra * steps + twin * (i % 2))
        x = (base[None] + starts[:, None, None]).reshape(-1, n)
        x = x[x[:, -1] <= length - 1]
        if not len(x):
            return -np.inf, None
        value = padded[(x + 0.5).astype(np.int32)].mean(axis=1)
        # Leaving out a strong line just past either end counts against the fit.
        for beyond in (2 * x[:, 0] - x[:, 1], 2 * x[:, -1] - x[:, -2]):
            inside = (beyond >= 0) & (beyond <= length - 1)
            left_out = padded[(beyond.clip(0, length - 1) + 0.5).astype(np.int32)]
            value -= np.where(inside, left_out.clip(0), 0) / n
        j = int(value.argmax())
        # An extra gap has to earn its place, but by less than one missed line costs.
        return value[j] - (0.3 / n if steps[-1] else 0) - (TWIN_COST if twin else 0), x[j]

    # Try where gaps may sit in coarse steps, then the best few in fine ones.
    found = [(*fit(np.zeros(n), 0.0), n, 0, 0.0)]
    sizes = [gap[0]] if gap else [2 ** e for e in range(2, 12) if 2 ** e < n]
    for group in sizes:
        for k in [gap[0] - gap[1]] if gap else range(0, group, max(1, group // 8)):
            for extra in np.arange(GAP_STEP, MAX_GAP, GAP_STEP):
                steps = _gap_steps(n, group, k)
                if 0 < extra * steps[-1] <= GAP_SHARE * n:
                    found.append((*fit(steps, extra), group, k, extra))
    if gap and len(found) > 1:
        found = found[1:]
    found.sort(key=lambda f: -f[0])
    for value, x, group, k, extra in found[:KEEP]:
        reach = 0 if gap else group // 8
        for near in range(max(0, k - reach), min(group, k + reach + 1)) if extra else [k]:
            steps = _gap_steps(n, group, near)
            best = max(best, fit(steps, extra), key=lambda f: f[0])
        for twin in TWINS:
            best = max(best, fit(_gap_steps(n, group, k), extra, twin), key=lambda f: f[0])
    if best[1] is None:
        raise ValueError("could not fit that many rows or columns; check --rows, --cols, --box")
    x = best[1].round().astype(int)
    reach = max(1, round(mean * DRIFT))
    offsets = np.arange(-reach, reach + 1)
    value = p[np.clip(x[:, None] + offsets, 0, length - 1)] - 0.5 * (offsets / mean) ** 2
    # Best path of offsets, changing by at most one sample between cells.
    cost, back = value[0].copy(), []
    for v in value[1:]:
        options = np.stack([np.r_[cost[1:], -np.inf], cost, np.r_[-np.inf, cost[:-1]]])
        options[[0, 2]] -= 0.3
        choice = options.argmax(axis=0)
        back.append(1 - choice)
        cost = options.max(axis=0) + v
    j = int(cost.argmax())
    path = [j]
    for step in back[::-1]:
        j += int(step[j])
        path.append(j)
    return np.clip(x + offsets[path[::-1]], 0, length - 1).astype(float)


def _fit(profile, n, gap=None):
    """_place on a profile reduced to about 10 samples per cell."""
    if len(profile) < 4 * n:
        raise ValueError("too few pixels per cell; at least 4 are needed")
    factor = max(1.0, len(profile) / n / 10)
    smooth = cv2.GaussianBlur(profile[None].astype(np.float32), (0, 0), max(0.6, 0.6 * factor))[0]
    at = (np.arange(int(len(profile) / factor)) + 0.5) * factor - 0.5
    return (_place(np.interp(at, np.arange(len(profile)), smooth), n, gap) + 0.5) * factor - 0.5


def _patches(stack, xs, ys, cell):
    """Sample an N x N patch, one cell wide, around every grid point: (cells, N, N, channels)."""
    offsets = np.linspace(-0.5, 0.5, N) * cell
    x = (np.asarray(xs)[:, None] + offsets).ravel().astype(np.float32)
    y = (np.asarray(ys)[:, None] + offsets).ravel().astype(np.float32)
    # OpenCV limits the width of what it samples, so wide arrays are taken in parts.
    parts = [np.meshgrid(x[i:i + SAMPLE_WIDTH], y) for i in range(0, len(x), SAMPLE_WIDTH)]
    channels = [np.hstack([cv2.remap(stack[..., k], *part, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                           for part in parts]) for k in range(stack.shape[2])]
    out = np.stack(channels, axis=-1).reshape(len(ys), N, len(xs), N, -1)
    return out.transpose(0, 2, 1, 3, 4).reshape(len(ys) * len(xs), N, N, -1)


def _local_contrast(image, cell):
    """How far each pixel is from its surroundings, in units of their own spread.

    Faint marks count as much as strong ones. This is the comparison Sauvola's
    threshold makes, without cutting it down to black and white.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    window = (int(cell) | 1,) * 2
    mean = cv2.blur(gray, window)
    spread = np.sqrt(np.maximum(cv2.blur(gray ** 2, window) - mean ** 2, 0))
    contrast = np.clip((gray - mean) / (spread + FLAT), -STRONGEST, STRONGEST)
    return cv2.GaussianBlur(contrast, (0, 0), max(0.6, 0.08 * cell))


def _by_plane(stack):
    """The same image, stored channel by channel: OpenCV otherwise copies a channel at each use."""
    return np.moveaxis(np.ascontiguousarray(np.moveaxis(stack, -1, 0)), 0, -1)


def _features(image, cell):
    """Return image channels with shading removed; the last is a signed contrast."""
    h, w = image.shape[:2]
    pixels = image.astype(np.float32)
    half = cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)

    def difference(cells):
        ground = cv2.medianBlur(half, min(255, int(cells * cell / 2) | 1))
        ground = cv2.resize(ground, (w, h)).astype(np.float32)
        return pixels - cv2.GaussianBlur(ground, (0, 0), cell)

    near = difference(6)
    odd = np.sqrt((near ** 2).sum(axis=2))
    wide = cv2.GaussianBlur(near, (0, 0), max(0.6, 0.08 * cell))
    _, axes = np.linalg.eigh(np.cov(wide.reshape(-1, 3)[::7].T))
    contrast = (wide @ axes[:, -1]).astype(np.float32)
    contrast -= np.median(contrast)
    odd = cv2.GaussianBlur(odd, (0, 0), max(0.6, 0.08 * cell))
    return _by_plane(np.dstack([near, odd, contrast]))


def _two_means(values):
    low, high = np.percentile(values, [10, 90])
    member = values > (low + high) / 2
    for _ in range(30):
        if member.all() or not member.any():
            break
        member = values > (values[member].mean() + values[~member].mean()) / 2
    return member


def _quality(z):
    """High where cells separate cleanly and every row and column holds both kinds."""
    spread = np.sqrt(((np.abs(z) - 1) ** 2).mean())
    bounded = np.clip(z, -1, 1)
    return float(min(bounded.std(axis=axis).mean() for axis in (0, 1)) - spread)


def _classify(raw, shape, start=None):
    """Split the cells of a grid of this shape in two by their patches, without examples.

    Returns (spread, confidence, score, oddness): confidence is near +1 for marks and
    -1 for blanks, spread is how far cells stray from those, score rates new patches,
    and oddness is how unlike the rest of its own kind each cell looks (median 1).
    start may score the same patches already, to begin from.
    """
    middle = raw[:, 3:6, 3:6, -1].mean(axis=(1, 2))
    raw = raw.reshape(len(raw), -1)
    mean, scale = raw.mean(axis=0), raw.std(axis=0) + 1e-3
    normal = (raw - mean) / scale
    _, axes = np.linalg.eigh(np.cov(normal.T))
    axes = axes[:, -PATTERNS:]
    x = normal @ axes
    found = []
    seeds = (middle, x[:, -1], x[:, -2]) if start is None else (start,)
    for seed in seeds:
        member = _two_means(seed)
        z = None
        for _ in range(12):
            if min(member.sum(), (~member).sum()) < max(8, 0.03 * len(member)):
                z = None
                break
            a, b = x[~member], x[member]
            within = (np.cov(a.T) * len(a) + np.cov(b.T) * len(b)) / len(x)
            within += np.eye(len(within)) * 1e-3 * np.trace(within) / len(within)
            weights = np.linalg.solve(within, b.mean(axis=0) - a.mean(axis=0))
            z = x @ weights
            low, high = z[~member].mean(), z[member].mean()
            gain, center = 2 / (high - low), (low + high) / 2
            z = gain * (z - center)
            if ((z > 0) == member).all():
                break
            member = z > 0
        if z is None or not 0 < member.sum() < len(member):
            continue
        spread = float(np.sqrt((z[member].var() * member.sum()
                                + z[~member].var() * (~member).sum()) / len(z)))
        found.append((spread, member, z, weights, gain, center))
    if not found:
        return None

    # The cleanest split wins, unless it mostly tells some rows or columns from others.
    rated = [_quality(split[2].reshape(shape)) for split in found]
    enough = max(rated) - APART_GAIN
    spread, member, z, weights, gain, center = min(
        (split for split, quality in zip(found, rated) if quality >= enough), key=lambda split: split[0])
    sign = 1 if member.mean() < 0.5 else -1        # take marks to be the minority
    weights, gain = axes @ weights, sign * gain

    def score(patches):
        return gain * ((patches.reshape(len(patches), -1) - mean) / scale @ weights - center)

    oddness = np.empty(len(x))
    for kind in (member, ~member):
        away = ((x[kind] - np.median(x[kind], axis=0)) ** 2
                / (np.median(np.abs(x[kind] - np.median(x[kind], axis=0)), axis=0) ** 2 + 1e-9))
        oddness[kind] = np.sqrt(away.mean(axis=1))
        oddness[kind] /= np.median(oddness[kind])
    return spread, sign * z.reshape(shape), score, oddness.reshape(shape)


def _classify_apart(raw, shape, axis, start=None):
    """_classify every second row (axis 0) or column (axis 1) by itself, or None."""
    index = np.indices(shape)[axis].ravel()
    halves, looks = [], []
    for k in (0, 1):
        cells = raw[index % 2 == k]
        half = list(shape)
        half[axis] = len(range(k, shape[axis], 2))
        found = _classify(cells, half, None if start is None else start[index % 2 == k])
        if found is None or found[0] > CLEAN:
            return None
        member = found[1].ravel() > 0
        halves.append(found)
        looks.append(cells[member].mean(axis=0) - cells[~member].mean(axis=0))

    # A mark changes a cell alike in both sets, perhaps mirrored; the rarer kind is the mark.
    likeness = [(looks[0] * other).sum() for other in (looks[1], np.flip(looks[1], axis))]
    signs = np.array([1.0, -1.0 if max(likeness, key=abs) < 0 else 1.0])
    z, oddness = np.empty(len(raw)), np.empty(len(raw))
    for k, found in enumerate(halves):
        z[index % 2 == k], oddness[index % 2 == k] = signs[k] * found[1].ravel(), found[3].ravel()
    if (z > 0).mean() > 0.5:
        z, signs = -z, -signs

    def score(patches, line):
        both = [sign * found[2](patches) for sign, found in zip(signs, halves)]
        return np.where(line[axis] % 2, both[1], both[0])

    return max(found[0] for found in halves), z.reshape(shape), score, oddness.reshape(shape)


def _classify_lines(raw, shape, start=None):
    """_classify, but sorting alternate rows or columns apart if that is much cleaner.

    Where every second line has other wiring or mirrored cells, that difference can
    outdo the marks. score takes the row and column of each patch as well.
    """
    whole = _classify(raw, shape, start)
    if whole is None:
        return None
    spread, z, score, oddness = whole
    best = (spread, z, lambda patches, line: score(patches), oddness)
    quality = _quality(z)
    if quality > GOOD:
        return best
    for axis in (0, 1):
        found = _classify_apart(raw, shape, axis, start)
        if found and _quality(found[1]) > quality + APART_GAIN:
            best, quality = found, _quality(found[1])
    return best


def _check_halves(raw, z):
    """Lower the confidence of cells that look different when only half of them is read.

    Dirt or a crack often covers one side of a cell, and the whole can still look clear.
    """
    middle, sign = N // 2, np.where(z > 0, 1, -1)
    agree = np.abs(z)
    for half in (np.s_[:, :middle + 1], np.s_[:, middle:],
                 np.s_[:, :, :middle + 1], np.s_[:, :, middle:]):
        found = _classify_lines(raw[half], z.shape, z.ravel())
        if found is None:
            continue
        other = found[1] * sign
        if other.mean() < 0:
            other = -other
        # A half that sorts many cells differently shows something else than the marks.
        if (other < 0).mean() < HALF_LIMIT:
            agree = np.minimum(agree, other)
    return np.where(agree < 0, sign * np.minimum(np.abs(z), HALF_SURE), z)


def _bent(x, rng):
    """Return the cells' looks in a form in which a straight line can bend."""
    _, axes = np.linalg.eigh(np.cov(x.T))
    x = x @ axes[:, -RELEARN_AXES:]
    x /= np.sqrt((x ** 2).sum(axis=1).mean())
    waves = x @ rng.normal(0, RELEARN_BEND, (x.shape[1], RELEARN_WAVES))
    return np.column_stack([np.cos(waves + rng.uniform(0, 2 * np.pi, RELEARN_WAVES)),
                            RELEARN_LINEAR * x, np.ones(len(x))])


def _relearn(raw, z):
    """Sort the cells once more, taught by the first read; return the new confidence.

    The first read draws a straight line between marks and blanks. This one may bend, so
    it copes better with uneven light and dirt. It takes the place of the network trained on
    hand-sorted cells in dbalsom/x86_microcode, but needs no examples. A cell keeps the
    lower of both confidences, and one that changes sides is left uncertain. Small arrays
    get a straight line again, but one drawn through every spot of the cells at once.
    """
    if z.size < RELEARN_FEW:
        return z
    x = raw.reshape(len(raw), -1)
    x = (x - x.mean(axis=0)) / (x.std(axis=0) + 1e-3)

    # Seeded, so that the same photo always gives the same bits.
    rng = np.random.default_rng(0)
    small = z.size < RELEARN_CELLS
    x = np.column_stack([x, np.ones(len(x))]) if small else _bent(x, rng)
    folds, rounds, damp = ((RELEARN_FEW_FOLDS, 1, RELEARN_FEW_DAMP) if small
                           else (RELEARN_FOLDS, RELEARN_ROUNDS, RELEARN_DAMP))
    fold = rng.integers(0, folds, len(x))
    damp = damp * np.eye(x.shape[1])

    found = z.ravel()
    for _ in range(rounds):
        sure = np.abs(found) >= np.quantile(np.abs(found), RELEARN_SKIP)
        judged = np.empty(len(x))
        for k in range(folds):
            taught = (fold != k) & sure
            cells = x[taught]
            weights = np.linalg.solve(cells.T @ cells + damp, cells.T @ np.sign(found[taught]))
            judged[fold == k] = x[fold == k] @ weights
        found = judged

    found = found.reshape(z.shape)
    changed = (found > 0) != (z > 0)
    if changed.mean() > RELEARN_LIMIT:
        return z
    sure = np.minimum(np.abs(found), np.abs(z))
    return np.where(found > 0, 1, -1) * np.where(changed, np.minimum(sure, HALF_SURE), sure)


def _spot_votes(raw, mark, blank):
    """How much each spot of each cell looks like a mark (> 0) or a blank, dirt left out."""
    votes = np.empty(raw.shape[:2])
    for k in range(raw.shape[1]):
        away, size = [], []
        for kind in (mark, blank):
            cells = raw[kind, k]
            middle = np.median(cells, axis=0)
            cov = np.cov((cells - middle).T).reshape(raw.shape[2], -1)
            cov += (1e-2 * np.trace(cov) / len(cov) + 1e-9) * np.eye(len(cov))
            off = raw[:, k] - middle
            away.append(np.einsum("ij,ij->i", off @ np.linalg.inv(cov), off))
            size.append(np.linalg.slogdet(cov)[1])
        known = np.minimum(*away) < VOTE_STRANGE ** 2
        votes[:, k] = known * np.clip((away[1] - away[0] + size[1] - size[0]) / 2, -VOTE_LIMIT, VOTE_LIMIT)
    return votes


def _less_shade(vote, blank):
    """Take off how far the blanks around each cell lean to one kind, itself left out."""
    window = (VOTE_AROUND, VOTE_AROUND)
    count = blank.astype(np.float32)
    lean = ((vote + 1) * blank).astype(np.float32)
    total, cells = (cv2.boxFilter(part, -1, window, normalize=False, borderType=cv2.BORDER_CONSTANT) - part
                    for part in (lean, count))
    return vote - total / np.maximum(cells, 1)


def _outvote_dirt(raw, z):
    """Turn blanks into uncertain marks where the parts free of dirt look like one.

    Dirt darkens the middle of a mark, and the whole then looks more like a blank. Here
    every spot has one small vote, so dirt only counts where it lies. The other way round is
    rare: dirt on a blank seldom has the outline of a mark.
    """
    flat = z.ravel()
    mark, blank = flat > UNSURE, flat < -UNSURE
    if min(mark.sum(), blank.sum()) <= raw.shape[-1]:
        return z
    votes = _spot_votes(raw.reshape(len(raw), N * N, -1).astype(float), mark, blank)

    # Rate the whole cell and each side of it: -1 is the usual blank, 1 the usual mark.
    down, right = np.indices((N, N)).reshape(2, -1) - N // 2
    rated = []
    center = votes[:, np.maximum(abs(down), abs(right)) <= CENTER].mean(axis=1)
    for part in (down >= -N, down <= -abs(right), down >= abs(right),
                 right <= -abs(down), right >= abs(down)):
        vote = votes[:, part].mean(axis=1)
        low, high = np.median(vote[blank]), np.median(vote[mark])
        if high <= low:
            return z
        rated.append(_less_shade((2 * (vote - low) / (high - low) - 1).reshape(z.shape), z <= 0))
    whole, sides = rated[0], np.min(rated[1:], axis=0)
    # Spots that sort many cells differently do not show the marks.
    if ((whole > 0) != (z > 0)).mean() > HALF_LIMIT:
        return z

    doubt = (z <= 0) & (whole > VOTE_DOUBT)
    turned = doubt & (whole > VOTE_MARK) & (sides > 0)
    # Edges can look unusual where the middle still shows a mark; that is only worth a doubt.
    low, high = np.median(center[blank]), np.median(center[mark])
    if high > low:
        middle = _less_shade((2 * (center - low) / (high - low) - 1).reshape(z.shape), z <= 0)
        doubt |= (z <= 0) & (z > -CENTER_SURE) & (center.reshape(z.shape) > 0) & (middle > 0)
    return np.where(turned, HALF_SURE, np.where(doubt, np.maximum(z, -HALF_SURE), z))


def _refit(score, stack, xs, ys, cell, axis, gap=None):
    """Refit one axis to where cells are clear-cut and vary; empty strips never vary."""
    along = stack.shape[axis]
    n = len(ys) if axis == 0 else len(xs)
    points = (np.arange(8 * n) + 0.5) * along / (8 * n) - 0.5
    grid = (xs, points) if axis == 0 else (points, ys)
    # Rate each point as part of the line it is nearest to.
    line = np.meshgrid(*(np.abs(np.subtract.outer(at, lines)).argmin(axis=1)
                         for at, lines in ((grid[1], ys), (grid[0], xs))), indexing="ij")
    line = [index.ravel() for index in line]
    z = np.clip(score(_patches(stack, *grid, cell), line), -1, 1).reshape(len(grid[1]), len(grid[0]))
    other = 1 - axis
    profile = np.abs(z).mean(axis=other) * z.std(axis=other)
    return _fit(np.interp(np.arange(along), points, profile), n, gap)


def _missed(score, stack, xs, ys, cell, share):
    """Places the grid leaves out that still hold marks: past a side, or in a wide gap."""
    found = []
    for lines, axis, names in ((xs, 1, ("left", "right", "a column gap")),
                               (ys, 0, ("top", "bottom", "a row gap"))):
        gaps = np.diff(lines)
        pitch = np.median(gaps)
        # Lines may sit in pairs, so the next gap is like the one before last.
        spots = [(names[0], lines[0] - min(gaps[1], WIDE * pitch), -1),
                 (names[1], lines[-1] + min(gaps[-2], WIDE * pitch), len(lines))]
        # A wide gap may hide one line or several.
        for i in np.nonzero(gaps > WIDE * pitch)[0]:
            count = max(1, round(gaps[i] / pitch) - 1)
            spots += [(names[2], lines[i] + gaps[i] * (j + 1) / (count + 1), i + j + 1)
                      for j in range(count)]
        for name, place, index in spots:
            for at in (place - 0.2 * cell, place, place + 0.2 * cell):
                if not 0.25 * cell <= at <= stack.shape[axis] - 1 - 0.25 * cell:
                    continue
                patches = _patches(stack, *((xs, [at]) if axis == 0 else ([at], ys)), cell)
                along = np.arange(len(patches))
                z = score(patches, (index, along) if axis == 0 else (along, index))
                # Ground lines have a few contacts of their own, so ask for half the usual share.
                if (z > UNSURE).mean() >= 0.5 * share and name not in found:
                    found.append(name)
    return found


def _close_gap(stack, best, cell):
    """Move the grid by one line where a real one was left in a wide gap beside a strap.

    The gap must have room for two lines: a strap has few marks of its own, so one as full
    as the others, one pitch from its neighbor, belongs to the array. An extra line past the
    far side took its place.
    """
    quality, z, xs, ys, oddness, missed = best
    for axis, lines, name in ((1, xs, "a column gap"), (0, ys, "a row gap")):
        gaps = np.diff(lines)
        pitch = np.median(gaps)
        wide = np.nonzero(gaps > HIDES * pitch)[0]
        if name not in missed or len(wide) != 1:
            continue
        i = wide[0] + 1
        for moved in (np.r_[lines[:i], lines[i] - pitch, lines[i:-1]],
                      np.r_[lines[1:i], lines[i - 1] + pitch, lines[i:]]):
            new_xs, new_ys = (moved, ys) if axis else (xs, moved)
            found = _classify_lines(_patches(stack, new_xs, new_ys, cell), z.shape)
            if found is None or _quality(found[1]) < _quality(z) - LINE_COST:
                continue
            # A strap full of contacts looks the same, so still report marks left out past a side.
            left = _missed(found[2], stack, new_xs, new_ys, cell, (found[1] > 0).mean())
            if name not in left:
                return quality, found[1], new_xs, new_ys, found[3], left
    return best


def _lone(marks, axis):
    """Share of runs along an axis that are one cell long, for marks or blanks, whichever has fewer."""
    lines = marks if axis else marks.T
    shares = []
    for kind in (lines, ~lines):
        starts = kind[:, 1:-1] & ~kind[:, :-2]
        shares.append((starts & ~kind[:, 2:]).sum() / max(1, starts.sum()))
    return min(shares)


def _step_half(stack, best, cell):
    """Move the grid by half a cell where it lies on the edges between cells.

    There every mark darkens two cells, so hardly any run of blanks is one cell long.
    """
    _, z, xs, ys, _, _ = best
    for axis, lines in ((1, xs), (0, ys)):
        if _lone(z > 0, axis) >= LONE:
            continue
        found = []
        half = np.median(np.diff(lines)) / 2
        for moved in (lines - half, lines + half):
            if moved[0] < 0 or moved[-1] > stack.shape[axis] - 1:
                continue
            new_xs, new_ys = (moved, ys) if axis else (xs, moved)
            result = _classify_lines(_patches(stack, new_xs, new_ys, cell), z.shape)
            if result is None or _lone(result[1] > 0, axis) < LONE_AGAIN:
                continue
            left = _missed(result[2], stack, new_xs, new_ys, cell, (result[1] > 0).mean())
            found.append((len(left), -_quality(result[1]), result[1], new_xs, new_ys, result[3], left))
        if found:
            # The right one of the two leaves no line of marks out.
            _, quality, *rest = min(found, key=lambda one: one[:2])
            return -quality, *rest
    return best


def _find_grid(stack, rows, cols, cell, column_gap=None, row_gap=None):
    """Return (quality, confidence, column x, row y, oddness, missed) of the best grid, or None."""
    h, w = stack.shape[:2]
    contrast, odd = stack[..., -1], stack[..., -2]

    def distinct(profiles, n, gap=None):
        found = []
        for profile in profiles:
            at = _fit(profile, n, gap)
            if all(np.abs(at - other).max() > 0.12 * cell for other in found):
                found.append(at)
        return found

    tries = []
    for ys in distinct([np.maximum(contrast, 0).std(axis=1), np.maximum(-contrast, 0).std(axis=1),
                        contrast.std(axis=1), odd.mean(axis=1)], rows, row_gap):
        reach = int(0.2 * cell)
        near = np.unique(np.clip(ys.astype(int)[:, None] + np.arange(-reach, reach + 1), 0, h - 1))
        band = contrast[near]
        for xs in distinct([np.maximum(band, 0).mean(axis=0), np.maximum(-band, 0).mean(axis=0),
                            -np.abs(np.gradient(band, axis=1)).mean(axis=0),
                            band.std(axis=0), odd[near].mean(axis=0)], cols, column_gap):
            result = _classify_lines(_patches(stack, xs, ys, cell), (rows, cols))
            if result:
                tries.append((_quality(result[1]), result[2], xs, ys))
    tries.sort(key=lambda t: -t[0])
    best = None
    for _, score, xs, ys in tries[:3]:
        for _ in range(3):
            new_xs = _refit(score, stack, xs, ys, cell, 1, column_gap)
            new_ys = _refit(score, stack, new_xs, ys, cell, 0, row_gap)
            moved = max(np.abs(new_xs - xs).max(), np.abs(new_ys - ys).max())
            xs, ys = new_xs, new_ys
            result = _classify_lines(_patches(stack, xs, ys, cell), (rows, cols))
            if result is None:
                break
            spread, z, score, oddness = result
            quality = _quality(z)
            missed = _missed(score, stack, xs, ys, cell, (z > 0).mean())
            quality -= sum(GAP_MISSED if "gap" in place else SIDE_MISSED for place in missed)
            if best is None or quality > best[0]:
                best = (quality, z, xs, ys, oddness, missed)
            if moved < 0.15 * cell:
                break
    return best


def read_bits(image, rows, cols, column_gap=None, row_gap=None):
    """Read a rows x cols array filling the image.

    Returns (confidence, column x, row y, oddness, missed); confidence > 0 means a
    mark, and missed lists places where the grid leaves marks out.
    Several ways of finding the grid are tried. The one kept separates the cells
    most cleanly while every column varies.
    """
    if min(rows, cols) < 4:
        raise ValueError("at least 4 rows and 4 columns are needed")
    for name, gap in (("--column-gap", column_gap), ("--row-gap", row_gap)):
        if gap and not 1 <= gap[1] <= gap[0]:
            raise ValueError(f"{name} needs 1 <= FIRST <= EVERY")
    h, w = image.shape[:2]
    cell = min(w / cols, h / rows)
    if cell > MAX_CELL:
        factor = MAX_CELL / cell
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        z, xs, ys, odd, missed = read_bits(small, rows, cols, column_gap, row_gap)
        return z, (xs + 0.5) / factor - 0.5, (ys + 0.5) / factor - 0.5, odd, missed
    stack = _features(image, cell)
    best = _find_grid(stack, rows, cols, cell, column_gap, row_gap)

    # Local contrast brings out marks that fade, but can also make a grid half a cell off
    # look clean, so it has to be clearly better.
    if best is None or best[0] < CLEAR:
        sharper = _by_plane(np.dstack([_local_contrast(image, cell), stack]))
        found = _find_grid(sharper, rows, cols, cell, column_gap, row_gap)
        if found and (best is None or found[0] > best[0] + LOCAL_GAIN):
            best, stack = found, sharper
    if best is None:
        raise ValueError("the cells do not fall into two kinds; is the box right?")
    _, z, xs, ys, oddness, missed = _step_half(stack, _close_gap(stack, best, cell), cell)
    raw = _patches(stack, xs, ys, cell)
    z = _check_halves(raw, _outvote_dirt(raw, _relearn(raw, z)))
    return _add_outlines(image, xs, ys, z), xs, ys, oddness, missed


def _outlines(image, cell):
    """How sharply each color changes, as an image: dirt that hides the shade of a mark leaves its rim."""
    soft = cv2.GaussianBlur(image, (0, 0), max(0.6, 0.12 * cell)).astype(np.float32)
    slopes = [cv2.Sobel(soft, cv2.CV_32F, *way) for way in ((1, 0), (0, 1))]
    return np.clip(np.sqrt(slopes[0] ** 2 + slopes[1] ** 2), 0, 255).astype(np.uint8)


def _add_outlines(image, xs, ys, z):
    """Turn doubtful blanks into uncertain marks where the outlines alone show one.

    Marks are only ever added: dirt hides marks far more often than it makes them, so
    averaging both reads, or letting them vote, loses more than it finds.
    """
    cell = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    try:
        seen, _ = _read_placed(_outlines(image, cell), xs, ys, cell)
    except ValueError:
        return z

    # Outlines that sort many cells differently show something else than the marks.
    if ((seen > 0) == (z > 0)).mean() < OUTLINE_ALIKE:
        return z
    added = (z <= 0) & (z > -UNSURE) & (seen > OUTLINE_MARK)
    return np.where(added, HALF_SURE, z)


def read_on_grid(image, xs, ys):
    """Read cells whose places are known from another photo; returns (confidence, oddness)."""
    cell = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    if cell > MAX_CELL:
        factor = MAX_CELL / cell
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        return read_on_grid(small, (xs + 0.5) * factor - 0.5, (ys + 0.5) * factor - 0.5)
    z, oddness = _read_placed(image, xs, ys, cell)
    return _add_outlines(image, xs, ys, z), oddness


def _read_placed(image, xs, ys, cell):
    """Read cells of known places and size from the photo as it is."""
    best = None
    plain = _features(image, cell)
    for sharpen in (False, True):
        stack = _by_plane(np.dstack([_local_contrast(image, cell), plain])) if sharpen else plain
        raw = _patches(stack, xs, ys, cell)
        found = _classify_lines(raw, (len(ys), len(xs)))
        if found and (best is None or _quality(found[1]) > best[0] + LOCAL_GAIN):
            best = _quality(found[1]), raw, found[1], found[3]
        if best and best[0] >= CLEAR:
            break
    if best is None:
        raise ValueError("the cells do not fall into two kinds")
    _, raw, z, oddness = best
    return _check_halves(raw, _outvote_dirt(raw, _relearn(raw, z))), oddness


def _slope(response, limit=MAX_SLOPE):
    """Shift per px across the image that makes the column sums sharpest, and those sums."""
    h, w = response.shape
    count = min(STRIPS, h)
    strips = np.array([strip.mean(axis=0) for strip in np.array_split(response, count)])
    middle = ((np.arange(count) + 0.5) / count - 0.5) * h
    at = np.arange(w)
    best = (-1.0, 0.0, None)
    step = 0.5 / h                      # half a px from top to bottom
    for slope in np.arange(-limit, limit + step, step):
        profile = np.mean([np.interp(at + slope * m, at, s) for m, s in zip(middle, strips)], axis=0)
        if profile.var() > best[0]:
            best = (profile.var(), slope, profile)
    return best[1], best[2]


def _chain(profile, n, gaps):
    """Place n contacts on a profile, one pitch apart or, with gaps, now and then further."""
    length = len(profile)
    # Stitching blurs some stretches, so rate each line against its neighbourhood.
    near = EVEN_OUT * length / n
    p = profile - cv2.GaussianBlur(profile[None], (0, 0), near)[0]
    p /= np.sqrt(cv2.GaussianBlur(p[None] ** 2, (0, 0), near)[0]) + 1e-3 * p.std() + 1e-9
    p = np.tanh(p)
    # The pitch repeats most strongly; gaps can only make it shorter than the mean.
    lags = np.arange(int((0.6 if gaps else 0.85) * length / n), int(1.05 * length / n) + 2)
    pitch = lags[np.argmax([(p[lag:] * p[:-lag]).mean() for lag in lags])]
    slack = max(1, round(STEP_SLACK * pitch))
    steps = np.arange(pitch - slack, (GAP_MAX * pitch if gaps else pitch + slack) + 1)
    cost = np.where(steps > pitch + slack, GAP_COST, 0.0)

    # Best total for each place of the last contact, adding one contact at a time.
    total, back = p.copy(), []
    for _ in range(n - 1):
        padded = np.r_[np.full(steps[-1], -np.inf), total]
        options = np.stack([padded[steps[-1] - s:][:length] - c for s, c in zip(steps, cost)])
        choice = options.argmax(axis=0)
        back.append(steps[choice])
        total = options[choice, np.arange(length)] + p
    at = int(total.argmax())
    if not np.isfinite(total[at]):
        raise ValueError("could not fit that many rows or columns; check --rows, --cols, --box")
    path = [at]
    for step in back[::-1]:
        at -= int(step[at])
        path.append(at)
    return np.array(path[::-1], float), float(pitch)


def _sample(image, x, y):
    return cv2.remap(image, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _track(response, x, y, pitch, start):
    """Follow contacts through a stitched photo, block by block, outward from row start."""
    rows, cols = x.shape
    row_blocks = np.array_split(np.arange(rows), max(1, rows // DRIFT_BLOCK[0]))
    col_blocks = np.array_split(np.arange(cols), max(1, cols // DRIFT_BLOCK[1]))
    reach = np.linspace(-PAIR_DRIFT, PAIR_DRIFT, N) * pitch
    moves = np.array([(a, b) for a in reach for b in reach])
    cost = 0.1 * response.std() * (moves ** 2).sum(axis=1) / pitch ** 2
    shift = np.full((len(row_blocks), len(col_blocks), 2), np.nan)
    first = min(range(len(row_blocks)), key=lambda i: abs(row_blocks[i].mean() - start))
    order = sorted(np.ndindex(shift.shape[:2]), key=lambda b: (abs(b[0] - first), b))
    for i, j in order:
        # Start from where the neighbours already ended up.
        near = shift[max(0, i - 1):i + 2, max(0, j - 1):j + 2].reshape(-1, 2)
        near = near[~np.isnan(near[:, 0])]
        guess = np.median(near, axis=0) if len(near) else np.zeros(2)
        block = np.ix_(row_blocks[i], col_blocks[j])
        # A coarse search first, then a finer one around its best place.
        for step in (1, 2 / (N - 1)):
            at = guess + moves * step
            seen = _sample(response, x[block].ravel() + at[:, :1], y[block].ravel() + at[:, 1:])
            guess = at[(seen.mean(axis=1) - cost * step ** 2).argmax()]
        shift[i, j] = guess

    # Blend the shifts from block to block.
    down = np.interp(np.arange(rows), [b.mean() for b in row_blocks], np.arange(len(row_blocks)))
    along = np.interp(np.arange(cols), [b.mean() for b in col_blocks], np.arange(len(col_blocks)))
    along, down = np.meshgrid(along, down)
    return (x + _sample(shift[..., 0].astype(np.float32), along, down),
            y + _sample(shift[..., 1].astype(np.float32), along, down))


def _contacts(response, rows, cols):
    """Find a rows x cols grid of contacts. Returns x and y of each, and both pitches."""
    h, w = response.shape
    # Columns come from the band of rows where they are sharpest; elsewhere they may drift.
    size = max(1, round(h * min(1.0, BAND / rows)))
    bands = [(*_slope(response[top:top + size]), top) for top in range(0, h - size + 1, max(1, size // 2))]
    lean, across, top = max(bands, key=lambda b: b[1].var())
    middle = top + size / 2
    fall, _ = _slope(response.T)
    xs, pitch_x = _chain(across, cols, gaps=True)

    # Wires around the array run along rows too, so look only for spots at those columns.
    x, y = np.meshgrid(xs, np.arange(h))
    x, y = x + lean * (y - middle), y + fall * (x - w / 2)
    beside = (_sample(response, x - pitch_x / 2, y) + _sample(response, x + pitch_x / 2, y)) / 2
    ys, pitch_y = _chain((_sample(response, x, y) - beside).mean(axis=1), rows, gaps=False)
    x, y = np.meshgrid(xs, ys)
    x, y = x + lean * (y - middle), y + fall * (x - w / 2)
    x, y = _track(response, x, y, pitch_x, np.abs(ys - middle).argmin())
    return x, y, pitch_x, pitch_y


def _missed_contacts(response, x, y):
    """Sides where a further row or column of contacts lies just past the grid."""
    h, w = response.shape
    usual = np.median(_sample(response, x, y))
    half_x, half_y = np.median(np.diff(x, axis=1)) / 2, np.median(np.diff(y, axis=0)) / 2
    found = []
    for name, near, far in (("left", np.s_[:, 0], np.s_[:, 1]), ("right", np.s_[:, -1], np.s_[:, -2]),
                            ("top", np.s_[0], np.s_[1]), ("bottom", np.s_[-1], np.s_[-2])):
        at_x, at_y = 2 * x[near] - x[far], 2 * y[near] - y[far]
        inside = (at_x >= 0) & (at_x <= w - 1) & (at_y >= 0) & (at_y <= h - 1)
        if inside.mean() < 0.5:
            continue
        at_x, at_y = at_x[inside][None], at_y[inside][None]
        # A wire along this side is as strong between the contacts; a contact is not.
        aside, away = (0, half_y) if name in ("left", "right") else (half_x, 0)
        seen = _sample(response, at_x, at_y) - (_sample(response, at_x - aside, at_y - away)
                                                + _sample(response, at_x + aside, at_y + away)) / 2
        if np.median(seen) > 0.5 * usual:
            found.append(name)
    return found


def read_pairs(image, rows, cols):
    """Read an array whose contacts each serve the bit above and the bit below.

    There are rows / 2 + 1 rows of contacts; the outer halves of the first and last
    hold no bits. Returns the same as read_bits, with the middle of each bit's row
    and column as its position.
    """
    if rows < 4 or rows % 2 or cols < 4:
        raise ValueError("--pairs needs an even number of rows, at least 4, and 4 columns")
    h, w = image.shape[:2]
    if min(w / cols, h / (rows // 2 + 1)) < 4:
        raise ValueError("too few pixels per cell; at least 4 are needed")
    if w / cols > PAIR_CELL:
        factor = PAIR_CELL * cols / w
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        z, xs, ys, odd, missed = read_pairs(small, rows, cols)
        return z, (xs + 0.5) / factor - 0.5, (ys + 0.5) / factor - 0.5, odd, missed

    # Contacts are dark spots; keep detail of about their size.
    cell = w / cols
    pixels = image.astype(np.float32)
    green = pixels[..., 1]
    spots = cv2.GaussianBlur(green, (0, 0), 0.35 * cell) - cv2.GaussianBlur(green, (0, 0), 0.17 * cell)
    x, y, pitch_x, pitch_y = _contacts(spots, rows // 2 + 1, cols)
    stack = pixels - cv2.GaussianBlur(pixels, (0, 0), 3 * cell)
    stack = np.dstack([stack, stack.sum(axis=2)])

    aside = np.linspace(-0.6, 0.6, N) * pitch_x
    sides = []
    for side, at in ((1, slice(0, -1)), (-1, slice(1, None))):
        # Even bit rows lie below their contact, odd ones above the next.
        away = side * np.linspace(0, 0.75, N) * pitch_y
        px = (x[at][:, None, :, None] + aside).repeat(N, axis=1).reshape(-1, cols * N)
        py = (y[at][:, None, :, None] + away[:, None, None]).repeat(N, axis=3).reshape(-1, cols * N)
        raw = np.dstack([_sample(stack[..., k], px, py) for k in range(stack.shape[2])])
        raw = raw.reshape(rows // 2, N, cols, N, -1).transpose(0, 2, 1, 3, 4).reshape(-1, N, N, 4)
        sides.append(raw - np.median(raw, axis=0))

    # Both sides are the same shape mirrored, so what one side finds must also sort the other.
    # Start from each side in turn and keep the pair that separates best.
    shape = (rows // 2, cols)
    pairs = []
    for lead in (0, 1):
        one = _classify(sides[lead], shape)
        two = one and _classify(sides[1 - lead], shape, one[2](sides[1 - lead]))
        if two:
            pairs.append((one, two) if lead == 0 else (two, one))
    if not pairs:
        raise ValueError("the cells do not fall into two kinds; is the box right?")
    found = min(pairs, key=lambda pair: pair[0][0] + pair[1][0])
    z, oddness = np.empty((rows, cols)), np.empty((rows, cols))
    for k, result in enumerate(found):
        z[k::2], oddness[k::2] = result[1], result[3]

    # A mark must look alike above and below a contact; the rarer kind is the mark.
    looks = [raw[found[k][1].ravel() > 0].mean(axis=0) - raw[found[k][1].ravel() < 0].mean(axis=0)
             for k, raw in enumerate(sides)]
    if (looks[0] * looks[1]).sum() < 0:
        z[1::2] *= -1
    if (z > 0).mean() > 0.5:
        z *= -1
    bit_y = np.empty((rows, cols))
    bit_y[0::2], bit_y[1::2] = y[:-1] + 0.4 * pitch_y, y[1:] - 0.4 * pitch_y
    return z, x[:-1].repeat(2, axis=0), bit_y, oddness, _missed_contacts(spots, x, y)


def read_sides(image, rows, cols):
    """Read an array whose contacts each serve the bit to the left and the bit to the right.

    A place where both are blank has no contact. So the contacts are read first, then the
    sides of those that are there. Returns the same as read_bits.
    """
    if rows < 4 or cols % 2 or cols < 8:
        raise ValueError("--sides needs at least 4 rows and an even number of columns, at least 8")
    h, w = image.shape[:2]
    cell = min(2 * w / cols, h / rows)
    if cell > PAIR_CELL:
        factor = PAIR_CELL / cell
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        z, xs, ys, odd, missed = read_sides(small, rows, cols)
        return z, (xs + 0.5) / factor - 0.5, (ys + 0.5) / factor - 0.5, odd, missed
    spots, xs, ys, spot_odd, missed = read_bits(image, rows, cols // 2)
    pitch = float(np.median(np.diff(xs))), float(np.median(np.diff(ys)))
    pixels = cv2.GaussianBlur(image.astype(np.float32), (0, 0), SIDE_BLUR * pitch[1])
    stack = np.dstack([pixels, pixels.sum(axis=2)])
    x, y = np.meshgrid(xs, ys)

    # Fold the left side onto the right one: they are mirror images.
    away, tall = np.meshgrid(np.linspace(0, 0.5, N) * pitch[0], np.linspace(-SIDE_TALL, SIDE_TALL, N) * pitch[1])

    def split(marks):
        """Sort the sides of these places in two.

        Returns (idle, spread, confidence, oddness, marks, patches), or None; idle is the share
        of places that serve neither side.
        """
        folded = []
        for side in (-1, 1):
            px, py = x[marks][:, None] + side * away.ravel(), y[marks][:, None] + tall.ravel()
            raw = np.stack([_sample(stack[..., k], px, py) for k in range(stack.shape[2])], axis=-1)
            folded.append((raw - np.median(raw, axis=0)).reshape(-1, N, N, stack.shape[2]))
        raw = np.concatenate(folded)
        found = _classify(raw, (2, int(marks.sum())))
        if found is None:
            return None
        spread, sure, _, side_odd = found
        # A contact that serves neither side makes no sense, which tells marks from blanks.
        if (sure < 0).all(axis=0).sum() > (sure > 0).all(axis=0).sum():
            sure = -sure
        # A grid between the contacts sees all or none of the marks on one side.
        share = (sure > 0).mean(axis=1)
        if min(share.min(), 1 - share.max()) < SIDE_IDLE:
            return None
        return (sure < 0).all(axis=0).mean(), spread, sure, side_odd, marks, raw

    # Contacts may outnumber the empty places, so both are tried as contacts.
    splits = [found for found in (split(spots > 0), split(spots < 0)) if found]
    idle, _, sure, side_odd, marks, raw = min(splits, key=lambda found: found[:2], default=(1,) + (None,) * 5)
    if idle > SIDE_IDLE:
        raise ValueError("too many contacts serve neither side; is this --sides, and are --box, --rows "
                         "and --cols right?")
    sure = _relearn(raw, sure)

    # Doubt about the contact is doubt about both its bits.
    z = -np.abs(spots).repeat(2, axis=1)
    odd = spot_odd.repeat(2, axis=1)
    for k in (0, 1):
        z[:, k::2][marks] = np.sign(sure[k]) * np.minimum(np.abs(sure[k]), np.abs(spots[marks]))
        odd[:, k::2][marks] = np.maximum(odd[:, k::2][marks], side_odd[k])
    bit_x = (xs[:, None] + np.array([-0.25, 0.25]) * pitch[0]).ravel()
    return z, bit_x, ys, odd, missed


def verilog(words, width, note):
    """A synchronous ROM holding the given integers."""
    depth = len(words)
    bits = max(1, (depth - 1).bit_length())
    digits = (width + 3) // 4
    lines = [f"// {line}" for line in note] + [
        "module die2rom (",
        "    input  wire clk,",
        f"    input  wire [{bits - 1}:0] addr,",
        f"    output reg  [{width - 1}:0] data",
        ");",
        "    always @(posedge clk)",
        "        case (addr)",
    ]
    lines += [f"            {bits}'d{i}: data <= {width}'h{word:0{digits}x};"
              for i, word in enumerate(words)]
    lines += [f"            default: data <= {width}'d0;", "        endcase", "endmodule", ""]
    return "\n".join(lines)


def _grid(xs, ys):
    """Position of every cell, from one x per column and y per row or already per cell."""
    return (xs, ys) if np.ndim(xs) == 2 else np.meshgrid(xs, ys)


def bank_grid(boxes):
    """Sort boxes into rows and columns of banks: a list of rows, each a list of boxes."""
    boxes = [tuple(int(v) for v in box) for box in boxes]
    for i, (x, y, w, h) in enumerate(boxes):
        for x2, y2, w2, h2 in boxes[:i]:
            if x < x2 + w2 and x2 < x + w and y < y2 + h2 and y2 < y + h:
                raise ValueError("the banks overlap")

    # A bank belongs to the row whose first bank spans its middle.
    lines = []
    for box in sorted(boxes, key=lambda b: b[1]):
        middle = box[1] + box[3] / 2
        line = next((row for row in lines if row[0][1] <= middle < row[0][1] + row[0][3]), None)
        if line is None:
            lines.append([box])
        else:
            line.append(box)
    lines = [sorted(line) for line in lines]
    if len({len(line) for line in lines}) > 1:
        raise ValueError("every row of banks needs the same number of banks")
    for line in lines[1:]:
        if any(not top[0] <= box[0] + box[2] / 2 < top[0] + top[2] for top, box in zip(lines[0], line)):
            raise ValueError("the banks do not line up in rows and columns")
    return lines


def _edges(image, cell):
    """Strength of upright and level edges. Unlike color, it survives thin-film shades."""
    soft = cv2.GaussianBlur(image, (0, 0), max(0.6, 0.04 * cell)).astype(np.float32)
    slopes = [np.sqrt((cv2.Sobel(soft, cv2.CV_32F, *way) ** 2).sum(axis=2)) for way in ((1, 0), (0, 1))]
    return cv2.GaussianBlur(np.dstack(slopes), (0, 0), max(0.6, 0.08 * cell))


def _mark_look(edges, z, xs, ys):
    """How the edges of marks differ from those of blanks, as an N x N patch."""
    pitch = [np.median(np.abs(np.diff(at, axis=axis))) for at, axis in ((xs, 1), (ys, 0))]
    offsets = np.linspace(-0.5, 0.5, N)
    px = (xs[:, None, :, None] + offsets * pitch[0]).repeat(N, axis=1)
    py = (ys[:, None, :, None] + offsets[:, None, None] * pitch[1]).repeat(N, axis=3)
    rows, cols = xs.shape
    patches = _sample(edges, px.reshape(-1, cols * N), py.reshape(-1, cols * N))
    patches = patches.reshape(rows, N, cols, N, -1).transpose(0, 2, 1, 3, 4)
    look = patches[z > 0].mean(axis=0) - patches[z <= 0].mean(axis=0)
    return look / (np.linalg.norm(look) + 1e-9)


def _align_banks(looks, z):
    """Give marks the same sign in every bank; the rarer kind over all banks is the mark.

    A bank by itself takes its rarer kind for the mark, which is wrong where most bits
    are set. Banks may be mirrored, so the look of a mark is compared in every flip.
    Also returns how alike marks look in the two least alike banks, 1 being the same.
    """
    first = int(np.argmax([_quality(bank) for bank in z]))
    likeness = [max(((looks[first] * np.flip(look, axes)).sum() for axes in ((), 0, 1, (0, 1))), key=abs)
                for look in looks]
    z = [-bank if alike < 0 else bank for alike, bank in zip(likeness, z)]
    if np.mean([(bank > 0).mean() for bank in z]) > 0.5:
        z = [-bank for bank in z]
    return z, float(min(np.abs(likeness)))


def _bank_shift(lead, other, reach):
    """How far, in px, the edges of another bank lie from those of the leading one, as (x, y)."""
    shift = []
    for axis in (0, 1):
        size = min(lead.shape[1 - axis], other.shape[1 - axis])
        a, b = (edges.mean(axis=axis)[:size] for edges in (lead, other))
        a, b = (line - cv2.blur(line, (1, 4 * reach + 1)) for line in (a, b))
        a, b = a / (np.linalg.norm(a, axis=0) + 1e-9), b / (np.linalg.norm(b, axis=0) + 1e-9)
        tries = np.arange(-min(reach, size // 4), min(reach, size // 4) + 1)
        fit = [(a[max(0, -k):size - max(0, k)] * b[max(0, k):size + min(0, k)]).sum() for k in tries]
        shift.append(int(tries[np.argmax(fit)]))
    return shift


def _read_pooled(crops, found, rows, cols, across):
    """Read all banks on the grid of one of them and sort their cells together.

    Banks repeat one design, so a bank that is hard to read gains from the others.
    Returns the parts of read_bits per bank, or None.
    """
    quality = [_quality(bank[0]) for bank in found]
    shape = (rows * (len(crops) // across), cols * across)

    def join(parts):
        """Even out each bank's own shade and contrast, then lay the banks side by side."""
        parts = [part.reshape(rows, cols, N, N, -1) for part in parts]
        parts = [(part - part.mean(axis=(0, 1))) / (part.std(axis=(0, 1)).mean(axis=(0, 1)) + 1e-3)
                 for part in parts]
        lines = [np.concatenate(parts[i:i + across], axis=1) for i in range(0, len(parts), across)]
        return np.concatenate(lines).reshape(shape[0] * shape[1], N, N, -1)

    best = None
    for lead in np.argsort(quality)[::-1][:LEADS]:
        _, xs, ys, _, missed = found[lead]
        cell = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
        factor = min(1.0, MAX_CELL / cell)
        small = [cv2.resize(crop, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA) for crop in crops]
        edges = [_edges(crop, cell * factor) for crop in small]
        shifts = [_bank_shift(edges[lead], other, int(0.6 * cell * factor)) for other in edges]
        grids = [((xs + 0.5) * factor - 0.5 + dx, (ys + 0.5) * factor - 0.5 + dy) for dx, dy in shifts]
        for stacks in (edges, [_features(crop, cell * factor) for crop in small]):
            raw = join([_patches(stack, *grid, cell * factor) for stack, grid in zip(stacks, grids)])
            result = _classify_lines(raw, shape)
            if result and (best is None or _quality(result[1]) > best[0]):
                best = (_quality(result[1]), raw, result, missed,
                        [(xs + dx / factor, ys + dy / factor) for dx, dy in shifts])
    if best is None:
        return None
    _, raw, (_, z, _, oddness), missed, grids = best
    z = _check_halves(raw, z)
    places = [np.s_[r:r + rows, c:c + cols] for r in range(0, shape[0], rows) for c in range(0, shape[1], cols)]
    return [(z[place], *grid, oddness[place], missed) for place, grid in zip(places, grids)]


def read_banks(image, boxes, rows, cols, column_gap=None, pairs=False, sides=False, row_gap=None):
    """Read banks of rows x cols bits each and join them as they lie on the die.

    Returns the same as read_bits, with a position per cell, then the quality of each
    bank from top left to bottom right and how alike marks look in the banks.
    """
    grid = bank_grid(boxes)
    flat = [box for line in grid for box in line]
    crops = [image[y:y + h, x:x + w] for x, y, w, h in flat]
    found = []
    for i, crop in enumerate(crops):
        try:
            found.append(read_pairs(crop, rows, cols) if pairs else read_sides(crop, rows, cols) if sides else
                         read_bits(crop, rows, cols, column_gap, row_gap))
        except ValueError as error:
            raise ValueError(f"bank {i + 1}: {error}" if len(flat) > 1 else str(error)) from error

    def align(found):
        """Compare what marks look like; bits below a shared contact mirror the ones above it."""
        looks, step = [], 2 if pairs else 1
        for crop, (z, xs, ys, *_) in zip(crops, found):
            xs, ys = (at[::step] for at in _grid(xs, ys))
            looks.append(_mark_look(_edges(crop, np.median(np.diff(xs, axis=1))), z[::step], xs, ys))
        return _align_banks(looks, [bank[0] for bank in found])

    z, alike = [found[0][0]], 1.0
    if len(flat) > 1 and sides:
        # The contacts themselves tell marks from blanks there, in each bank.
        z = [bank[0] for bank in found]
    elif len(flat) > 1:
        z, alike = align(found)
        # Banks whose marks look different were hardly all read right, so read them as one too.
        pooled = None if alike >= SAME or pairs else _read_pooled(crops, found, rows, cols, len(grid[0]))
        if pooled:
            _, joint = align(pooled)
            if joint > alike:
                found, z, alike = pooled, [bank[0] for bank in pooled], joint
    across, down = [], []
    for (_, xs, ys, *_), (x, y, _, _) in zip(found, flat):
        xs, ys = _grid(xs, ys)
        across.append(xs + x)
        down.append(ys + y)

    def join(parts):
        width = len(grid[0])
        return np.block([parts[i:i + width] for i in range(0, len(parts), width)])

    missed = [f"bank {i + 1}: {place}" if len(flat) > 1 else place
              for i, bank in enumerate(found) for place in bank[4]]
    return (join(z), join(across), join(down), join([bank[3] for bank in found]), missed,
            [_quality(bank) for bank in z], alike)


def flatten(image, corners):
    """Cut out the array between four corners and straighten it.

    corners are (x, y) of the outer edge, clockwise from the top left as the array is to
    be read, so that a tilted, turned or skewed photo comes out upright.
    """
    quad = np.array(corners, np.float32).reshape(4, 2)
    h, w = image.shape[:2]
    if (quad < 0).any() or (quad > (w, h)).any():
        raise ValueError(f"--corners must lie inside the {w} x {h} image")
    # Clockwise corners of a proper four-sided shape all turn the same way.
    sides = np.roll(quad, -1, axis=0) - quad
    after = np.roll(sides, -1, axis=0)
    if (sides[:, 0] * after[:, 1] - sides[:, 1] * after[:, 0] <= 0).any():
        raise ValueError("--corners must go clockwise from the top left corner")
    top, right, bottom, left = np.hypot(*sides.T)
    w, h = round(float(top + bottom) / 2), round(float(left + right) / 2)
    upright = np.array([(0, 0), (w, 0), (w, h), (0, h)], np.float32)
    # Corners mark edges of pixels, but OpenCV counts from their centers.
    matrix = cv2.getPerspectiveTransform(quad - 0.5, upright - 0.5)
    return cv2.warpPerspective(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def flatten_banks(image, corners):
    """Straighten banks that each have their own corners and set them side by side.

    Returns (image, boxes of the banks in it), laid out as the banks lie on the die.
    """
    quads = np.array(corners, np.float32).reshape(-1, 4, 2)
    flat = [flatten(image, quad) for quad in quads]
    # Turn the centers the way the first bank is read, so that its rows run across.
    across = quads[0, 1] - quads[0, 0]
    x, y = across / np.hypot(*across)
    centers = quads.mean(axis=1) @ np.array([[x, -y], [y, x]])
    lying = [(round(float(cx - bank.shape[1] / 2)), round(float(cy - bank.shape[0] / 2)), *bank.shape[1::-1])
             for (cx, cy), bank in zip(centers, flat)]
    bank_grid(lying)
    left, top = min(b[0] for b in lying), min(b[1] for b in lying)
    boxes = [(bx - left, by - top, w, h) for bx, by, w, h in lying]
    canvas = np.zeros((max(b[1] + b[3] for b in boxes), max(b[0] + b[2] for b in boxes), 3), np.uint8)
    for (bx, by, w, h), bank in zip(boxes, flat):
        canvas[by:by + h, bx:bx + w] = bank
    return canvas, boxes


def _read_also(image, box, xs, ys, path, place, column_gap, pairs, row_gap=None):
    """Read another photo of the array: (confidence, oddness), NaN for cells it does not show.

    place is its own box or corners, or empty to line it up with the first photo.
    """
    other = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if other is None:
        raise ValueError(f"cannot read image: {path}")
    if len(place) == 4:
        x, y, w, h = place
        place = [x, y, x + w, y, x + w, y + h, x, y + h]
    if place:
        other = flatten(other, place)
        z, _, _, oddness, _ = (read_pairs(other, len(ys), len(xs)) if pairs else
                               read_bits(other, len(ys), len(xs), column_gap, row_gap))
        return z, oddness
    matrix = combine.align(image, other)
    if matrix is None:
        raise ValueError(f"{path} does not line up with the first photo; give its box or corners")
    # Only the array matters from here on.
    x, y, w, h = box
    brought, seen = combine.bring(other, matrix @ np.array([[1, 0, x], [0, 1, y], [0, 0, 1.0]]), (w, h))
    if pairs:
        # Shared contacts are found as a whole, so all of them must be in view.
        if seen.mean() < IN_VIEW:
            raise ValueError(f"{path} must show the whole array with --pairs")
        z, new_xs, new_ys, oddness, _ = read_pairs(brought, len(ys), len(xs))
        # Its grid may have started a line off; the places tell by how many.
        down, right = (int(round(np.median(new - old) * (len(old) - 1) / (old[-1] - old[0])))
                       for new, old in ((new_ys.mean(axis=1), ys - y), (new_xs.mean(axis=0), xs - x)))
        return combine.slide(z, down, right), combine.slide(oddness, down, right)
    xs, ys = xs - x, ys - y
    z, oddness = np.full((2, len(ys), len(xs)), np.nan)
    part = combine.in_view(seen, xs, ys)
    if part is None:
        raise ValueError(f"{path} shows too little of the array")
    r0, r1, c0, c1 = part
    # Cut to the cells in view, so that what lies outside does not count.
    pitch = np.median(np.diff(xs)), np.median(np.diff(ys))
    left, top = max(0, int(xs[c0] - pitch[0])), max(0, int(ys[r0] - pitch[1]))
    right, bottom = int(xs[c1 - 1] + pitch[0]) + 2, int(ys[r1 - 1] + pitch[1]) + 2
    z[r0:r1, c0:c1], oddness[r0:r1, c0:c1] = read_on_grid(
        brought[top:bottom, left:right], xs[c0:c1] - left, ys[r0:r1] - top)
    return z, oddness


def _tilt(image, rows, cols):
    """How many cells a line leaves its row or column by, from one side to the other."""
    h, w = image.shape[:2]
    slope = abs(np.tan(np.radians(pipeline.estimate_tilt(image))))
    return round(float(max(slope * w * rows / h, slope * h * cols / w)), 1)


def _overlay(image, z, doubt, xs, ys):
    """Draw what was read: cyan = mark, black = blank, magenta = unsure."""
    xs, ys = _grid(xs, ys)
    pitch = min(np.median(np.diff(xs, axis=1)), np.median(np.diff(ys, axis=0)))
    scale = max(1, min(4, round(24 / pitch)))
    radius = max(2, round(0.12 * pitch * scale))
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for (r, c), x in np.ndenumerate(xs):
        color = ((255, 0, 255) if doubt[r, c] else
                 (255, 255, 0) if z[r, c] > 0 else (0, 0, 0))
        cv2.circle(out, (round(x * scale), round(ys[r, c] * scale)), radius, color, -1)
    return out


def read_rom(image_path, out_dir, rows, cols, box=None, invert=False, layout="raw",
             column_gap=None, known=None, pairs=False, dump=None, corners=None, also=(), parity=None,
             sides=False, row_gap=None):
    # Check the known words and the array size before the slow read.
    if layout == "solve" and not known:
        raise ValueError("--layout solve needs --known")
    constraints = parse_known(known) if layout == "solve" else None
    if dump and layout == "solve":
        raise ValueError("--dump needs a fixed order, not --layout solve")
    dump = parse_dump(*dump) if dump else None
    if corners and box:
        raise ValueError("give either --corners or --box")
    if any(len(place) not in (0, 4, 8) for _, *place in also):
        raise ValueError("--also takes a photo and nothing, its box (4 numbers) or its corners (8)")
    # One set of corners is a list of 8 numbers, several are a list of such lists.
    many = corners is not None and len(np.ravel(corners)) > 8
    if also and (many or np.ndim(box) == 2 and len(box) > 1):
        raise ValueError("--also does not work with several banks")
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    if many:
        image, box = flatten_banks(image, corners)
    elif corners:
        image = flatten(image, corners)
    # One box or several; each holds rows x cols bits.
    boxes = [box] if box is not None and np.ndim(box) == 1 else box
    grid = bank_grid(boxes) if boxes else [[None]]
    bank_rows, bank_cols = rows, cols
    rows, cols = rows * len(grid), cols * len(grid[0])
    parity = parse_parity(*parity, (rows, cols)) if parity else None
    if layout in CHIP_LAYOUTS:
        CHIP_LAYOUTS[layout][0](np.zeros((rows, cols), bool))
    if layout in PAIR_LAYOUTS and not pairs:
        raise ValueError(f"the {layout} layout needs --pairs")
    row_gap = row_gap or LAYOUT_ROW_GAPS.get(layout)
    if pairs and (column_gap or row_gap):
        raise ValueError("--column-gap and --row-gap do not apply to --pairs, which finds gaps itself")
    if sides and (pairs or also or column_gap or row_gap):
        raise ValueError("--sides does not work with --pairs, --also, --column-gap or --row-gap")
    h, w = image.shape[:2]
    boxes = [bank for line in grid for bank in line] if boxes else [(0, 0, w, h)]
    for x, y, bw, bh in boxes:
        if min(x, y) < 0 or min(bw, bh) < 1 or x + bw > w or y + bh > h:
            raise ValueError(f"--box must lie inside the {w} x {h} image")
    z, across, down, oddness, missed, bank_quality, alike = read_banks(
        image, boxes, bank_rows, bank_cols, column_gap, pairs, sides, row_gap)
    # Blank columns do not show where the ground lines are, but the layout may tell.
    blank = (z > 0).mean(axis=0) < BLANK
    if not (column_gap or sides) and len(boxes) == 1 and layout in LAYOUT_GAPS and (
            blank.mean() > MANY_BLANK or "a column gap" in missed):
        again = read_banks(image, boxes, bank_rows, bank_cols, LAYOUT_GAPS[layout], row_gap=row_gap)
        # Marks left in a gap may only be a strap, so then the clearer read wins.
        if blank.mean() > MANY_BLANK or again[5][0] > bank_quality[0]:
            column_gap = LAYOUT_GAPS[layout]
            z, across, down, oddness, missed, bank_quality, alike = again
            blank = (z > 0).mean(axis=0) < BLANK
    # A strap between rows, read as a row, pushes the last row out of the grid.
    if missed and not (row_gap or pairs or sides) and len(boxes) == 1 and layout in SOME_ROW_GAPS:
        again = read_banks(image, boxes, bank_rows, bank_cols, column_gap, row_gap=SOME_ROW_GAPS[layout])
        if again[5][0] > bank_quality[0]:
            row_gap = SOME_ROW_GAPS[layout]
            z, across, down, oddness, missed, bank_quality, alike = again
            blank = (z > 0).mean(axis=0) < BLANK
    # Other photos show cells that dust or blur hides in this one.
    reads, photos = [(z, oddness)], []
    for path, *place in also:
        found = _read_also(image, boxes[0], across.mean(axis=0), down.mean(axis=1), path, place, column_gap, pairs,
                           row_gap)
        # Which of the two kinds is the mark may come out the other way round in part of an array.
        if combine.agreement(z, -found[0]) >= combine.SAME_BITS:
            found = -found[0], found[1]
        same = combine.agreement(z, found[0])
        photos.append({"image": str(path), "cells_seen": int(np.isfinite(found[0]).sum()),
                       "agreement": round(same, 3), "used": same >= combine.SAME_BITS})
        if photos[-1]["used"]:
            reads.append(found)
    z, oddness, differ = combine.surest(reads)
    x, y = min(b[0] for b in boxes), min(b[1] for b in boxes)
    bw, bh = max(b[0] + b[2] for b in boxes) - x, max(b[1] + b[3] for b in boxes) - y
    bits = (z > 0) ^ invert
    doubt = (np.abs(z) < UNSURE) | (oddness > ODD) | differ

    # Parity gives away single misread bits; what it leaves open is uncertain, what it settles is not.
    read, flips = bits, None
    if parity:
        chance = repair_parity(bits, z, oddness, parity)
        bits = bits ^ (chance > 0.5)
        doubt = np.minimum(chance, 1 - chance) > PARITY_DOUBT
    settled = bits
    unsure = np.argwhere(doubt)

    # Search the misread bits that a known dump gives away.
    if dump:
        unclear, odd = UNSURE / (np.abs(z) + 1e-9), oddness / ODD
        flips = repair_bits(bits, np.maximum(unclear, odd), layout, dump, (unclear, odd, odd + (unclear > 1)))
        if flips:
            bits = bits.copy()
            bits[tuple(np.transpose(flips))] ^= True
    verified = "Not verified against the chip." if flips is None else (
        f"Its checksums match a known dump, after {len(flips)} changed bits.")

    note = [f"die2rom ROM contents, read from a photo. {verified}",
            f"{rows} x {cols} cells, {len(unsure)} uncertain (see rom.json).",
            f"A visible mark reads as {0 if invert else 1}."]
    if layout in CHIP_LAYOUTS:
        reorder, width = CHIP_LAYOUTS[layout]
        data = _to_file(bits, layout)
        note.append(f"Address = program order ({layout}).")
        words = [int(v) for v in reorder(bits)]
    elif layout == "solve":
        found = solve_layout(bits, constraints)
        data = found[0]["words"].astype(np.uint8).tobytes()
        note.append(f"Address order matched to known words: {found[0]['layout']} "
                    "(zorrom's names); check the other candidates in rom.json.")
        words, width = [int(v) for v in data], WORD_BITS
    else:
        data = _to_file(bits, layout)
        note.append("Address = physical row, top first; leftmost column is the top bit.")
        words, width = [int("".join("01"[int(b)] for b in row), 2) for row in bits], cols

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rom_bits.txt").write_text(
        "\n".join("".join("01"[int(b)] for b in row) for row in bits) + "\n")
    (out_dir / "rom.bin").write_bytes(data)
    (out_dir / "rom.v").write_text(verilog(words, width, note))
    cv2.imwrite(str(out_dir / "rom_overlay.png"), _overlay(
        image[y:y + bh, x:x + bw], z, doubt, across - x, down - y))
    report = {
        "image": str(image_path), "box_xywh": [x, y, bw, bh], "rows": rows, "cols": cols,
        "banks": [len(grid), len(grid[0])], "boxes_xywh": [list(b) for b in boxes],
        "bank_quality": [round(q, 2) for q in bank_quality], "banks_alike": round(alike, 2),
        "layout": layout, "pairs": pairs, "sides": sides, "column_gap": list(column_gap) if column_gap else None,
        "row_gap": list(row_gap) if row_gap else None,
        "mark_reads_as": 0 if invert else 1,
        "share_of_marks": round(float((z > 0).mean()), 4),
        "marks_missed": missed,
        "quality": round(_quality(z), 2),
        "blank_columns": int(blank.sum()),
        "blank_edge": bool(blank[::bank_cols].any() or blank[bank_cols - 1::bank_cols].any()),
        "uncertain_count": len(unsure),
        "uncertain": [{"row": int(r), "col": int(c), "read": int(settled[r, c]),
                       "confidence": round(abs(float(z[r, c])), 2),
                       "oddness": round(float(oddness[r, c]), 1)} for r, c in unsure],
        "column_x": [round(float(v), 1) for v in across.mean(axis=0)],
        "row_y": [round(float(v), 1) for v in down.mean(axis=1)],
    }
    if corners:
        # Positions are then in px of the straightened array.
        report["corners_xy"] = np.array(corners).reshape((-1, 4, 2) if many else (4, 2)).tolist()
    elif len(boxes) == 1 and not pairs:
        report["tilt"] = _tilt(image[y:y + bh, x:x + bw], rows, cols)
    if also:
        report["also"] = photos
        report["photos_disagree"] = int(differ.sum())
    if layout in CODE_LAYOUTS:
        report["code_check"] = _check_code(bits)
    if parity:
        odd, count, axis = parity
        words = (bits if axis == "rows" else bits.T).reshape(count, -1)
        report["parity_failed"] = int((words.sum(axis=0) % 2 != odd).sum())
        report["parity_words"] = words.shape[1]
        report["parity_repaired"] = [{"row": int(r), "col": int(c), "read": int(read[r, c])}
                                     for r, c in np.argwhere(settled != read)]
    if dump:
        report["matches_dump"] = flips is not None
        report["repaired"] = [{"row": r, "col": c, "read": int(settled[r, c]), "now": int(bits[r, c])}
                              for r, c in flips or []]
        report["sha1"] = hashlib.sha1(data).hexdigest()
    if layout == "solve":
        report.update({
            "solved_layout": found[0]["layout"],
            "exact_matches": sum(c["exact"] for c in found),
            "candidates": [{"layout": c["layout"], "score": round(c["score"], 4)}
                           for c in found[:SOLVE_LIST]],
        })
    (out_dir / "rom.json").write_text(json.dumps(report, indent=2))
    return bits, z, report


def main():
    p = argparse.ArgumentParser(description="Read mask ROM bits from a die photo")
    p.add_argument("image", type=Path)
    p.add_argument("--rows", type=int, required=True, help="rows of bits in the array, or in each bank")
    p.add_argument("--cols", type=int, required=True, help="columns of bits, without ground lines")
    p.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"), action="append",
                   help="the array in source px, cut to within a cell (default: whole image); give one "
                        "--box per bank if the array is split, and the banks are joined as they lie")
    p.add_argument("--corners", type=int, nargs=8, action="append",
                   metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
                   help="instead of --box, for a tilted photo: the four corners of the array, "
                        "clockwise from the top left as it is read; give one --corners per bank if it is split")
    p.add_argument("--also", nargs="+", action="append", default=[], metavar=("PHOTO", "PLACE"),
                   help="another photo of the same ROM, however tilted, whole or in part; each cell is "
                        "taken from the photo that shows it best. If it does not line up by itself, "
                        "give its box (X Y W H) or corners after it")
    p.add_argument("--column-gap", type=int, nargs=2, metavar=("EVERY", "FIRST"),
                   help="where ground lines sit, if known: an extra gap every EVERY columns, the "
                        "first after FIRST (16 8 on the TMS1000; default: found from the photo)")
    p.add_argument("--row-gap", type=int, nargs=2, metavar=("EVERY", "FIRST"),
                   help="the same for rows, where ground lines run across the array")
    p.add_argument("--out", type=Path, default=Path("die2rom_out"))
    p.add_argument("--invert", action="store_true", help="read a mark as 0 instead of 1")
    p.add_argument("--layout", choices=["raw", *CHIP_LAYOUTS, "solve"], default="raw",
                   help="raw: one word per physical row; tms1000 (also TMS1100), tms1000c, "
                        "tms1400 (also TMS1470, TMS1670), tms1700, tms0980 (also TMS1980, "
                        "TMS0270; 9 bit), myk82 (with --pairs), ucom4, d8041, dmg, msp430, "
                        "mk51, hp35, z8611, mcs6530, kr3600, tms0800 (with --invert), "
                        "tmc0430, tms6125, tmc0350 (count their straps in --cols), pic7040: address order; "
                        "solve: find the byte order from --known")
    p.add_argument("--pairs", action="store_true",
                   help="each contact serves the bit above it and the bit below it (MYK-82); "
                        "count guard columns in --cols")
    p.add_argument("--sides", action="store_true",
                   help="each contact serves the bit to its left and the bit to its right, and is left out "
                        "where both are blank (NEC V20 microcode)")
    p.add_argument("--known", metavar="WORDS",
                   help="known bytes for --layout solve, comma separated: VALUE, ADDR:VALUE or "
                        "ADDR:VALUE:MASK (e.g. 0x31,0x10:0x80:0x80)")
    p.add_argument("--dump", nargs=2, metavar=("CRC", "SHA1"),
                   help="checksums of a known dump, as MAME lists them: search for the few misread "
                        "bits that make rom.bin match")
    p.add_argument("--parity", nargs=3, metavar=("KIND", "BITS", "AXIS"),
                   help="for words with a parity bit: odd or even, the bits per word with that bit, and "
                        "rows or cols, whichever is split into one block per bit; corrects misread bits")
    p.add_argument("--ledger", type=Path, metavar="FILE",
                   help="list of photos already processed (CSV): stop if this one is in it, else add it")
    p.add_argument("--again", action="store_true", help="read the photo even if --ledger lists it")
    args = p.parse_args()
    try:
        # Known photos are told by hash, before the slow read.
        past = ledger.lookup(args.ledger, args.image) if args.ledger and args.image.is_file() else []
        if past and not args.again:
            p.error(f"already processed ({ledger.describe(past)}); --again reads it anyway")
        _, _, report = read_rom(args.image, args.out, args.rows, args.cols, args.box,
                                args.invert, args.layout, args.column_gap, args.known, args.pairs,
                                args.dump, args.corners,
                                [(path, *map(int, place)) for path, *place in args.also], args.parity,
                                args.sides, args.row_gap)
    except ValueError as error:
        p.error(str(error))
    if args.ledger:
        ledger.add(args.ledger, args.image, "read", rom=f"{args.out.resolve().name}/rom.bin",
                   rom_sha1=ledger.file_sha1(args.out / "rom.bin"))
    total = report["rows"] * report["cols"]
    print(f"read {total} bits, {report['uncertain_count']} uncertain; "
          f"check {args.out / 'rom_overlay.png'}")
    for photo in report.get("also", []):
        print(f"{photo['image']}: {photo['cells_seen']} cells seen, {photo['agreement']:.1%} agree")
        if not photo["used"]:
            print("warning: that is too little for a photo of the same ROM, so it was not used")
    if report["marks_missed"]:
        print(f"warning: the grid leaves out marks ({', '.join(report['marks_missed'])}); "
              "check --rows, --cols and --box")
    poor = [str(i + 1) for i, quality in enumerate(report["bank_quality"]) if quality < POOR]
    if len(report["bank_quality"]) > 1 and poor:
        print(f"warning: bank {', '.join(poor)} (from top left) does not split cleanly")
    if report["banks_alike"] < ALIKE:
        print("warning: marks do not look alike in all banks, so some may be misread or inverted")
    if EVEN < report["share_of_marks"] < 1 - EVEN:
        print("warning: about as many marks as blanks, so either may have been taken for the mark; "
              "all bits may need to be turned over (--invert)")
    if report["quality"] < POOR:
        print("warning: the cells do not split cleanly in every row and column, so the bits may show "
              "the wiring and not the marks")
    if report["blank_columns"] > MANY_BLANK * report["cols"] and not (
            report["column_gap"] or args.pairs or args.sides):
        print("warning: many columns are nearly blank, so the ground lines may be misplaced and "
              "whole columns shifted; set --column-gap if you know the layout")
    elif report["blank_edge"] and not (report["column_gap"] or args.pairs or args.sides):
        print("warning: the first or last column is nearly blank, so the grid may start one column "
              "off; trim margins with --box")
    if args.layout == "solve":
        print(f"layout: {report['solved_layout']}, {report['exact_matches']} exact matches")
        if report["exact_matches"] != 1:
            print("warning: the known bytes do not pick out one layout; rom.bin holds the best "
                  "guess, and more --known bytes would settle it")
    if report.get("tilt", 0) >= TILTED:
        print(f"warning: the photo seems tilted by {report['tilt']} cells across the array; "
              "give its --corners instead of --box")
    for name, code in report.get("code_check", {}).items():
        if code["load_page"]:
            print(f"code check, {name}: {code['then_branch']:.0%} of {code['load_page']} load page "
                  "instructions are followed by a branch")
    if args.parity:
        print(f"parity: {len(report['parity_repaired'])} bits changed, {report['parity_failed']} of "
              f"{report['parity_words']} words still fail; two errors in a word go unseen")
    if args.dump:
        print(f"rom.bin matches the known dump; {len(report['repaired'])} bits changed, see rom.json"
              if report["matches_dump"] else
              "warning: rom.bin does not match the known dump, and no small set of changes makes it match")
    if report["uncertain_count"] > 0.05 * total:
        print("warning: many uncertain bits; the grid or the photo is probably not good enough")


if __name__ == "__main__":
    main()
