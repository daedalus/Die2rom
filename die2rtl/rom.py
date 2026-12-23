"""Read the bits of a mask ROM from a die photo and write them as Verilog.

Works where each programmed cell shows a visible mark (a gate, contact or
implant). It reads marks, so what a mark means electrically is the user's call.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

N = 9                  # samples per patch side
PATTERNS = 30          # leading appearance patterns used to tell cells apart
UNSURE = 0.4           # |confidence| below this is reported; clean cells sit near 1
ODD = 4.0              # a cell this many times less typical than the median is suspect
DRIFT = 0.35           # cells may drift this far, in cells, from an even grid
MAX_CELL = 24          # px; photos with larger cells are reduced first
BLANK = 0.05            # a column with a smaller share of marks counts as nearly blank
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


# Known chip orders: how to reorder the bits, and the word width.
CHIP_LAYOUTS = {"tms1000": (tms1000_bytes, 8), "tms1400": (tms1400_bytes, 8),
                "tms1700": (tms1700_bytes, 8), "tms0980": (tms0980_words, 9)}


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


def _place(profile, n, gap=None):
    """Place n cells on a 1-D profile: an even pitch, plus an optional extra gap every
    2^k cells (ground lines), then a small smooth drift. gap = (every, first)
    fixes where the extra gaps are. Returns positions."""
    length = len(profile)
    p = (profile - profile.mean()) / max(float(profile.std()), 1e-9)
    padded = np.r_[p, p[-1]]           # rounding may step one past the end
    mean = length / n
    i = np.arange(n)
    starts = np.arange(0, 1.3 * mean, mean / 8)
    best = (-np.inf, None)
    groups = [(n, 0)] + [(2 ** e, k) for e in range(2, 12) if 2 ** e < n for k in range(2 ** e)]
    if gap:
        groups = [(gap[0], gap[0] - gap[1])]
    for group, k in groups:
        steps = (i + k) // group
        steps = steps - steps[0]
        for extra in (np.arange(0.15, 1.6, 0.15) if steps[-1] else [0.0]):
            pitch = length / (n + extra * steps[-1])
            pitches = np.arange(pitch * (1 - 1.6 / n), pitch * (1 + 0.6 / n), 0.15 * mean / n)
            base = np.outer(pitches, i + extra * steps)
            x = (base[None] + starts[:, None, None]).reshape(-1, n)
            x = x[x[:, -1] <= length - 1]
            if not len(x):
                continue
            value = padded[(x + 0.5).astype(np.int32)].mean(axis=1)
            # Leaving out a strong line just past either end counts against the fit.
            for beyond in (2 * x[:, 0] - x[:, 1], 2 * x[:, -1] - x[:, -2]):
                inside = (beyond >= 0) & (beyond <= length - 1)
                left_out = padded[(beyond.clip(0, length - 1) + 0.5).astype(np.int32)]
                value -= np.where(inside, left_out.clip(0), 0) / n
            j = int(value.argmax())
            # An extra gap has to earn its place, but by less than one missed line costs.
            total = value[j] - (0.3 / n if steps[-1] else 0)
            if total > best[0]:
                best = (total, x[j])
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
    channels = [cv2.remap(stack[..., k], *np.meshgrid(x, y), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE) for k in range(stack.shape[2])]
    out = np.stack(channels, axis=-1).reshape(len(ys), N, len(xs), N, -1)
    return out.transpose(0, 2, 1, 3, 4).reshape(len(ys) * len(xs), N, N, -1)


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
    return np.dstack([near, cv2.GaussianBlur(odd, (0, 0), max(0.6, 0.08 * cell)), contrast])


def _two_means(values):
    low, high = np.percentile(values, [10, 90])
    member = values > (low + high) / 2
    for _ in range(30):
        if member.all() or not member.any():
            break
        member = values > (values[member].mean() + values[~member].mean()) / 2
    return member


def _classify(stack, xs, ys, cell):
    """Split cells in two by appearance, without examples.

    Returns (spread, confidence, score, oddness): confidence is near +1 for marks and
    -1 for blanks, spread is how far cells stray from those, score rates new patches,
    and oddness is how unlike the rest of its own kind each cell looks (median 1).
    """
    raw = _patches(stack, xs, ys, cell)
    middle = raw[:, 3:6, 3:6, -1].mean(axis=(1, 2))
    raw = raw.reshape(len(raw), -1)
    mean, scale = raw.mean(axis=0), raw.std(axis=0) + 1e-3
    normal = (raw - mean) / scale
    _, axes = np.linalg.eigh(np.cov(normal.T))
    axes = axes[:, -PATTERNS:]
    x = normal @ axes
    best = None
    for seed in (middle, x[:, -1], x[:, -2]):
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
        if best is None or spread < best[0]:
            sign = 1 if member.mean() < 0.5 else -1        # take marks to be the minority

            def score(patches, w=axes @ weights, g=sign * gain, c=center):
                return g * ((patches.reshape(len(patches), -1) - mean) / scale @ w - c)

            best = (spread, sign * z.reshape(len(ys), len(xs)), score, member)
    if best is None:
        return None
    oddness = np.empty(len(x))
    for kind in (best[3], ~best[3]):
        away = ((x[kind] - np.median(x[kind], axis=0)) ** 2
                / (np.median(np.abs(x[kind] - np.median(x[kind], axis=0)), axis=0) ** 2 + 1e-9))
        oddness[kind] = np.sqrt(away.mean(axis=1))
        oddness[kind] /= np.median(oddness[kind])
    return (*best[:3], oddness.reshape(len(ys), len(xs)))


def _refit(score, stack, xs, ys, cell, axis, gap=None):
    """Refit one axis to where cells are clear-cut and vary; empty strips never vary."""
    along = stack.shape[axis]
    n = len(ys) if axis == 0 else len(xs)
    points = (np.arange(8 * n) + 0.5) * along / (8 * n) - 0.5
    grid = (xs, points) if axis == 0 else (points, ys)
    z = np.clip(score(_patches(stack, *grid, cell)), -1, 1).reshape(len(grid[1]), len(grid[0]))
    other = 1 - axis
    profile = np.abs(z).mean(axis=other) * z.std(axis=other)
    return _fit(np.interp(np.arange(along), points, profile), n, gap)


def _missed(score, stack, xs, ys, cell, share):
    """Places the grid leaves out that still hold marks: past a side, or in a wide gap."""
    found = []
    for lines, axis, names in ((xs, 1, ("left", "right", "a column gap")),
                               (ys, 0, ("top", "bottom", "a row gap"))):
        gaps = np.diff(lines)
        wide = np.nonzero(gaps > 1.5 * np.median(gaps))[0]
        spots = [(names[0], 2 * lines[0] - lines[1]), (names[1], 2 * lines[-1] - lines[-2])]
        spots += [(names[2], (lines[i] + lines[i + 1]) / 2) for i in wide]
        for name, line in spots:
            for at in (line - 0.2 * cell, line, line + 0.2 * cell):
                if not 0.25 * cell <= at <= stack.shape[axis] - 1 - 0.25 * cell:
                    continue
                z = score(_patches(stack, *((xs, [at]) if axis == 0 else ([at], ys)), cell))
                # Ground lines have a few contacts of their own, so ask for half the usual share.
                if (z > UNSURE).mean() >= 0.5 * share and name not in found:
                    found.append(name)
    return found


def read_bits(image, rows, cols, column_gap=None):
    """Read a rows x cols array filling the image.

    Returns (confidence, column x, row y, oddness, missed); confidence > 0 means a
    mark, and missed lists places where the grid leaves marks out.
    Several ways of finding the grid are tried. The one kept separates the cells
    most cleanly while every column varies.
    """
    if min(rows, cols) < 4:
        raise ValueError("at least 4 rows and 4 columns are needed")
    if column_gap and not 1 <= column_gap[1] <= column_gap[0]:
        raise ValueError("--column-gap needs 1 <= FIRST <= EVERY")
    h, w = image.shape[:2]
    cell = min(w / cols, h / rows)
    if cell > MAX_CELL:
        factor = MAX_CELL / cell
        small = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        z, xs, ys, odd, missed = read_bits(small, rows, cols, column_gap)
        return z, (xs + 0.5) / factor - 0.5, (ys + 0.5) / factor - 0.5, odd, missed
    stack = _features(image, cell)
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
                        contrast.std(axis=1), odd.mean(axis=1)], rows):
        reach = int(0.2 * cell)
        near = np.unique(np.clip(ys.astype(int)[:, None] + np.arange(-reach, reach + 1), 0, h - 1))
        band = contrast[near]
        for xs in distinct([np.maximum(band, 0).mean(axis=0), np.maximum(-band, 0).mean(axis=0),
                            -np.abs(np.gradient(band, axis=1)).mean(axis=0),
                            band.std(axis=0), odd[near].mean(axis=0)], cols, column_gap):
            result = _classify(stack, xs, ys, cell)
            if result:
                tries.append((result[0], result[2], xs, ys))
    tries.sort(key=lambda t: t[0])
    best = None
    for _, score, xs, ys in tries[:3]:
        for _ in range(3):
            new_xs = _refit(score, stack, xs, ys, cell, 1, column_gap)
            new_ys = _refit(score, stack, new_xs, ys, cell, 0)
            moved = max(np.abs(new_xs - xs).max(), np.abs(new_ys - ys).max())
            xs, ys = new_xs, new_ys
            result = _classify(stack, xs, ys, cell)
            if result is None:
                break
            spread, z, score, oddness = result
            bounded = np.clip(z, -1, 1)
            quality = (bounded.std(axis=0).mean() + bounded.std(axis=1).mean()) / 2 - spread
            missed = _missed(score, stack, xs, ys, cell, (z > 0).mean())
            quality -= 0.2 * len(missed)
            if best is None or quality > best[0]:
                best = (quality, z, xs, ys, oddness, missed)
            if moved < 0.15 * cell:
                break
    if best is None:
        raise ValueError("the cells do not fall into two kinds; is the box right?")
    return best[1:]


def verilog(words, width, note):
    """A synchronous ROM holding the given integers."""
    depth = len(words)
    bits = max(1, (depth - 1).bit_length())
    digits = (width + 3) // 4
    lines = [f"// {line}" for line in note] + [
        "module die2rtl_rom (",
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


def _overlay(image, z, doubt, xs, ys):
    """Draw what was read: cyan = mark, black = blank, magenta = unsure."""
    pitch = min(np.median(np.diff(xs)), np.median(np.diff(ys)))
    scale = max(1, min(4, round(24 / pitch)))
    radius = max(2, round(0.12 * pitch * scale))
    out = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            color = ((255, 0, 255) if doubt[r, c] else
                     (255, 255, 0) if z[r, c] > 0 else (0, 0, 0))
            cv2.circle(out, (round(x * scale), round(y * scale)), radius, color, -1)
    return out


def read_rom(image_path, out_dir, rows, cols, box=None, invert=False, layout="raw",
             column_gap=None, known=None):
    # Check the known words and the array size before the slow read.
    if layout == "solve" and not known:
        raise ValueError("--layout solve needs --known")
    constraints = parse_known(known) if layout == "solve" else None
    if layout in CHIP_LAYOUTS:
        CHIP_LAYOUTS[layout][0](np.zeros((rows, cols), bool))
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {image_path}")
    h, w = image.shape[:2]
    x, y, bw, bh = box or (0, 0, w, h)
    if min(x, y) < 0 or min(bw, bh) < 1 or x + bw > w or y + bh > h:
        raise ValueError(f"--box must lie inside the {w} x {h} image")
    crop = image[y:y + bh, x:x + bw]
    z, xs, ys, oddness, missed = read_bits(crop, rows, cols, column_gap)
    bits = (z > 0) ^ invert
    doubt = (np.abs(z) < UNSURE) | (oddness > ODD)
    unsure = np.argwhere(doubt)

    note = ["Die2RTL ROM contents, read from a photo. Not verified against the chip.",
            f"{rows} x {cols} cells, {len(unsure)} uncertain (see rom.json).",
            f"A visible mark reads as {0 if invert else 1}."]
    if layout in CHIP_LAYOUTS:
        reorder, width = CHIP_LAYOUTS[layout]
        data = reorder(bits)
        note.append(f"Address = chapter, page, program counter ({layout} order).")
        words = [int(v) for v in data]
        # Words wider than a byte take two bytes, high byte first, as in MAME's files.
        data = data if width == 8 else data.astype(">u2")
    elif layout == "solve":
        found = solve_layout(bits, constraints)
        data = found[0]["words"].astype(np.uint8)
        note.append(f"Address order matched to known words: {found[0]['layout']} "
                    "(zorrom's names); check the other candidates in rom.json.")
        words, width = [int(v) for v in data], WORD_BITS
    else:
        data = np.packbits(bits, axis=1)
        note.append("Address = physical row, top first; leftmost column is the top bit.")
        words, width = [int("".join("01"[int(b)] for b in row), 2) for row in bits], cols

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rom_bits.txt").write_text(
        "\n".join("".join("01"[int(b)] for b in row) for row in bits) + "\n")
    (out_dir / "rom.bin").write_bytes(data.tobytes())
    (out_dir / "rom.v").write_text(verilog(words, width, note))
    cv2.imwrite(str(out_dir / "rom_overlay.png"), _overlay(crop, z, doubt, xs, ys))
    blank = (z > 0).mean(axis=0) < BLANK
    report = {
        "image": str(image_path), "box_xywh": [x, y, bw, bh], "rows": rows, "cols": cols,
        "layout": layout, "mark_reads_as": 0 if invert else 1,
        "share_of_marks": round(float((z > 0).mean()), 4),
        "marks_missed": missed,
        "blank_columns": int(blank.sum()),
        "blank_edge": bool(blank[0] or blank[-1]),
        "uncertain_count": len(unsure),
        "uncertain": [{"row": int(r), "col": int(c), "read": int(bits[r, c]),
                       "confidence": round(abs(float(z[r, c])), 2),
                       "oddness": round(float(oddness[r, c]), 1)} for r, c in unsure],
        "column_x": [round(float(v) + x, 1) for v in xs],
        "row_y": [round(float(v) + y, 1) for v in ys],
    }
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
    p.add_argument("--rows", type=int, required=True, help="rows of bits in the array")
    p.add_argument("--cols", type=int, required=True, help="columns of bits, without ground lines")
    p.add_argument("--box", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                   help="the array in source px, cut to within a cell (default: whole image)")
    p.add_argument("--column-gap", type=int, nargs=2, metavar=("EVERY", "FIRST"),
                   help="where ground lines sit, if known: an extra gap every EVERY columns, the "
                        "first after FIRST (16 8 on the TMS1000; default: found from the photo)")
    p.add_argument("--out", type=Path, default=Path("die2rtl_rom"))
    p.add_argument("--invert", action="store_true", help="read a mark as 0 instead of 1")
    p.add_argument("--layout", choices=["raw", *CHIP_LAYOUTS, "solve"], default="raw",
                   help="raw: one word per physical row; tms1000 (also TMS1100), tms1400 (also "
                        "TMS1470, TMS1670), tms1700, tms0980 (also TMS1980, TMS0270; 9 bit): "
                        "address order; solve: find the byte order from --known")
    p.add_argument("--known", metavar="WORDS",
                   help="known bytes for --layout solve, comma separated: VALUE, ADDR:VALUE or "
                        "ADDR:VALUE:MASK (e.g. 0x31,0x10:0x80:0x80)")
    args = p.parse_args()
    try:
        _, _, report = read_rom(args.image, args.out, args.rows, args.cols, args.box,
                                args.invert, args.layout, args.column_gap, args.known)
    except ValueError as error:
        p.error(str(error))
    total = args.rows * args.cols
    print(f"read {total} bits, {report['uncertain_count']} uncertain; "
          f"check {args.out / 'rom_overlay.png'}")
    if report["marks_missed"]:
        print(f"warning: the grid leaves out marks ({', '.join(report['marks_missed'])}); "
              "check --rows, --cols and --box")
    if report["blank_columns"] > 0.1 * args.cols and not args.column_gap:
        print("warning: many columns are nearly blank, so the ground lines may be misplaced and "
              "whole columns shifted; set --column-gap if you know the layout")
    elif report["blank_edge"] and not args.column_gap:
        print("warning: the first or last column is nearly blank, so the grid may start one column "
              "off; trim margins with --box")
    if args.layout == "solve":
        print(f"layout: {report['solved_layout']}, {report['exact_matches']} exact matches")
        if report["exact_matches"] != 1:
            print("warning: the known bytes do not pick out one layout; rom.bin holds the best "
                  "guess, and more --known bytes would settle it")
    if report["uncertain_count"] > 0.05 * total:
        print("warning: many uncertain bits; the grid or the photo is probably not good enough")


if __name__ == "__main__":
    main()
