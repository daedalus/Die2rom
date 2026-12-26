"""Work out how a chip orders its ROM from one chip whose contents are known.

In nearly every mask ROM each address line flips some of the lines that pick the row and the
column. So the cell of an address is a start cell, moved by a fixed flip for each address bit
that is set. All data bits share the flips and differ only in where they start.

How alike a ROM is to itself after a flip does not depend on the start. So the flips are found
by comparing that likeness for the known contents and for the cells, and the starts afterwards.
The order found that way then reads other chips of the same family.
"""
import argparse
import json
from pathlib import Path

import numpy as np

SIZES = (32, 1 << 14)  # words a ROM may have; fewer prove little, more take too long
BEAMS = 50, 300        # sets of flips followed at a time; the wide search runs if the narrow one fails
WITNESSES = 16         # flips already placed that a further one is checked against
FINALISTS = 20         # sets of flips whose starts are looked for
FILLED = 32            # least words other than the commonest one; with fewer, chance matches reached 0.92
FOUND = 0.8            # least match (1 = every bit, 0 = chance); unrelated contents gave up to 0.76
RIVAL = 0.05           # another order that matches within this much is as good


class NoOrder(ValueError):
    """The contents do not fit the array in any order of this kind."""


def _walsh(values):
    """Walsh-Hadamard transform along the last axis, whose length is a power of two."""
    size, half = values.shape[-1], 1
    while half < size:
        pairs = values.reshape(*values.shape[:-1], -1, 2, half)
        low, high = pairs[..., 0, :], pairs[..., 1, :]
        values = np.stack([low + high, low - high], axis=-2).reshape(values.shape)
        half *= 2
    return values


def _unit(bits):
    """Bits as numbers of mean 0 and length 1 per data bit; all 0 where a data bit never changes."""
    values = bits.astype(float)
    values -= values.mean(axis=1, keepdims=True)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-9)


def _likeness(waves):
    """How alike each data bit is to itself after each flip, from the transforms.

    Which block holds which data bit is not known yet, so the values are sorted for each flip.
    """
    return np.sort(_walsh(waves ** 2) / waves.shape[1], axis=0)


def _basis(unusual):
    """Flips that tell most, in the order they are looked for; together they make up all others."""
    chosen, reached = [], np.zeros(1, int)
    for flip in np.argsort(-unusual, kind="stable"):
        if flip in reached:
            continue
        chosen.append(int(flip))
        reached = np.r_[reached, reached ^ flip]
        if len(reached) == len(unusual):
            break
    return chosen


def _flip_sets(cells, words, beam):
    """Likely flips of the cells for every flip of the address, best first, as rows of an array.

    cells and words are the likenesses of both. Flips are placed one by one, each checked
    against sums with those placed before, and the best sets are kept.
    """
    size = words.shape[1]
    # Misreads make every likeness weaker by the same share, so even that out first.
    low, high = np.sort(cells[:, 1:], axis=None), np.sort(words[:, 1:], axis=None)
    slope = np.cov(low, high)[0, 1] / max(low.var(), 1e-12)
    cells = np.c_[words[:, 0], (cells[:, 1:] - low.mean()) * slope + high.mean()].astype(np.float32)
    unusual = ((words - np.median(words, axis=1, keepdims=True)) ** 2).sum(axis=0)
    words = words.astype(np.float32)

    flips = np.arange(size)
    reached, images, costs = np.zeros(1, int), np.zeros((1, 1), int), np.zeros(1)
    for flip in _basis(unusual):
        # The most unusual sums tell most.
        near = np.argsort(-unusual[reached ^ flip], kind="stable")[:WITNESSES]
        wanted = words[:, reached[near] ^ flip]
        total = np.empty((len(images), size))
        for i, image in enumerate(images):
            total[i] = costs[i]
            for k, at in enumerate(image[near]):
                total[i] += ((cells[:, at ^ flips] - wanted[:, k, None]) ** 2).sum(axis=0)
            total[i, image] = np.inf
        best = np.argpartition(total, min(beam, total.size) - 1, axis=None)[:beam]
        best = best[np.argsort(total.ravel()[best], kind="stable")]
        best = best[np.isfinite(total.ravel()[best])]
        parent, placed = np.unravel_index(best, total.shape)
        costs = total[parent, placed]
        images = np.concatenate([images[parent], images[parent] ^ placed[:, None]], axis=1)
        reached = np.r_[reached, reached ^ flip]
    return images[:, np.argsort(reached)]


def _starts(cell_waves, words, flips):
    """Place every data bit, given the flips: (match, [(block, start, inverted)], unsure data bits)."""
    count, size = words.shape
    # Under the right flips each data bit is its block, only shifted by the start. The transform of a
    # block in address order is its own one with the places swapped, so no block is transformed anew.
    lines = np.log2(size).round().astype(int)
    swapped = np.zeros(size, int)
    for i in range(lines):
        # Is the number of ones in place & flip odd?
        ones = np.arange(size) & flips[1 << i]
        for half in (16, 8, 4, 2, 1):
            ones ^= ones >> half
        swapped |= (ones & 1) << i
    waves = np.zeros_like(cell_waves)
    waves[:, swapped] = cell_waves
    match = _walsh(_walsh(words)[:, None] * waves[None]) / size
    strength = np.abs(match)
    peak = strength.max(axis=2)

    # Surest data bits first; each block serves one.
    places, free, total = [None] * count, peak.copy(), 0.0
    for _ in range(count):
        bit, block = np.unravel_index(free.argmax(), free.shape)
        shift = int(strength[bit, block].argmax())
        places[bit] = (int(block), int(flips[shift]), bool(match[bit, block, shift] < 0))
        total += peak[bit, block]
        free[bit], free[:, block] = -1, -1
    unsure = [bit for bit in range(count)
              if (strength[bit] > strength[bit, places[bit][0]].max() - RIVAL).sum() > 1]
    return total / count, places, unsure


def _splits(shape, width):
    """Ways to give each data bit an equal block of cells: (blocks down, across, steps down, across).

    Blocks lie side by side (step 1) or take turns, line by line (step = number of blocks).
    """
    rows, cols = shape
    for down in range(1, width + 1):
        across = width // down
        if down * across != width or rows % down or cols % across:
            continue
        sides = rows // down, cols // across
        # Each side is picked by address bits alone, so it is a power of two.
        if any(side & side - 1 for side in sides):
            continue
        for step_down in sorted({1, down}):
            for step_across in sorted({1, across}):
                yield down, across, step_down, step_across


def _block_cells(shape, split):
    """Row and column of every cell, as (block, row in block * columns + column in block)."""
    down, across, step_down, step_across = split
    high, wide = shape[0] // down, shape[1] // across
    block, cell = np.arange(down * across)[:, None], np.arange(high * wide)[None]
    row, col = cell // wide, cell % wide
    first_row = block // across * (high if step_down == 1 else 1)
    first_col = block % across * (wide if step_across == 1 else 1)
    return first_row + row * step_down, first_col + col * step_across


def _word_type(width):
    """How a word is stored in rom.bin: one, two or four bytes, high byte first."""
    return np.dtype("u1" if width <= 8 else ">u2" if width <= 16 else ">u4")


def words_from_file(data, width):
    """The words in a file laid out like rom.bin."""
    if not 1 <= width <= 32:
        raise ValueError("words must have 1 to 32 bits")
    kind = _word_type(width)
    if len(data) % kind.itemsize:
        raise ValueError(f"the contents do not split into words of {kind.itemsize} bytes")
    words = np.frombuffer(data, kind).astype(np.uint32)
    if width < 32 and (words >> width).any():
        raise ValueError(f"the contents have words of more than {width} bits")
    return words


def learn_order(bits, words, width):
    """Find the order in which the bits (rows x cols) hold these words.

    Returns the order as a dict that can be saved as JSON, with how well it matches and what
    stays open. Raises NoOrder if nothing matches.
    """
    bits, words = np.asarray(bits, bool), np.asarray(words)
    if bits.size != len(words) * width:
        raise ValueError(f"the array holds {bits.size} bits, but the contents {len(words)} words of {width} bits")
    size = len(words)
    if size & size - 1 or not SIZES[0] <= size <= SIZES[1]:
        raise ValueError(f"the number of words must be a power of two from {SIZES[0]} to {SIZES[1]}, not {size}")
    filled = size - np.unique(words, return_counts=True)[1].max()
    if filled < min(FILLED, size // 2 + 1):
        raise NoOrder(f"only {filled} words are not blank, too few to tell the order")
    known = _unit(words[None] >> np.arange(width)[:, None] & 1)
    wanted = _likeness(_walsh(known))
    for beam in BEAMS:
        found = []
        for split in _splits(bits.shape, width):
            waves = _walsh(_unit(bits[_block_cells(bits.shape, split)]))
            sets = _flip_sets(_likeness(waves), wanted, beam)[:FINALISTS]
            found += [(*_starts(waves, known, flips), flips, split) for flips in sets]
        best = max(found, key=lambda one: one[0])
        if best[0] >= FOUND:
            break
    match, places, unsure, flips, split = best
    if match < FOUND:
        raise NoOrder(f"no order found; the best one matches only {match:.2f}, where 1 is every bit and 0 is chance")

    # Contents that repeat fit in more than one way, and then only another chip can tell.
    rivals = sum(one[0] > match - RIVAL for one in found) - 1
    wide = bits.shape[1] // split[1]
    return {
        "rows": bits.shape[0], "cols": bits.shape[1], "word_bits": width,
        "split": list(split),
        "flips": [[int(flip) // wide, int(flip) % wide] for flip in flips[1 << np.arange(size.bit_length() - 1)]],
        "data_bits": [{"block": block, "start": [start // wide, start % wide], "inverted": inverted}
                      for block, start, inverted in places],
        "match": round(float(match), 3), "other_orders": int(rivals), "unsure_data_bits": unsure,
    }


def order_words(bits, order):
    """Reorder an array into words by an order that learn_order found."""
    shape = order["rows"], order["cols"]
    if bits.shape != shape:
        raise ValueError(f"this order needs {shape[0]} rows and {shape[1]} columns")
    row_of, col_of = _block_cells(shape, order["split"])
    wide = shape[1] // order["split"][1]
    # The cell of an address, before the start of each data bit is added.
    cell = np.zeros(1, int)
    for row, col in order["flips"]:
        cell = np.r_[cell, cell ^ (row * wide + col)]
    words = np.zeros(len(cell), np.uint32)
    for k, bit in enumerate(order["data_bits"]):
        at = cell ^ (bit["start"][0] * wide + bit["start"][1])
        value = bits[row_of[bit["block"]][at], col_of[bit["block"]][at]] ^ bit["inverted"]
        words |= value.astype(np.uint32) << np.uint32(k)
    return words


def load_order(path):
    """Read an order from a file and check that it takes every cell exactly once."""
    try:
        order = json.loads(Path(path).read_text())
        shape = order["rows"], order["cols"]
        width = order["word_bits"]
        fits = len(order["data_bits"]) == width and shape[0] * shape[1] == width << len(order["flips"])
        fits = fits and tuple(order["split"]) in set(_splits(shape, width))
        # Send each cell's number through the order, one binary digit at a time.
        cells = np.arange(shape[0] * shape[1]).reshape(shape) if fits else np.zeros((1, 1), int)
        plain = {**order, "data_bits": [{**bit, "inverted": False} for bit in order["data_bits"]]}
        number = sum((order_words(cells >> k & 1 > 0, plain)[:, None] >> np.arange(width) & 1).astype(int) << k
                     for k in range(cells.size.bit_length())) if fits else cells
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError(f"cannot read the order in {path}: {error}") from error
    if not fits or (np.sort(number, axis=None) != np.arange(cells.size)).any():
        raise ValueError(f"the order in {path} does not take every cell once")
    return order


def read_array(path):
    """The bits of a rom_bits.txt: one line of 0 and 1 per row."""
    rows = Path(path).read_text().split()
    if not rows or len({len(row) for row in rows}) > 1 or set("".join(rows)) - set("01"):
        raise ValueError(f"{path} does not hold equally long rows of 0 and 1")
    return np.array([[digit == "1" for digit in row] for row in rows])


def main():
    p = argparse.ArgumentParser(description="Learn a chip's address order from known contents, or use a learned one")
    commands = p.add_subparsers(dest="command", required=True)
    learn = commands.add_parser("learn", help="find the order from a read array and its contents")
    learn.add_argument("bits", type=Path, help="rom_bits.txt of the chip whose contents are known")
    learn.add_argument("contents", type=Path, help="its contents; words over 8 bits take 2 or 4 bytes, high byte first")
    learn.add_argument("--word-bits", type=int, default=8)
    learn.add_argument("--out", type=Path, required=True, help="order file to write (JSON)")
    use = commands.add_parser("apply", help="put another array in a learned order")
    use.add_argument("bits", type=Path, help="rom_bits.txt of a chip with the same array")
    use.add_argument("order", type=Path, help="order file written by learn")
    use.add_argument("--out", type=Path, required=True, help="contents to write, as rom.bin")
    args = p.parse_args()
    try:
        bits = read_array(args.bits)
        if args.command == "apply":
            order = load_order(args.order)
            args.out.write_bytes(order_words(bits, order).astype(_word_type(order["word_bits"])).tobytes())
            print(f"wrote {args.out}")
            return
        words = words_from_file(args.contents.read_bytes(), args.word_bits)
        order = learn_order(bits, words, args.word_bits)
    except (ValueError, OSError) as error:
        p.error(str(error))
    args.out.write_text(json.dumps(order, indent=2) + "\n")
    wrong = order_words(bits, order) ^ words
    print(f"wrote {args.out}; {sum(int(word).bit_count() for word in wrong)} of {bits.size} bits differ from the contents")
    if order["other_orders"] or order["unsure_data_bits"]:
        print("warning: the contents repeat or are partly blank, so other orders fit about as well; "
              "check the order on a second chip")


if __name__ == "__main__":
    main()
