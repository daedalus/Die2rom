"""Look for well-known tables in the contents of a ROM, though some bits are misread.

A table that is found supports the order the ROM was read in, and shows which bits of it were
probably misread. The AES tables are made as in the fuzzer's sbox_integrity.py (MIT, same author).
"""
import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import rom

MAX_WRONG = 0.1       # share of a table's bits that may differ; beyond that it is another table
MAX_TELLING = 0.2     # the same as a share of its telling bits; a blank area differs in half of them
CHANCE = 1e-6         # false hits to expect in a file of random bits, all tables together
SHORTEST = 8          # bytes a table given by the user must have
BLOCK = 16            # entries compared before places that are out are dropped
LANES = (1, 2)        # tables may fill every byte, or every second one
SHOWN = 20            # differing bits listed per table, unless all are asked for

AES_POLY, AES_AFFINE = 0x11b, 0x63
# Generator, whether the lowest bit goes first, and bytes per entry.
CRCS = {"crc8_07": (0x07, False, 1), "crc8_31": (0x31, False, 1), "crc8_8c": (0x8c, True, 1),
        "crc16_1021": (0x1021, False, 2), "crc16_8408": (0x8408, True, 2),
        "crc16_8005": (0x8005, False, 2), "crc16_a001": (0xa001, True, 2),
        "crc32_04c11db7": (0x04c11db7, False, 4), "crc32_edb88320": (0xedb88320, True, 4)}
# One digit per entry, row by row as in FIPS 46-3.
DES_SBOXES = ("e4d12fb83a6c59070f74e2d1a6cb953841e8d62bfc973a50fc8249175b3ea06d",
              "f18e6b34972dc05a3d47f28ec01a69b50e7ba4d158c6932fd8a13f42b67c05e9",
              "a09e63f51dc7b428d709346a285ecbf1d6498f30b12c5ae71ad069874fe3b52c",
              "7de3069a1285bc4fd8b56f03472c1ae9a690cb7df13e52843f06a1d8945bc72e",
              "2c417ab6853fd0e9eb2c47d150fa3986421bad78f9c5630eb8c71e2d6f09a453",
              "c1af92680d34e75baf427c9561de0b389ef528c3704a1db6432c95fabe17608d",
              "4b2ef08d3c975a61d0b7491ae35c2f8614bdc37eaf6805926bd814a7950fe23c",
              "d2846fb1a93e50c71fd8a374c56b0e927b419ce206adf35821e74a8dfc90356b")
DES_PC1 = "39312921191109013a322a221a120a023b332b231b130b033c342c243f372f271f170f073e362e261e160e063d352d251d150d051c140c04"
DES_PC2 = "0e110b180105031c0f06150a17130c041a0810071b140d0229341f252f371e28332d21302c31273822352e2a32241d20"


class Hit(NamedTuple):
    """One table in a file."""

    table: str
    form: str              # how it is stored; empty if as published
    offset: int            # of its first byte
    size: int              # bits compared
    wrong: tuple           # (byte in the file, bit, value read) of every bit that differs


def _times(a, b):
    """Product in the field of AES."""
    out = 0
    while b:
        out ^= a * (b & 1)
        a, b = a << 1, b >> 1
        a ^= AES_POLY * (a >> 8)
    return out


def _aes_sbox():
    # 3 makes every element but 0, and its powers backwards are the inverses.
    powers = [1]
    while len(powers) < 255:
        powers.append(_times(powers[-1], 3))
    inverse = {0: 0, **{value: powers[-i % 255] for i, value in enumerate(powers)}}
    spread = [inverse[x] * 0x101 for x in range(256)]
    return [(v >> 8 ^ v >> 7 ^ v >> 6 ^ v >> 5 ^ v >> 4) & 0xff ^ AES_AFFINE for v in spread]


def _crc(generator, low_first, width):
    """The table that takes a CRC on by a byte."""
    bits, out = 8 * width, []
    for value in range(256):
        value <<= 0 if low_first else bits - 8
        for _ in range(8):
            if low_first:
                value = value >> 1 ^ generator * (value & 1)
            else:
                value = value << 1 ^ (generator | 1 << bits) * (value >> bits - 1)
        out.append(value)
    return out


def _root_bits(prime):
    """First 32 bits behind the point of a cube root, as SHA-256 uses them."""
    low, high = 0, prime << 32
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if middle ** 3 <= prime << 96 else (low, middle)
    return low & 0xffffffff


@lru_cache
def known_tables():
    """Every table that is looked for: {name: (entries, bytes per entry)}."""
    aes = _aes_sbox()
    primes = [n for n in range(2, 312) if all(n % k for k in range(2, n))]
    tables = {"aes": (aes, 1), "aes_inverse": ([aes.index(x) for x in range(256)], 1),
              "des_pc1": (list(bytes.fromhex(DES_PC1)), 1), "des_pc2": (list(bytes.fromhex(DES_PC2)), 1),
              "sha256": ([_root_bits(p) for p in primes], 4),
              "md5": ([int(abs(math.sin(i)) * 2 ** 32) for i in range(1, 65)], 4),
              "squares": ([x * x for x in range(256)], 2),
              "powers_of_ten": ([10 ** x for x in range(10)], 4),
              "hex_digits": (list(b"0123456789ABCDEF"), 1)}
    tables["des_ip"] = ([row + 1 - 8 * k for row in (57, 59, 61, 63, 56, 58, 60, 62) for k in range(8)], 1)
    for k, digits in enumerate(DES_SBOXES, 1):
        box = [int(digit, 16) for digit in digits]
        tables[f"des_s{k}"] = box, 1
        # Outer bits of the input pick the row, inner ones the column.
        tables[f"des_s{k}_by_input"] = [box[(x >> 4 & 2 | x & 1) * 16 + (x >> 1 & 15)] for x in range(64)], 1
    for form in ("", "_by_input"):
        tables[f"des_s1_to_s8{form}"] = [x for k in range(1, 9) for x in tables[f"des_s{k}{form}"][0]], 1
    return {**tables, **{name: (_crc(*crc), crc[2]) for name, crc in CRCS.items()}}


def _forms(entries, width):
    """Ways to store a table: (name, bytes)."""
    if width == 1:
        yield "", bytes(entries)
        return
    lanes = np.array([list(entry.to_bytes(width, "big")) for entry in entries], np.uint8)
    yield "high byte first", lanes.tobytes()
    yield "low byte first", lanes[:, ::-1].tobytes()
    # Small processors keep each byte of the entries in a table of its own.
    for k in range(width):
        yield f"byte {width - 1 - k} of each entry", lanes[:, k].tobytes()


def _telling_bits(table):
    """Bits that set a table apart from a blank area: twice those that differ from its nearest fill."""
    ones = np.unpackbits(table[:, None], axis=1).sum(axis=0)
    return int(2 * np.minimum(ones, len(table) - ones).sum())


@lru_cache
def _most_wrong(size, telling, tries):
    """Bits that may differ in a table of so many bits, for chance hits to stay rare; -1 if none may."""
    most = int(min(size * MAX_WRONG, telling * MAX_TELLING))
    total, limit = 0, 2 ** telling // int(tries / CHANCE)
    for wrong in range(most + 1):
        total += math.comb(telling, wrong)
        if total > limit:
            return wrong - 1
    return most


def _places(data, table, most):
    """Where the table starts with at most so many bits wrong, as it is or inverted: (start, wrong, inverted)."""
    ones = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1).astype(np.uint16)
    starts = np.arange(max(len(data) - len(table) + 1, 0))
    differ = np.zeros(len(starts), np.uint16)
    for i in range(0, len(table), BLOCK):
        block = table[i:i + BLOCK]
        whole = len(starts) == len(data) - len(table) + 1
        for k, value in enumerate(block, i):
            differ += ones[(data[k:k + len(starts)] if whole else data[starts + k]) ^ value]
        # Drop the places that are out already.
        keep = (differ <= most) | (8 * (i + len(block)) - differ.astype(int) <= most)
        starts, differ = starts[keep], differ[keep]
    size = 8 * len(table)
    return [(int(start), int(min(wrong, size - wrong)), bool(wrong > most))
            for start, wrong in zip(starts, differ.astype(int))]


def find_tables(data, tables=None):
    """Known tables in the bytes of a ROM, as a list of Hit by offset."""
    data = np.frombuffer(bytes(data), np.uint8)
    wanted = []
    for name, (entries, width) in (tables or known_tables()).items():
        for form, stored in _forms(entries, width):
            table = np.frombuffer(stored, np.uint8)
            turned = np.packbits(np.unpackbits(table[:, None], axis=1), axis=1, bitorder="little").ravel()
            wanted += [(name, form, "", table), (name, form, "bits in reverse order", turned)]
    tries = max(2 * len(data) * len(wanted) * len(LANES), 1)
    found = []
    for name, form, order, table in wanted:
        most = _most_wrong(8 * len(table), _telling_bits(table), tries)
        if most < 0:
            continue
        for step in LANES:
            for lane in range(step):
                for start, wrong, inverted in _places(data[lane::step], table, most):
                    how = ", ".join(filter(None, (form, order, "bits inverted" if inverted else "",
                                                  "in every second byte" if step > 1 else "")))
                    found.append((wrong, name, how, lane + step * start, step, ~table if inverted else table))

    # Where tables overlap, the one that explains most bits counts.
    taken, hits = np.zeros(len(data), bool), []
    for _, name, how, start, step, table in sorted(found, key=lambda one: (one[0] - 4 * len(one[5]), one[1:4])):
        places = start + step * np.arange(len(table))
        if taken[places].any():
            continue
        taken[places] = True
        wrong = tuple((int(places[i]), bit, int(data[places[i]] >> bit & 1))
                      for i in np.flatnonzero(data[places] != table) for bit in range(8)
                      if (data[places[i]] ^ table[i]) >> bit & 1)
        hits.append(Hit(name, how, start, 8 * len(table), wrong))
    return sorted(hits, key=lambda hit: hit.offset)


def _cells(path, size):
    """Cell of each bit of a rom.bin and the uncertain cells, by the rom.json beside it, or None."""
    report = path.with_name("rom.json")
    if path.name != "rom.bin" or not report.is_file():
        return None
    report = json.loads(report.read_text())
    if report["layout"] == "solve":
        return None
    cells = rom._file_cells((report["rows"], report["cols"]), report["layout"])
    if len(cells) != 8 * size:
        return None
    return cells, report["cols"], {(cell["row"], cell["col"]) for cell in report["uncertain"]}


def main():
    p = argparse.ArgumentParser(description="Look for well-known tables in ROM contents, misread bits allowed")
    p.add_argument("contents", type=Path, help="rom.bin; with its rom.json beside it, cells are given as well")
    p.add_argument("--table", type=Path, action="append", default=[], metavar="FILE",
                   help="look for the bytes in this file too, such as a piece of a related ROM")
    p.add_argument("--all", action="store_true", help=f"list every bit that differs, not just {SHOWN} per table")
    args = p.parse_args()
    try:
        data = args.contents.read_bytes()
        tables = dict(known_tables())
        for path in args.table:
            piece = path.read_bytes()
            if len(piece) < SHORTEST or len(set(piece)) == 1:
                raise ValueError(f"{path} needs at least {SHORTEST} bytes that are not all the same")
            tables[path.name] = list(piece), 1
        place = _cells(args.contents, len(data))
    except (OSError, ValueError, KeyError) as error:
        p.error(str(error))
    hits = find_tables(data, tables)
    for hit in hits:
        form = f" ({hit.form})" if hit.form else ""
        print(f"{hit.offset:#06x} {hit.table}{form}: {len(hit.wrong)} of {hit.size} bits differ")
        shown = hit.wrong if args.all else hit.wrong[:SHOWN]
        for byte, bit, value in shown:
            line = f"  {byte:#06x} bit {bit}: read {value}, table {1 - value}"
            if place:
                cells, cols, unsure = place
                row, col = divmod(int(cells[8 * byte + bit]), cols)
                line += f"; row {row}, column {col}{', uncertain' if (row, col) in unsure else ''}"
            print(line)
        if len(shown) < len(hit.wrong):
            print(f"  and {len(hit.wrong) - len(shown)} more (--all)")
    if not hits:
        print("no known table found")


if __name__ == "__main__":
    main()
