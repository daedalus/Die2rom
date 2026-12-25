"""Find the few misread bits of a ROM from the checksums of a known dump, or from parity bits.

A CRC-32 is linear: each flipped bit changes it by a fixed pattern. So sets of flips
are looked up by what they add up to, and the SHA-1 settles which set is right.

A parity bit only tells that a word holds an odd number of errors. How often parity fails
in words with such cells tells how far each kind of cell can be trusted.
"""
import hashlib
import zlib

import numpy as np

CRC_POLYNOMIAL = 0xEDB88320
POOL = 200             # most doubtful bits, of which several may be wrong at once
POOL_FLIPS = 3         # flips taken from the pool on each side of the search
REACH = 32768          # most doubtful bits of which any two may be wrong as well
ONE_MORE = (40, 120)   # most doubtful bits of which 6 may be wrong beside any one other
CHUNK = 1 << 23        # pairs looked up at a time
INDEX_BITS = 27        # leading CRC bits of the quick test that rules out most pairs
PARITY_HOLDS = 0.6     # share of words that must pass, where chance gives half
PARITY_DOUBT = 0.05    # chance of error from which a cell is uncertain
PARITY_SURE = (0.2, 0.4, 0.6, 0.8, 0.95)  # confidence that parts the kinds of cells
PARITY_ODDNESS = (2.0, 4.0)               # and how odd they look
PARITY_START = 0.02    # first guess of the share of errors
PARITY_ROUNDS = 200    # times the shares are worked out anew


def bit_effects(size):
    """What flipping each bit of a file of this size does to its CRC-32, as [byte * 8 + bit]."""
    table = np.arange(256, dtype=np.uint32)
    for _ in range(8):
        table = np.where(table & 1, table >> 1 ^ CRC_POLYNOMIAL, table >> 1).astype(np.uint32)
    effects = np.empty((size, 8), np.uint32)
    # Start at the last byte; each byte that follows moves the pattern on.
    now = table[1 << np.arange(8)]
    for i in range(size - 1, -1, -1):
        effects[i] = now
        now = table[now & 255] ^ now >> 8
    return effects.ravel()


def _subsets(effects):
    """All sets of up to POOL_FLIPS pool bits: (their joint effect, their members or -1)."""
    count = len(effects)
    members = [np.full((1, POOL_FLIPS), -1)]
    for size in range(1, POOL_FLIPS + 1):
        smaller = members[-1]
        # Add a bit before the first member, so that each set comes up once.
        first = smaller[:, POOL_FLIPS - size + 1] if size > 1 else np.array([count])
        grown = np.repeat(smaller, first, axis=0)
        grown[:, POOL_FLIPS - size] = np.concatenate([np.arange(n) for n in first])
        members.append(grown)
    members = np.concatenate(members)
    padded = np.r_[effects, np.uint32(0)]
    return np.bitwise_xor.reduce(padded[members], axis=1), members


def _pairs(effects):
    """Joint effect of every two bits, in chunks of (effect, first bit, other bits' offset)."""
    count, start = len(effects), 0
    while start < count:
        stop = min(count, start + max(1, CHUNK // (count - start)))
        yield (effects[start:stop, None] ^ effects[None, start:]).ravel(), start, count - start
        start = stop


def _with_one_more(joint, effects):
    """Joint effect of every set and every one bit, in chunks of (effect, first set)."""
    step = max(1, CHUNK // len(effects))
    for start in range(0, len(joint), step):
        yield (joint[start:start + step, None] ^ effects[None]).ravel(), start


def find_flips(data, crc, sha1, order):
    """Bits (byte * 8 + bit) to flip so that data gets these checksums, or None.

    order lists the bits that may be wrong, most doubtful first. Finds up to 6 wrong bits
    in the pool, up to 3 there and any 2 among the first REACH, or up to 6 among the first
    of ONE_MORE and any one.
    """
    if hashlib.sha1(data).hexdigest() == sha1:
        return []
    order = np.asarray(order)
    effects = bit_effects(len(data))
    goal = np.uint32(zlib.crc32(data) ^ crc)
    pool = order[:POOL]
    joint, members = _subsets(effects[pool])
    rank = np.argsort(joint, kind="stable")
    ordered = joint[rank]
    quick = np.zeros(1 << INDEX_BITS, bool)
    quick[ordered >> 32 - INDEX_BITS] = True

    def matches(wanted):
        """Pairs (place in wanted, pool set) that cancel out."""
        maybe = np.flatnonzero(quick[wanted >> 32 - INDEX_BITS])
        low = np.searchsorted(ordered, wanted[maybe])
        high = np.searchsorted(ordered, wanted[maybe], side="right")
        for i in np.flatnonzero(high > low):
            for j in range(low[i], high[i]):
                yield int(maybe[i]), members[rank[j]]

    def flipped(groups):
        """The set of flips if it gives the SHA-1; a bit flipped twice drops out."""
        flips = set()
        for bit in groups:
            flips ^= {int(bit)}
        changed = bytearray(data)
        for bit in flips:
            changed[bit // 8] ^= 1 << bit % 8
        return sorted(flips) if hashlib.sha1(changed).hexdigest() == sha1 else None

    def from_pool(chosen):
        return pool[chosen[chosen >= 0]]

    for i, chosen in matches(joint ^ goal):
        found = flipped([*from_pool(members[i]), *from_pool(chosen)])
        if found is not None:
            return found
    # Errors outside the pool: any two bits, the most doubtful first.
    near = order[:REACH]
    for effect, start, width in _pairs(effects[near]):
        for i, chosen in matches(effect ^ goal):
            pair = near[start + i // width], near[start + i % width]
            found = flipped([*pair, *from_pool(chosen)])
            if found is not None:
                return found
    # Most reads have one error that nothing hints at, and the rest among the most doubtful.
    for size in ONE_MORE:
        few = np.flatnonzero(members.max(axis=1) < size)
        for effect, start in _with_one_more(joint[few], effects[near]):
            for i, chosen in matches(effect ^ goal):
                first = members[few[start + i // len(near)]]
                found = flipped([near[i % len(near)], *from_pool(first), *from_pool(chosen)])
                if found is not None:
                    return found
    return None


def _given_parity(chance, failed):
    """Chance of error of each cell, once it is known whether its word (a column) failed."""
    even = np.prod(1 - 2 * chance, axis=0)
    others = even / (1 - 2 * chance)
    failing = chance * (1 + others) / np.maximum(1 - even, 1e-12)
    passing = chance * (1 - others) / (1 + even)
    return np.where(failed, failing, passing)


def parity_errors(bits, sure, oddness, odd):
    """Chance that each cell is misread, from the parity of the words (columns of bits).

    sure is the reader's confidence in each cell and oddness how unlike others it looks.
    """
    failed = bits.sum(axis=0) % 2 != odd
    if 1 - failed.mean() < PARITY_HOLDS:
        raise ValueError(f"only {1 - failed.mean():.0%} of the words have the right parity, where chance "
                         "gives half: check --parity and the read")
    # Cells that look alike to the reader share one error rate, marks and blanks apart.
    kind = np.digitize(sure, PARITY_SURE) * (len(PARITY_ODDNESS) + 1) + np.digitize(oddness, PARITY_ODDNESS)
    kind = kind * 2 + bits
    count = np.bincount(kind.ravel())
    rate = np.full(len(count), PARITY_START)
    for _ in range(PARITY_ROUNDS):
        chance = _given_parity(rate[kind], failed)
        wrong = np.bincount(kind.ravel(), chance.ravel())
        # Kept off 0 and one half, where a kind could no longer learn or would say nothing.
        rate = np.clip(wrong / np.maximum(count, 1), 1e-5, 0.49)
    return _given_parity(rate[kind], failed)
