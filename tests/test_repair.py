import hashlib
import zlib

import numpy as np
import pytest

from die2rom.repair import POOL, bit_effects, find_flips


def _spoil(data, flips):
    changed = bytearray(data)
    for bit in flips:
        changed[bit // 8] ^= 1 << bit % 8
    return bytes(changed)


def _sums(data):
    return zlib.crc32(data), hashlib.sha1(data).hexdigest()


def test_bit_effects_match_zlib():
    data = np.random.default_rng(0).bytes(50)
    effects = bit_effects(50)
    for bit in (0, 7, 200, 399):
        assert zlib.crc32(data) ^ zlib.crc32(_spoil(data, [bit])) == effects[bit]


# Places of the wrong bits in the order of doubt: all doubtful, or two of them anywhere.
@pytest.mark.parametrize("wrong", [[], [5], [4000], [0, 3, 50, 90, 150, POOL - 1], [1, 60, 199, 1000, 4090],
                                   [3000, 4000], [2, 3, 7, 11, 4095],
                                   [0, 4, 9, 17, 25, 39, 3500]])
def test_finds_the_wrong_bits(wrong):
    rng = np.random.default_rng(1)
    data, order = rng.bytes(512), rng.permutation(4096)
    flips = sorted(int(b) for b in order[wrong])
    assert find_flips(_spoil(data, flips), *_sums(data), order) == flips


def test_too_many_errors_give_nothing():
    # Falsification: with errors past its reach the search must not make up an answer.
    rng = np.random.default_rng(2)
    data, order = rng.bytes(64), rng.permutation(512)
    spoiled = _spoil(data, [int(b) for b in order[300:312]])
    assert find_flips(spoiled, *_sums(data), order) is None


def test_crc_alone_is_not_believed():
    # Adversarial: the CRC-32 fits after one flip, but the SHA-1 is of something else.
    rng = np.random.default_rng(3)
    data, order = rng.bytes(32), rng.permutation(256)
    spoiled = _spoil(data, [int(order[4])])
    assert find_flips(spoiled, zlib.crc32(data), hashlib.sha1(b"other").hexdigest(), order) is None
