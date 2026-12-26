import hashlib
import zlib

import numpy as np
import pytest

from die2rom.repair import (
    PARITY_DOUBT,
    POOL,
    SOLVE_POOL,
    SOLVE_POOL_ONE,
    bit_effects,
    find_flips,
    parity_errors,
    solve_flips,
)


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


def test_finds_many_errors_under_dirt():
    # Any number may be wrong among the most doubtful bits, here 20 of 48: a speck over many cells.
    rng = np.random.default_rng(4)
    data, order = rng.bytes(512), rng.permutation(4096)
    flips = sorted(int(b) for b in order[rng.permutation(SOLVE_POOL)[:20]])
    assert find_flips(_spoil(data, flips), *_sums(data), order) == flips


def test_finds_dirt_and_one_clean_error():
    # Adversarial: 12 errors under dirt and one in a cell that looks like the surest of all.
    rng = np.random.default_rng(5)
    data, order = rng.bytes(512), rng.permutation(4096)
    flips = sorted(int(b) for b in [*order[rng.permutation(SOLVE_POOL_ONE)[:12]], order[-1]])
    assert find_flips(_spoil(data, flips), *_sums(data), order) == flips


def test_solver_makes_nothing_up():
    # Falsification: 20 errors, two of them outside the pool. Many sets fit the CRC-32, none the SHA-1.
    rng = np.random.default_rng(6)
    data, order = rng.bytes(512), rng.permutation(4096)
    spoiled = _spoil(data, [int(b) for b in order[[*range(0, 36, 2), 3000, 3500]]])
    assert solve_flips(spoiled, *_sums(data), order) is None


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


def _words(count=9, words=1024, seed=5):
    """Words in columns, each with an odd number of 1s."""
    bits = np.random.default_rng(seed).random((count, words)) < 0.4
    bits[-1] ^= bits.sum(axis=0) % 2 == 0
    return bits


def _misread(bits, seed=6, dirty=0.03, wrong=0.4):
    """Spoil cells under dirt, which are less sure than clean ones but not all wrong."""
    rng = np.random.default_rng(seed)
    dirt = rng.random(bits.shape) < dirty
    spoiled = bits ^ (dirt & (rng.random(bits.shape) < wrong))
    return spoiled, np.where(dirt, 0.6, 1.0), dirt


def test_parity_finds_misread_bits():
    truth = _words()
    spoiled, sure, dirt = _misread(truth)
    chance = parity_errors(spoiled, sure, np.ones(truth.shape), odd=True)
    fixed = spoiled ^ (chance > 0.5)
    # Measured: 112 bits wrong before, 25 after, all 25 of them left in doubt.
    assert (spoiled != truth).sum() > 80
    assert (fixed != truth).sum() < 30
    left = np.minimum(chance, 1 - chance)[fixed != truth]
    assert (left > PARITY_DOUBT).mean() > 0.9


def test_parity_leaves_a_clean_read_alone():
    truth = _words(seed=7)
    chance = parity_errors(truth, np.ones(truth.shape), np.ones(truth.shape), odd=True)
    assert (chance <= PARITY_DOUBT).all()


@pytest.mark.parametrize("odd", [True, False])
def test_words_without_parity_are_refused(odd):
    # Falsification: random words fit either parity half of the time, which proves nothing.
    bits = np.random.default_rng(8).random((9, 1024)) < 0.4
    with pytest.raises(ValueError, match="parity"):
        parity_errors(bits, np.ones(bits.shape), np.ones(bits.shape), odd)


def test_wrong_parity_is_refused():
    # Adversarial: the words have parity, but the opposite one.
    truth = _words()
    with pytest.raises(ValueError, match="parity"):
        parity_errors(truth, np.ones(truth.shape), np.ones(truth.shape), odd=False)


def test_two_errors_in_a_word_go_unseen():
    # Adversarial: parity holds again after two errors, so nothing may be claimed fixed.
    truth = _words()
    spoiled = truth.copy()
    spoiled[[2, 5], 40] ^= True
    chance = parity_errors(spoiled, np.ones(truth.shape), np.ones(truth.shape), odd=True)
    assert not (chance > 0.5).any()
