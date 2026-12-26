import json
import sys

import numpy as np
import pytest

from die2rom import order
from die2rom.order import NoOrder, learn_order, load_order, order_words, words_from_file
from die2rom.rom import CHIP_LAYOUTS

# Arrays small enough to solve fast, with words of 8 and 10 bits and blocks side by side.
CHIPS = {"dmg": (16, 128), "hp35": (32, 80), "tms1700": (32, 128)}


def _chip(layout, seed=0, share=0.35):
    bits = np.random.default_rng(seed).random(CHIPS[layout]) < share
    return bits, _words(bits, layout)


def _words(bits, layout):
    return np.asarray(CHIP_LAYOUTS[layout][0](bits)).astype(np.uint32)


def _misread(bits, share, seed=9):
    return bits ^ (np.random.default_rng(seed).random(bits.shape) < share)


@pytest.mark.parametrize("layout", CHIPS)
def test_learned_order_reads_another_chip(layout):
    bits, words = _chip(layout)
    found = learn_order(_misread(bits, 0.01), words, CHIP_LAYOUTS[layout][1])
    other, contents = _chip(layout, seed=1)
    assert (order_words(other, found) == contents).all()
    assert found["other_orders"] == 0 and not found["unsure_data_bits"]


def test_learns_blocks_that_take_turns():
    rng = np.random.default_rng(2)
    words = rng.integers(0, 256, 256).astype(np.uint32)
    # Columns of all data bits take turns, and one data bit is stored inverted.
    planes = (words[:, None] >> np.arange(8) & 1).astype(bool) ^ (np.arange(8) == 3)
    bits = planes.reshape(16, 16 * 8)
    found = learn_order(bits, words, 8)
    assert (order_words(bits, found) == words).all()
    assert [bit["inverted"] for bit in found["data_bits"]] == [k == 3 for k in range(8)]


def test_unrelated_contents_give_no_order():
    bits, words = _chip("dmg")
    with pytest.raises(NoOrder, match="no order found"):
        learn_order(bits, np.random.default_rng(3).permutation(words), 8)


@pytest.mark.parametrize("fill", [0, 255])
def test_blank_contents_give_no_order(fill):
    with pytest.raises(NoOrder, match="blank"):
        learn_order(np.full((16, 128), fill > 0), np.full(256, fill, np.uint32), 8)


def test_half_blank_contents_say_that_orders_are_open():
    bits, words = _chip("dmg")
    # Find the cells of the upper half by their address, and empty them.
    top = [_words(np.arange(bits.size).reshape(bits.shape) >> k & 1 > 0, "dmg") for k in range(11)]
    cells = sum((line[128:, None] >> np.arange(8) & 1).astype(int) << k for k, line in enumerate(top))
    bits.ravel()[cells] = False
    words[128:] = 0
    found = learn_order(bits, words, 8)
    assert (order_words(bits, found) == words).all()
    assert found["other_orders"] > 0


def _side_by_side(words):
    return (words[:, None] >> np.arange(8) & 1).astype(bool).T.reshape(8, 16, 16).transpose(1, 0, 2).reshape(16, 128)


@pytest.mark.parametrize("filled, error", [(16, "too few"), (32, "no order found")])
def test_unrelated_mostly_blank_contents_are_not_trusted(filled, error):
    # Two ROMs that are blank in the same words look alike without being the same.
    first, second = (np.random.default_rng(seed).integers(1, 256, 256).astype(np.uint32) for seed in (5, 6))
    first[filled:] = second[filled:] = 0
    with pytest.raises(NoOrder, match=error):
        learn_order(_side_by_side(first), second, 8)


def test_learn_order_rejects_bad_sizes():
    for shape, count, width in (((16, 128), 255, 8), ((16, 8), 16, 8), ((24, 80), 240, 8)):
        with pytest.raises(ValueError):
            learn_order(np.zeros(shape, bool), np.zeros(count, np.uint32), width)


def test_words_from_file():
    assert words_from_file(b"\x01\x02", 8).tolist() == [1, 2]
    assert words_from_file(b"\x01\x02", 10).tolist() == [0x102]
    for data, width in ((b"\x01", 10), (b"\xff\xff", 10), (b"\x01", 0), (b"\x01", 33)):
        with pytest.raises(ValueError):
            words_from_file(data, width)


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["order", *map(str, args)])
    order.main()


def _write_bits(path, bits):
    path.write_text("\n".join("".join("01"[int(b)] for b in row) for row in bits) + "\n")


def test_command_learns_and_applies(tmp_path, monkeypatch, capsys):
    bits, words = _chip("hp35")
    other, contents = _chip("hp35", seed=1)
    _write_bits(tmp_path / "a.txt", bits)
    _write_bits(tmp_path / "b.txt", other)
    (tmp_path / "a.bin").write_bytes(words.astype(">u2").tobytes())
    _run(monkeypatch, "learn", tmp_path / "a.txt", tmp_path / "a.bin", "--word-bits", 10, "--out", tmp_path / "o.json")
    assert "0 of 2560 bits differ" in capsys.readouterr().out
    _run(monkeypatch, "apply", tmp_path / "b.txt", tmp_path / "o.json", "--out", tmp_path / "b.bin")
    assert (tmp_path / "b.bin").read_bytes() == contents.astype(">u2").tobytes()
    _write_bits(tmp_path / "b.txt", other[:16])
    with pytest.raises(SystemExit):
        _run(monkeypatch, "apply", tmp_path / "b.txt", tmp_path / "o.json", "--out", tmp_path / "c.bin")
    assert not (tmp_path / "c.bin").exists()


def test_load_order_rejects_damaged_files(tmp_path):
    bits, words = _chip("dmg")
    good = learn_order(bits, words, 8)
    path = tmp_path / "order.json"
    path.write_text(json.dumps(good))
    assert load_order(path) == good
    twice = [good["data_bits"][0]] * 8
    for bad in ({**good, "data_bits": twice}, {**good, "flips": [[0, 1]] * 8}, {**good, "rows": 32},
                {**good, "split": [3, 1, 1, 1]}, {**good, "flips": [[99, 0]] * 8}, {}, []):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError, match="order"):
            load_order(path)
    path.write_text("{")
    with pytest.raises(ValueError):
        load_order(path)
