import binascii
import json
import sys
import zlib

import numpy as np
import pytest

from die2rom import tables
from die2rom.rom import CHIP_LAYOUTS
from die2rom.tables import find_tables, known_tables


def _noise(size, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size, np.uint8)


def _stored(name):
    entries, width = known_tables()[name]
    return np.frombuffer(b"".join(entry.to_bytes(width, "big") for entry in entries), np.uint8)


def _misread(data, share, seed=9):
    return data ^ np.packbits(np.random.default_rng(seed).random((len(data), 8)) < share, axis=1).ravel()


def test_tables_are_the_published_ones():
    known = {name: entries for name, (entries, _) in known_tables().items()}
    assert known["aes"][:4] == [0x63, 0x7c, 0x77, 0x7b] and known["aes"][0x53] == 0xed
    assert sorted(known["aes"]) == list(range(256))
    assert known["crc16_1021"] == [binascii.crc_hqx(bytes([x]), 0) for x in range(256)]
    # zlib inverts the sum before and after.
    assert known["crc32_edb88320"] == [zlib.crc32(bytes([x]), 0xffffffff) ^ 0xffffffff for x in range(256)]
    assert (known["sha256"][0], known["sha256"][-1]) == (0x428a2f98, 0xc67178f2)
    assert (known["md5"][0], known["md5"][-1]) == (0xd76aa478, 0xeb86d391)
    assert sorted(known["des_ip"]) == list(range(1, 65))
    # Parity bits of a key are left out.
    assert sorted(known["des_pc1"]) == [x for x in range(1, 65) if x % 8]
    assert len(set(known["des_pc2"])) == 48
    for k in range(1, 9):
        box = np.reshape(known[f"des_s{k}"], (4, 16))
        assert (np.sort(box, axis=1) == np.arange(16)).all()


@pytest.mark.parametrize("name", ["aes", "des_s3", "crc16_a001", "sha256"])
def test_finds_misread_table_and_its_wrong_bits(name):
    data, table = _noise(4096), _stored(name)
    data[1001:1001 + len(table)] = table
    read = _misread(data, 0.03)
    hits = find_tables(read)
    assert [(hit.table, hit.offset) for hit in hits] == [(name, 1001)]
    for byte, bit, value in hits[0].wrong:
        assert read[byte] >> bit & 1 == value != data[byte] >> bit & 1
    changed = np.unpackbits((read ^ data)[1001:1001 + len(table)]).sum()
    assert len(hits[0].wrong) == changed > 0


@pytest.mark.parametrize("form, change", [
    ("bits inverted", lambda table: ~table),
    ("bits in reverse order", lambda table: np.packbits(np.unpackbits(table).reshape(-1, 8)[:, ::-1]))])
def test_finds_other_forms(form, change):
    data = _noise(2048)
    data[100:356] = change(_stored("aes"))
    data[1001:1513:2] = _stored("aes_inverse")
    data[1600:1856] = _stored("crc16_1021")[1::2]
    assert [(hit.table, hit.form, hit.offset, hit.wrong) for hit in find_tables(data)] == [
        ("aes", form, 100, ()), ("aes_inverse", "in every second byte", 1001, ()),
        ("crc16_1021", "byte 0 of each entry", 1600, ())]


def test_finds_nothing_in_noise_or_blanks():
    for data in (_noise(16384), np.zeros(4096, np.uint8), np.full(4096, 255, np.uint8), _noise(5), b""):
        assert find_tables(data) == []
    # Nearly blank, as an unused part of a ROM reads.
    assert find_tables(_misread(np.zeros(8192, np.uint8), 0.02)) == []


def test_command_names_the_cells(tmp_path, monkeypatch, capsys):
    reorder, _ = CHIP_LAYOUTS["tms1000"]
    contents = _noise(1024, seed=1)
    contents[256:512] = _stored("aes")
    # Find each cell of the array by its number, then draw the contents into it.
    numbers = np.arange(64 * 128).reshape(64, 128)
    places = [np.asarray(reorder(numbers >> k & 1 > 0)).astype(int) for k in range(13)]
    bits = np.zeros((64, 128), bool)
    for bit in range(8):
        bits.ravel()[sum((place >> bit & 1) << k for k, place in enumerate(places))] = contents >> bit & 1
    row, col = divmod(int(sum((place[300] >> 5 & 1) << k for k, place in enumerate(places))), 128)
    bits[row, col] ^= True
    (tmp_path / "rom.bin").write_bytes(np.asarray(reorder(bits)).astype(np.uint8).tobytes())
    report = {"rows": 64, "cols": 128, "layout": "tms1000", "uncertain": [{"row": row, "col": col}]}
    (tmp_path / "rom.json").write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["tables", str(tmp_path / "rom.bin")])
    tables.main()
    out = capsys.readouterr().out
    assert "0x0100 aes: 1 of 2048 bits differ" in out
    assert f"0x012c bit 5: read {int(bits[row, col])}" in out
    assert f"row {row}, column {col}, uncertain" in out


def test_command_takes_own_tables(tmp_path, monkeypatch, capsys):
    data = _noise(2048)
    (tmp_path / "read.bin").write_bytes(_misread(data, 0.02).tobytes())
    (tmp_path / "piece.bin").write_bytes(data[700:764].tobytes())
    monkeypatch.setattr(sys, "argv", ["tables", str(tmp_path / "read.bin"), "--table", str(tmp_path / "piece.bin")])
    tables.main()
    assert "0x02bc piece.bin: " in capsys.readouterr().out
    (tmp_path / "piece.bin").write_bytes(bytes(64))
    with pytest.raises(SystemExit):
        tables.main()
