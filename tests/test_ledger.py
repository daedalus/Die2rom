"""Ledger tests: which photos were already processed, told by hash."""
import hashlib
import sys

import cv2
import numpy as np
import pytest

from die2rom import ledger, rom

SHA1_OF_ABC = "a9993e364706816aba3e25717850c26c9cd0d89d"
SHA1_OF_ROM = hashlib.sha1(b"rom").hexdigest()


def _photo(tmp_path, name="a.jpg", data=b"abc"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_records_a_photo_by_hash(tmp_path):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    assert ledger.add(book, photo, "read", rom="a.bin", rom_sha1=SHA1_OF_ROM,
                       photo="https://dies.test/a.jpg")
    (row,) = ledger.load(book)[SHA1_OF_ABC]
    assert (row["result"], row["rom"], row["rom_sha1"], row["photo"]) == (
        "read", "a.bin", SHA1_OF_ROM, "https://dies.test/a.jpg")

    # The name does not matter, only the content.
    assert ledger.lookup(book, _photo(tmp_path, "renamed.png")) == [row]


def test_records_the_rom_hash_from_the_command(tmp_path, monkeypatch, capsys):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    monkeypatch.setattr(sys, "argv", ["ledger", str(book), str(photo), "--add", "read",
                                        "--rom", "a.bin", "--rom-sha1", SHA1_OF_ROM])
    ledger.main()
    assert ledger.load(book)[SHA1_OF_ABC][0]["rom_sha1"] == SHA1_OF_ROM


@pytest.mark.parametrize("bad", ["not a hash", "A" * 40, "0" * 39])
def test_refuses_a_bad_rom_hash(tmp_path, bad):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    with pytest.raises(ValueError):
        ledger.add(book, photo, "read", rom="a.bin", rom_sha1=bad)
    assert not book.exists()


def test_refuses_a_bad_rom_hash_in_a_file(tmp_path):
    book = tmp_path / "ledger.csv"
    book.write_text(f"sha1,rom_sha1,result,rom,photo,note\n{SHA1_OF_ABC},nope,read,a.bin,,\n")
    with pytest.raises(ValueError):
        ledger.load(book)


def test_other_photos_stay_unknown(tmp_path):
    # Falsification: same name and size, one byte different.
    book = tmp_path / "ledger.csv"
    ledger.add(book, _photo(tmp_path), "read")
    assert ledger.lookup(book, _photo(tmp_path, data=b"abd")) == []


def test_one_photo_can_hold_several_roms(tmp_path):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    assert ledger.add(book, photo, "read", rom="a.bin")
    assert ledger.add(book, photo, "read", rom="b.bin")
    assert not ledger.add(book, photo, "read", rom="a.bin")
    assert [row["rom"] for row in ledger.lookup(book, photo)] == ["a.bin", "b.bin"]


def test_regression_changed_read_gets_a_line(tmp_path):
    # Read again with other bits under the same name: the old ROM hash alone would mislead.
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    other = hashlib.sha1(b"other rom").hexdigest()
    assert ledger.add(book, photo, "read", rom="a.bin", rom_sha1=SHA1_OF_ROM)
    assert ledger.add(book, photo, "read", rom="a.bin", rom_sha1=other)
    assert not ledger.add(book, photo, "read", rom="a.bin", rom_sha1=other)

    # Without a hash there is nothing new to record.
    assert not ledger.add(book, photo, "read", rom="a.bin")
    assert [row["rom_sha1"] for row in ledger.lookup(book, photo)] == [SHA1_OF_ROM, other]


OLD_LEDGER = (f'sha1,result,rom,photo,note\n{"1" * 40},read,b.bin,,"one, two"\n'
              f"{SHA1_OF_ABC},read,a.bin,https://dies.test/a.jpg,\n{'1' * 40},unreadable,,,dirt")


def test_regression_old_ledger_is_accepted(tmp_path):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    book.write_text(OLD_LEDGER)
    (row,) = ledger.lookup(book, photo)
    assert (row["rom"], row["rom_sha1"]) == ("a.bin", "")
    assert book.read_text() == OLD_LEDGER              # looking changes nothing
    assert not ledger.add(book, photo, "read", rom="a.bin")
    assert book.read_text() == OLD_LEDGER

    # Adding brings it to the new columns, with every line kept in order.
    assert ledger.add(book, photo, "read", rom="a.bin", rom_sha1=SHA1_OF_ROM)
    lines = book.read_text().splitlines()
    assert lines[0] == ",".join(ledger.FIELDS)
    assert [line.split(",")[0] for line in lines[1:]] == ["1" * 40, SHA1_OF_ABC, "1" * 40, SHA1_OF_ABC]
    assert ledger.load(book)["1" * 40][0]["note"] == "one, two"
    assert [path.name for path in tmp_path.iterdir() if "ledger" in path.name] == ["ledger.csv"]


def test_hostile_text_stays_in_its_row(tmp_path):
    # Adversarial: line breaks, quotes and commas must not forge or break rows.
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    note = f'x"\r\n{"0" * 40},read,forged.bin,,'
    ledger.add(book, photo, "unreadable", note=note)
    rows = ledger.load(book)
    assert list(rows) == [SHA1_OF_ABC]
    assert rows[SHA1_OF_ABC][0]["note"] == " ".join(note.split())


@pytest.mark.parametrize("text", ["name,size\na,1\n", "sha1,result,rom,photo,note\nnot a hash,read,,,\n"])
def test_refuses_a_file_that_is_no_ledger(tmp_path, text):
    book = tmp_path / "ledger.csv"
    book.write_text(text)
    with pytest.raises(ValueError):
        ledger.add(book, _photo(tmp_path), "read")
    assert book.read_text() == text


def test_appends_after_a_missing_line_end(tmp_path):
    # A hand edit can leave the last line open.
    book = tmp_path / "ledger.csv"
    ledger.add(book, _photo(tmp_path), "read")
    book.write_bytes(book.read_bytes().rstrip(b"\n"))
    ledger.add(book, _photo(tmp_path, data=b"abd"), "read")
    assert len(ledger.load(book)) == 2


def test_command_tells_new_from_known(tmp_path, monkeypatch, capsys):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    other = _photo(tmp_path, "b.jpg", b"abd")
    monkeypatch.setattr(sys, "argv", ["ledger", str(book), str(photo), "--add", "read", "--rom", "a.bin"])
    ledger.main()
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["ledger", str(book), str(photo), str(other)])
    ledger.main()
    known, new = capsys.readouterr().out.splitlines()
    assert "a.bin" in known and new.startswith("new")


def test_regression_lookup_reads_ledger_once(tmp_path, monkeypatch, capsys):
    # Reading it again for every photo made a long list of photos quadratic.
    book = tmp_path / "ledger.csv"
    photos = [_photo(tmp_path, f"{i}.jpg", bytes([i])) for i in range(4)]
    for photo in photos[::2]:
        ledger.add(book, photo, "read", rom=f"{photo.stem}.bin")
    loads, load = [], ledger.load
    monkeypatch.setattr(ledger, "load", lambda path: loads.append(path) or load(path))
    monkeypatch.setattr(sys, "argv", ["ledger", str(book), *map(str, photos)])
    ledger.main()
    assert capsys.readouterr().out.splitlines() == [
        f"known: {photos[0]}: read 0.bin", f"new: {photos[1]}",
        f"known: {photos[2]}: read 2.bin", f"new: {photos[3]}"]
    assert loads == [book]


def test_reader_does_not_repeat_a_photo(tmp_path, monkeypatch, capsys):
    # A 6 x 8 array of dots, seeded.
    marks = np.random.default_rng(3).random((6, 8)) < 0.5
    image = np.full((6 * 20, 8 * 20, 3), 90, np.uint8)
    for r, c in np.argwhere(marks):
        cv2.circle(image, (int(c) * 20 + 10, int(r) * 20 + 10), 6, (230, 230, 230), -1)
    path, book, out = tmp_path / "rom.png", tmp_path / "ledger.csv", tmp_path / "out"
    cv2.imwrite(str(path), image)
    argv = ["rom", str(path), "--rows", "6", "--cols", "8", "--out", str(out), "--ledger", str(book)]
    monkeypatch.setattr(sys, "argv", argv)
    rom.main()
    rows = ledger.lookup(book, path)
    assert [row["rom"] for row in rows] == ["out/rom.bin"]
    assert rows[0]["rom_sha1"] == ledger.file_sha1(out / "rom.bin")

    with pytest.raises(SystemExit):
        rom.main()
    assert "already" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", [*argv, "--again"])
    rom.main()
    assert len(ledger.lookup(book, path)) == 1
