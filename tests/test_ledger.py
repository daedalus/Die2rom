"""Ledger tests: which photos were already processed, told by hash."""
import sys

import cv2
import numpy as np
import pytest

from die2rom import ledger, rom

SHA1_OF_ABC = "a9993e364706816aba3e25717850c26c9cd0d89d"


def _photo(tmp_path, name="a.jpg", data=b"abc"):
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_records_a_photo_by_hash(tmp_path):
    book, photo = tmp_path / "ledger.csv", _photo(tmp_path)
    assert ledger.add(book, photo, "read", rom="a.bin", photo="https://dies.test/a.jpg")
    (row,) = ledger.load(book)[SHA1_OF_ABC]
    assert (row["result"], row["rom"], row["photo"]) == ("read", "a.bin", "https://dies.test/a.jpg")

    # The name does not matter, only the content.
    assert ledger.lookup(book, _photo(tmp_path, "renamed.png")) == [row]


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
    assert [row["rom"] for row in ledger.lookup(book, path)] == ["out/rom.bin"]

    with pytest.raises(SystemExit):
        rom.main()
    assert "already" in capsys.readouterr().err

    monkeypatch.setattr(sys, "argv", [*argv, "--again"])
    rom.main()
    assert len(ledger.lookup(book, path)) == 1
