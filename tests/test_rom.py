import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest

from die2rtl.rom import ODD, UNSURE, read_bits, read_rom, tms1000_bytes, verilog


def _bits(rows, cols, seed=0, share=0.4):
    return np.random.default_rng(seed).random((rows, cols)) < share


def _photo(bits, pitch=10, group=16, gap=9, margin=0, noise=12, seed=1):
    """Draw outlined bright pads on dull wiring, with a ground line in mid-group."""
    rng = np.random.default_rng(seed)
    rows, cols = bits.shape
    xs = margin + pitch // 2 + np.arange(cols) * pitch + (np.arange(cols) + group // 2) // group * gap
    ys = margin + 7 + np.arange(rows) * 14
    image = np.full((ys[-1] + 8 + margin, xs[-1] + pitch // 2 + 1 + margin, 3), (60, 120, 150), float)
    image[:, ::5] -= 25
    for r, c in np.argwhere(bits):
        cv2.rectangle(image, (int(xs[c]) - 4, int(ys[r]) - 4), (int(xs[c]) + 4, int(ys[r]) + 4),
                      (20, 40, 60), -1)
        cv2.rectangle(image, (int(xs[c]) - 3, int(ys[r]) - 3), (int(xs[c]) + 3, int(ys[r]) + 3),
                      (110, 190, 240), -1)
    image += rng.normal(0, noise, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 0.8), 0, 255).astype(np.uint8)


def test_reads_noisy_array_with_ground_lines():
    bits = _bits(32, 64)
    z, xs, ys, _, missed = read_bits(_photo(bits), 32, 64)
    assert ((z > 0) == bits).all() and missed == []
    assert len(xs) == 64 and len(ys) == 32


def test_reads_dark_marks():
    bits = _bits(32, 64, seed=3)
    z, *_ = read_bits(255 - _photo(bits), 32, 64)
    assert ((z > 0) == bits).all()


def test_warns_when_the_grid_leaves_marks_out():
    bits = _bits(33, 64, seed=4)
    *_, missed = read_bits(_photo(bits), 32, 64)
    assert set(missed) & {"top", "bottom", "a row gap"}


def test_reports_a_blank_edge_column(tmp_path):
    bits = _bits(32, 64, seed=7)
    for name, first in (("full", bits[:, 0]), ("blank", False)):
        bits[:, 0] = first
        cv2.imwrite(str(tmp_path / f"{name}.png"), _photo(bits))
        *_, report = read_rom(tmp_path / f"{name}.png", tmp_path / name, 32, 64)
        assert report["blank_edge"] == (name == "blank")


def test_damaged_cells_are_reported():
    bits = _bits(32, 64, seed=5)
    photo = _photo(bits)
    photo[100:160, 200:300] = np.random.default_rng(6).integers(0, 256, (60, 100, 3))
    z, _, _, oddness, _ = read_bits(photo, 32, 64)
    wrong = (z > 0) != bits
    clean = np.ones_like(bits)
    clean[6:12, 17:30] = False
    assert not wrong[clean].any()
    doubt = (np.abs(z) < UNSURE) | (oddness > ODD)
    assert doubt[wrong].mean() > 0.8 and doubt[clean].mean() < 0.02


def test_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        read_bits(np.zeros((60, 60, 3), np.uint8), 32, 64)
    path = tmp_path / "a.png"
    cv2.imwrite(str(path), np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="--box"):
        read_rom(path, tmp_path, 8, 8, box=(50, 50, 80, 10))
    with pytest.raises(ValueError):
        read_rom(path, tmp_path, 8, 8)


def test_known_gap_helps_when_half_the_columns_are_blank():
    bits = _bits(32, 64, seed=9)
    bits[:, np.arange(64) % 16 >= 8] = False
    bits[::3, 8::16] = True
    z, xs, *_ = read_bits(_photo(bits), 32, 64, column_gap=(16, 8))
    assert ((z > 0) == bits).all()
    assert (np.nonzero(np.diff(xs) > 14)[0] == [7, 23, 39, 55]).all()


def test_tms1000_layout():
    # Positions from Sean Riddle's published map of the ROM array.
    bits = np.zeros((128, 128), bool)
    bits[3, 0] = bits[35, 127] = bits[64 + 3, 16] = True
    data = tms1000_bytes(bits)
    assert data[0] == 1 and data[8 * 64 + 8] == 0x80 and data[0x400] == 2
    assert np.unpackbits(tms1000_bytes(_bits(128, 128))).sum() == _bits(128, 128).sum()
    with pytest.raises(ValueError):
        tms1000_bytes(np.zeros((32, 64), bool))


def test_files_agree(tmp_path):
    bits = _bits(64, 128, seed=7)
    photo = cv2.copyMakeBorder(_photo(bits), 30, 10, 20, 15, cv2.BORDER_CONSTANT)
    h, w = photo.shape[:2]
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    got, _, report = read_rom(tmp_path / "die.png", tmp_path / "out", 64, 128,
                              box=(20, 30, w - 35, h - 40), layout="tms1000")
    assert (got == bits).all()
    assert (tmp_path / "out/rom.bin").read_bytes() == tms1000_bytes(bits).tobytes()
    saved = json.loads((tmp_path / "out/rom.json").read_text())
    assert saved["uncertain_count"] == len(saved["uncertain"]) == report["uncertain_count"]
    assert (tmp_path / "out/rom_overlay.png").exists()


@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")
def test_verilog_returns_the_words(tmp_path):
    words = [int(v) for v in np.random.default_rng(8).integers(0, 1 << 60, 100)]
    (tmp_path / "rom.v").write_text(verilog(words, 70, ["note"]))
    (tmp_path / "tb.v").write_text("""module tb; reg clk=0; reg [6:0] a; wire [69:0] d; integer i;
      die2rtl_rom r(clk,a,d);
      initial for (i=0;i<100;i=i+1) begin a=i; #1 clk=1; #1 clk=0; $display("%h", d); end
    endmodule""")
    subprocess.run(["iverilog", "-o", "sim", "rom.v", "tb.v"], cwd=tmp_path, check=True)
    out = subprocess.run(["vvp", "sim"], cwd=tmp_path, check=True, capture_output=True, text=True)
    assert [int(v, 16) for v in out.stdout.split()] == words
