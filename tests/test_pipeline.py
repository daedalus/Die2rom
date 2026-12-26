import json

import cv2
import numpy as np
import pytest

from die2rom.pipeline import (
    CHANNELS,
    PITCHES,
    analyze,
    estimate_tilt,
    find_regions,
    iter_tiles,
    lattice,
    level,
    merge_coarse,
    normalize_colors,
    periodicity_map,
)

ARRAY = (320, 256, 384, 320)   # x, y, w, h
PITCH = (12, 16)


@pytest.fixture(scope="module")
def die():
    """Random blocks with one lattice of cells at ARRAY."""
    rng = np.random.default_rng(0)
    noise = rng.integers(60, 190, (120, 160), np.uint8)
    gray = cv2.resize(noise, (1280, 960), interpolation=cv2.INTER_NEAREST)
    x, y, w, h = ARRAY
    yy, xx = np.mgrid[:h, :w]
    cells = (xx % PITCH[0] < PITCH[0] // 2) & (yy % PITCH[1] < PITCH[1] // 2)
    gray[y:y + h, x:x + w] = np.where(cells, 190, 70)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def run(image, tmp_path, **kwargs):
    path = tmp_path / "die.png"
    cv2.imwrite(str(path), image)
    return analyze(path, tmp_path / "out", **kwargs)


def test_tiles_cover_image():
    seen = np.zeros((700, 1000), int)
    for _, _, crop in iter_tiles(seen, 256, 32):
        crop += 1
    assert seen.min() >= 1


@pytest.mark.parametrize("overlap", [-1, 256, 300])
def test_bad_overlap_rejected(overlap):
    with pytest.raises(ValueError):
        next(iter_tiles(np.zeros((500, 500)), 256, overlap))


def test_tile_size_does_not_change_measurements(die):
    die = die[200:600, 200:680]
    maps, coarse = periodicity_map(die, 4096)[:2]
    assert coarse.any()
    for tile in (100, 257, 512):
        tiled = periodicity_map(die, tile)
        np.testing.assert_array_equal(tiled[0], maps)
        np.testing.assert_array_equal(tiled[1], coarse)


def test_finds_array_and_pitch(die, tmp_path):
    regions = run(die, tmp_path)["regions"]
    # Random texture can look periodic by chance in a few windows; keep that small.
    assert sum(r["area_px"] for r in regions[1:]) < 0.05 * regions[0]["area_px"]
    x, y, w, h = regions[0]["bbox_xywh"]
    ax, ay, aw, ah = ARRAY
    ix = min(x + w, ax + aw) - max(x, ax)
    iy = min(y + h, ay + ah) - max(y, ay)
    assert ix * iy / (w * h + aw * ah - ix * iy) > 0.7
    assert regions[0]["median_pitch_px"] == list(PITCH)


def test_grouped_cells_report_the_cell_pitch(tmp_path):
    """A strap every 8 cells repeats more strongly than the cells; report the cell."""
    rng = np.random.default_rng(4)
    gray = cv2.resize(rng.integers(60, 190, (120, 160), np.uint8), (1280, 960),
                      interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[:512, :640]
    cells = (xx % 14 < 7) & (yy % 18 < 9)
    gray[200:712, 320:960] = np.where(cells, 170, 80)
    gray[200:712, 320:960][:, (xx[0] % 112) < 5] = 255     # strap: 8 cells + gap
    top = run(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), tmp_path, save_tiles=False)["regions"][0]
    assert top["median_pitch_px"] == pytest.approx([14, 18], abs=1)


def test_flat_and_parallel_lines_are_not_arrays(tmp_path):
    flat = np.full((600, 600, 3), 128, np.uint8)
    lines = flat.copy()
    lines[:, np.arange(600) % 12 < 6] = 200
    assert run(flat, tmp_path)["regions"] == []
    assert run(lines, tmp_path)["regions"] == []


def test_outputs_and_stale_tiles(die, tmp_path):
    run(die, tmp_path, tile=300, overlap=20)
    meta = run(die, tmp_path, tile=1024, overlap=128)
    out = tmp_path / "out"
    assert len(list((out / "tiles").iterdir())) == meta["tiles_written"]
    assert json.loads((out / "regions.json").read_text()) == meta
    assert (out / "overview.png").exists() and (out / "periodicity.png").exists()
    assert "No electrical connectivity" in (out / "candidate.v").read_text()


@pytest.mark.parametrize("angle", [-3.0, 1.2])
def test_tilted_die_is_leveled_and_mapped_back(die, tmp_path, angle):
    tilted, matrix = level(die, angle)
    assert estimate_tilt(tilted) == pytest.approx(-angle, abs=0.2)
    meta = run(tilted, tmp_path, save_tiles=False)
    x, y, w, h = ARRAY
    true = cv2.transform(np.array([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], float),
                         matrix)[0]
    # Same tolerance as the window size used to find it.
    assert np.abs(np.array(meta["regions"][0]["corners_xy"]) - true).max() <= meta["window_px"]


def test_level_die_is_not_rotated(die, tmp_path):
    assert run(die, tmp_path, save_tiles=False)["leveling_rotation_deg"] == 0


def test_min_area_share_and_confidence(die, tmp_path):
    meta = run(die, tmp_path, min_area="1%", save_tiles=False)
    assert meta["min_area_px"] == 1280 * 960 // 100
    assert [r["confidence"] for r in meta["regions"]] == ["normal"]


def test_large_cells_are_found_by_the_coarse_pass(tmp_path):
    rng = np.random.default_rng(1)
    gray = cv2.resize(rng.integers(60, 190, (120, 160), np.uint8), (1280, 960),
                      interpolation=cv2.INTER_NEAREST)
    yy, xx = np.mgrid[:500, :600]
    gray[230:730, 340:940] = np.where((xx % 50 < 25) & (yy % 50 < 25), 190, 70)
    top = run(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), tmp_path, save_tiles=False)["regions"][0]
    assert top["median_pitch_px"] == pytest.approx([50, 50], abs=4)
    assert top["area_px"] > 0.6 * 500 * 600


def _box(x, y, w, h):
    return {"id": "", "bbox_xywh": [x, y, w, h], "area_px": w * h}


def test_merge_coarse():
    left, right, crumb = _box(0, 0, 40, 100), _box(60, 0, 40, 100), _box(200, 0, 10, 10)

    def boxes(regions):
        return [r["bbox_xywh"] for r in regions]

    # Two arrays already found are not glued together.
    assert boxes(merge_coarse([left, right], [_box(0, 0, 100, 100)])) == boxes([left, right])
    # A fragment gives way to the larger array around it.
    assert boxes(merge_coarse([left, crumb], [_box(190, 0, 80, 90)])) == [[190, 0, 80, 90],
                                                                         [0, 0, 40, 100]]


def _maps(score=0.0):
    m = np.zeros((90, 90, CHANNELS), np.float32)
    m[..., 0], m[..., PITCHES] = score, 20
    return m


def _find(maps, coarse=None):
    coarse = _maps() if coarse is None else coarse
    return find_regions(maps, coarse, 64, 16, (1488, 1488), 0.35, 5000)


def test_faint_area_needs_width():
    wide, narrow, dim = _maps(), _maps(), _maps(0.2)
    wide[20:50, 20:50, 0] = 0.3
    narrow[20:50, 20:26, 0] = 0.3
    found = _find(wide)
    assert [r["confidence"] for r in found] == ["faint"]
    assert _find(narrow) == [] and _find(dim) == []
    assert _find(_maps(), narrow) == []


def test_faint_area_replaces_fragments_but_coarse_does_not():
    even, fragment = _maps(), _maps()
    even[20:50, 20:50, 0] = 0.3
    # Scores just over the threshold, so blurring cannot widen it into a faint area.
    fragment[30:38, 30:38, 0] = 0.37
    both = np.maximum(even, fragment)
    box = _find(fragment)[0]["bbox_xywh"]
    assert [r["confidence"] for r in _find(both)] == ["faint"]
    # Seen only by the coarse pass, the same faint area must not remove the box.
    assert box in [r["bbox_xywh"] for r in _find(fragment, even)]


def test_strong_region_is_not_graded_faint():
    m = _maps()
    m[20:50, 20:50, 0] = 0.5
    assert [r["confidence"] for r in _find(m)] == ["normal"]


def test_shallow_regions_at_the_border_are_graded_edge():
    pads, deep, inner = _maps(), _maps(), _maps()
    pads[0:8, 20:60, 0] = 0.5      # a strip along the top
    deep[0:40, 20:60, 0] = 0.5     # touches the border but reaches far in
    inner[12:20, 20:60, 0] = 0.5   # the same strip away from the border
    assert [[r["confidence"] for r in _find(m)] for m in (pads, deep, inner)] == [
        ["edge"], ["normal"], ["normal"]]


def test_normalize_colors_removes_a_cast(die, tmp_path):
    ramp = np.dstack([np.tile(np.arange(256, dtype=np.uint8), (64, 1))] * 3)
    yellow = (ramp * [0.4, 0.9, 1.0]).astype(np.uint8)
    blue = (ramp * [1.0, 0.8, 0.5]).astype(np.uint8)
    a, b = (normalize_colors(x).astype(int) for x in (yellow, blue))
    assert np.abs(a - b).max() <= 6
    assert np.abs(a[..., 0] - a[..., 2]).max() <= 6
    flat = np.full((64, 64, 3), 90, np.uint8)
    flat[::2] += 2
    assert np.ptp(normalize_colors(flat)) <= 16

    tinted = (die * [0.5, 0.8, 1.0]).astype(np.uint8)
    meta = run(tinted, tmp_path, even_colors=True)
    assert meta["colors_normalized"] and meta["region_count"] == 1


def test_half_empty_box_is_low():
    m = _maps()
    m[20:60, 20:30, 0] = m[50:60, 20:60, 0] = 0.6     # an L shape
    assert [r["confidence"] for r in _find(m)] == ["low"]


def _cells(noise, repeat=True):
    """A 9 x 9 grid of 150 x 130 px cells full of random detail."""
    rng = np.random.default_rng(1)
    def cell():
        return cv2.resize(rng.integers(0, 256, (26, 30), np.uint8), (150, 130),
                          interpolation=cv2.INTER_NEAREST).astype(np.float32)
    one = cell()
    rows = [np.hstack([one if repeat else cell() for _ in range(9)]) for _ in range(9)]
    grid = np.vstack(rows)
    return np.clip(grid + rng.normal(0, noise, grid.shape), 0, 255).astype(np.uint8)


def test_lattice_measures_cells_larger_than_a_window():
    strength, px, py = lattice(_cells(40), 64)
    assert strength > 0.35 and abs(px - 150) <= 3 and abs(py - 130) <= 3
    assert lattice(_cells(40, repeat=False), 64)[0] < 0.25
    assert lattice(np.full((400, 400), 90, np.uint8), 64)[0] == 0


def test_agreeing_windows_need_a_lattice():
    coarse = _maps(0.15)
    coarse[..., 1:3] = np.random.default_rng(2).integers(4, 80, (90, 90, 2))
    coarse[20:65, 20:65, 1:3] = 50
    def find(tile):
        image = np.random.default_rng(3).integers(0, 256, (1488, 1488), np.uint8)
        image[250:1420, 130:1480] = tile
        return find_regions(_maps(), coarse, 64, 16, image.shape, 0.35, 5000,
                            cv2.merge([image] * 3))
    found = find(_cells(20))
    assert [r["confidence"] for r in found] == ["faint"]
    assert abs(found[0]["median_pitch_px"][0] - 150) <= 3
    assert find(_cells(20, repeat=False)) == []
