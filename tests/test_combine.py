import cv2
import numpy as np
import pytest

from die2rom.combine import OVERLAP, SAME_BITS, agreement, align, in_view, overlap_match, slide, stitch, surest
from die2rom.rom import read_rom
from tests.test_rom import _bits, _photo

ROWS, COLS, PAD = 32, 64, 60


def _shot(photo, degrees, seed, dust=0, view=np.s_[:, :]):
    """Another shot of the same die: turned, a little smaller, noisy and with its own dust.

    Returns it with the matrix that takes px of the photo to px of the shot.
    """
    rng = np.random.default_rng(seed)
    h, w = photo.shape[:2]
    shot = photo.copy()
    for _ in range(dust):
        at = int(rng.integers(PAD, w - PAD)), int(rng.integers(PAD, h - PAD))
        cv2.circle(shot, at, 6, (20, 20, 20), -1)
    turn = np.vstack([cv2.getRotationMatrix2D((w / 2, h / 2), degrees, 0.95), [0, 0, 1]])
    shot = cv2.warpPerspective(shot, turn, (w, h), borderMode=cv2.BORDER_REPLICATE).astype(float)
    shot = np.clip(0.85 * shot + rng.normal(0, 4, shot.shape), 0, 255).astype(np.uint8)
    top, left = view[0].start or 0, view[1].start or 0
    return shot[view], np.array([[1, 0, -left], [0, 1, -top], [0, 0, 1.0]]) @ turn


def _die(seed):
    """Bits, a photo of them with room around, and the corners of the array."""
    bits = _bits(ROWS, COLS, seed=seed)
    array = _photo(bits, seed=seed)
    photo = cv2.copyMakeBorder(array, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT)
    h, w = array.shape[:2]
    corners = np.float32([[(0, 0), (w, 0), (w, h), (0, h)]]) + PAD
    return bits, photo, corners


def _place(corners, matrix):
    return cv2.perspectiveTransform(corners, matrix)[0].round().astype(int).ravel().tolist()


@pytest.mark.parametrize("degrees", [-4, 3, 90, 180])
def test_lines_up_turned_photos(degrees):
    _, photo, corners = _die(1)
    shot, matrix = _shot(photo, degrees, seed=2)
    found = align(photo, shot)
    off = cv2.perspectiveTransform(corners, found) - cv2.perspectiveTransform(corners, matrix)
    # Well within a cell of 10 px.
    assert np.abs(off).max() < 1.5


def test_other_dies_do_not_line_up():
    # Falsification: the same kind of array with other contents, and a flat photo.
    photo, other = _die(3)[1], _die(4)[1]
    assert align(photo, other) is None
    assert align(photo, np.full_like(photo, 90)) is None


def test_overlap_tells_a_slip_by_one_cell():
    # Falsification: cells repeat, so a slip of one cell looks right to the eye.
    _, photo, _ = _die(18)
    shot, matrix = _shot(photo, 2, seed=19)
    assert overlap_match(photo, shot, matrix) >= OVERLAP
    for right, down in ((10, 0), (0, 14), (160, 0)):
        slip = matrix @ np.array([[1, 0, right], [0, 1, down], [0, 0, 1.0]])
        assert overlap_match(photo, shot, slip) < OVERLAP


def test_overlap_of_nothing_does_not_match():
    # Adversarial: photos side by side, a collapsed matrix, and a flat photo.
    photo = _die(20)[1]
    h, w = photo.shape[:2]
    apart = np.array([[1, 0, 2.0 * w], [0, 1, 0], [0, 0, 1]])
    collapsed = np.array([[1, 0, 0], [0, 1e-9, h / 2], [0, 0, 1.0]])
    for matrix in (apart, collapsed):
        assert overlap_match(photo, photo, matrix) < OVERLAP
    assert overlap_match(photo, np.full_like(photo, 90), np.eye(3)) < OVERLAP


def test_regression_false_match_misplaced_a_tile(monkeypatch):
    # Battleship: two tiles that do not touch had enough chance matches to be joined 67 cells off.
    _, photo, _ = _die(21)
    w = photo.shape[1]
    left, right = photo[:, :w * 4 // 10], photo[:, w * 6 // 10:]
    wrong = np.array([[1, 0, -30.0], [0, 1, 0], [0, 0, 1]])
    monkeypatch.setattr("die2rom.combine.cv2.findHomography",
                        lambda a, *_, **__: (wrong, np.ones(len(a), np.uint8)))
    monkeypatch.setattr("die2rom.combine.DISTINCT", 1.0)
    whole, out = stitch([left, right])
    assert out == [1] and whole.shape == left.shape


def test_dust_in_one_photo_shows_in_another(tmp_path):
    bits, photo, corners = _die(5)
    first, matrix = _shot(photo, -2, seed=6, dust=40)
    paths = []
    for i, (degrees, seed) in enumerate([(3, 7), (-3, 8)]):
        paths.append(tmp_path / f"{i}.png")
        cv2.imwrite(str(paths[-1]), _shot(photo, degrees, seed, dust=40)[0])
    cv2.imwrite(str(tmp_path / "first.png"), first)
    place = _place(corners, matrix)
    alone, _, _ = read_rom(tmp_path / "first.png", tmp_path / "a", ROWS, COLS, corners=place)
    got, _, report = read_rom(tmp_path / "first.png", tmp_path / "b", ROWS, COLS, corners=place,
                              also=[(path,) for path in paths])
    assert (alone != bits).sum() >= 5
    assert (got != bits).sum() <= (alone != bits).sum() // 4
    assert all(photo["used"] and photo["cells_seen"] >= 0.9 * bits.size for photo in report["also"])
    # Where photos contradict each other the cell stays on the list.
    assert report["uncertain_count"] >= report["photos_disagree"] > 0


def test_a_photo_of_a_part_helps_there(tmp_path):
    bits, photo, corners = _die(9)
    h, w = photo.shape[:2]
    part, _ = _shot(photo, 2, seed=10, view=np.s_[:, :w * 6 // 10])
    cv2.imwrite(str(tmp_path / "whole.png"), photo)
    cv2.imwrite(str(tmp_path / "part.png"), part)
    got, _, report = read_rom(tmp_path / "whole.png", tmp_path, ROWS, COLS, corners=_place(corners, np.eye(3)),
                              also=[(tmp_path / "part.png",)])
    assert (got == bits).all()
    assert 0.3 * bits.size <= report["also"][0]["cells_seen"] <= 0.7 * bits.size


def test_photo_of_another_rom_is_not_used(tmp_path):
    # Adversarial: a clean photo of another chip, placed by hand, must not change a bit.
    (bits, photo, corners), (_, other, _) = _die(11), _die(12)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    cv2.imwrite(str(tmp_path / "other.png"), other)
    place = _place(corners, np.eye(3))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, ROWS, COLS, corners=place,
                              also=[(tmp_path / "other.png", *place)])
    assert (got == bits).all() and report["photos_disagree"] == 0
    assert not report["also"][0]["used"] and report["also"][0]["agreement"] < SAME_BITS
    # Left to line up by itself, it is refused.
    with pytest.raises(ValueError, match="line up"):
        read_rom(tmp_path / "die.png", tmp_path, ROWS, COLS, corners=place, also=[(tmp_path / "other.png",)])


def test_regression_part_read_inverted(tmp_path, monkeypatch):
    # EVA-11: one part came out with marks and blanks swapped, and was thrown away.
    bits, photo, corners = _die(13)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    monkeypatch.setattr("die2rom.rom.read_on_grid",
                        lambda *_: (np.where(bits, -1.0, 1.0), np.ones(bits.shape)))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, ROWS, COLS, corners=_place(corners, np.eye(3)),
                              also=[(tmp_path / "die.png",)])
    assert (got == bits).all() and report["also"][0]["used"] and report["photos_disagree"] == 0


def test_regression_pairs_started_a_line_off(tmp_path, monkeypatch):
    # MYK-82: the second photo's grid began one column late, so 53% of cells agreed instead of 99%.
    bits, photo, corners = _die(14)
    cv2.imwrite(str(tmp_path / "die.png"), photo)
    z = np.where(bits, 1.0, -1.0)
    ys, xs = np.indices(bits.shape) * [[[14.0]], [[10.0]]]
    reads = [(z, xs, ys), (np.roll(z, -1, axis=1), xs + 10, ys)]
    monkeypatch.setattr("die2rom.rom.read_pairs", lambda *_: (*reads.pop(0), np.ones(bits.shape), []))
    got, _, report = read_rom(tmp_path / "die.png", tmp_path, ROWS, COLS, pairs=True,
                              corners=_place(corners, np.eye(3)), also=[(tmp_path / "die.png",)])
    assert (got == bits).all() and report["also"][0]["agreement"] == 1
    assert report["also"][0]["cells_seen"] == ROWS * (COLS - 1)


def test_slide_moves_whole_lines():
    values = np.arange(12.0).reshape(3, 4)
    moved = slide(values, 1, -2)
    assert (moved[1:, :2] == values[:2, 2:]).all() and np.isnan(moved).sum() == 8
    assert (slide(values, 0, 0) == values).all() and np.isnan(slide(values, 5, 0)).all()


def test_surest_takes_the_clearest_photo():
    nan = np.nan
    z = [np.array([[0.9, -0.3, -1.0, nan]]), np.array([[1.0, 0.8, 1.0, 0.7]])]
    odd = [np.array([[1.0, 1.0, 9.0, nan]]), np.array([[2.0, 1.0, 1.0, 1.0]])]
    best, oddness, differ = surest(list(zip(z, odd)))
    assert best.tolist() == [[0.9, 0.8, 1.0, 0.7]] and oddness.tolist() == [[1, 1, 1, 1]]
    # The unseen cell is no contradiction.
    assert differ.tolist() == [[False, True, True, False]]


def test_agreement_counts_the_rarer_kind():
    # Falsification: with few marks, a read without any still agrees on most cells.
    z = np.full((10, 10), -1.0)
    z[0, :5] = 1
    assert agreement(z, np.full((10, 10), -1.0)) == 0
    assert agreement(z, z) == 1 and agreement(z, np.full((10, 10), np.nan)) == 0


def test_in_view_keeps_whole_lines():
    xs, ys = np.arange(20) * 10 + 5.0, np.arange(10) * 10 + 5.0
    seen = np.ones((100, 200), bool)
    assert in_view(seen, xs, ys) == (0, 10, 0, 20)
    seen[:, 143:] = False
    assert in_view(seen, xs, ys) == (0, 10, 0, 14)
    assert in_view(np.zeros_like(seen), xs, ys) is None


def test_stitches_tilted_quarters():
    _, photo, _ = _die(15)
    h, w = photo.shape[:2]
    views = [np.s_[top:top + h * 13 // 20, left:left + w * 13 // 20]
             for top in (0, h * 7 // 20) for left in (0, w * 7 // 20)]
    shots = [_shot(photo, degrees, 16 + i, view=view)
             for i, (degrees, view) in enumerate(zip((0, 2, -2, 1), views))]
    whole, left = stitch([shot for shot, _ in shots] + [_die(17)[1]])
    # The photo of another die is left out.
    assert left == [4]
    # Compare the middle of the result with one undivided shot in the same frame.
    matrix = align(whole, shots[0][0])
    back = cv2.warpPerspective(whole, matrix, (w, h)).astype(float)
    truth = _shot(photo, 0, seed=30)[0].astype(float)
    middle = np.s_[PAD:h - PAD, PAD:w - PAD]
    assert np.corrcoef(back[middle].ravel(), truth[middle].ravel())[0, 1] > 0.9


def test_bad_places_fail(tmp_path):
    cv2.imwrite(str(tmp_path / "die.png"), np.zeros((100, 100, 3), np.uint8))
    with pytest.raises(ValueError, match="--also takes"):
        read_rom(tmp_path / "die.png", tmp_path, 8, 8, also=[("x.png", 1, 2)])
    with pytest.raises(ValueError, match="several banks"):
        read_rom(tmp_path / "die.png", tmp_path, 8, 8, box=[(0, 0, 40, 90), (50, 0, 40, 90)], also=[("x.png",)])


def test_regression_unfilled_mosaic_dropped_a_tile():
    # A mosaic is black where no photo has been yet; that must not count against the next tile.
    _, photo, _ = _die(22)
    whole, seen = photo.copy(), np.ones(photo.shape[:2], bool)
    seen[:, photo.shape[1] // 3:] = False
    whole[~seen] = 0
    assert overlap_match(whole, photo, np.eye(3)) < OVERLAP <= overlap_match(whole, photo, np.eye(3), seen)
