"""Combine photos of one die: line them up, stitch them, and pick the surest read of each cell.

Dust, glare and blur differ from photo to photo, so a cell lost in one often shows in another.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

SIDE = 1600            # px; photos are reduced to this to look for the same spots in both
SPOTS = 12000          # spots looked for in each photo
DISTINCT = 0.75        # a match must be this much closer than the next best, as cells all look alike
NEAR = 3.0             # px, in the reduced photo, that a matched spot may be off
MATCHES = 50           # fewer matching spots do not count: 10 pairs of other chips gave up to 18
OVERLAP = 0.6          # least likeness where photos overlap; dusty true fits gave 0.83, chance ones 0
REACH = 40             # px, in the reduced photo; a better fit this near means the wrong cell
SLACK = 2              # px, in the reduced photo, that the best fit may be off
STRETCH = 1.1          # a fit that stretches a photo more than this one way comes from too thin an overlap
DETAIL = (1, 8)        # px, in the reduced photo; blurs between which the detail that is compared lies
OVERLAP_PX = 1000      # an overlap of fewer px, in the reduced photo, proves nothing
LEAST = 0.05           # confidence below which cells count as equally unsure
SAME_BITS = 0.9        # photos of one ROM agree on at least this share of marks and of blanks


def _reduced(image):
    """A photo in grey, reduced to SIDE: (grey, reduction)."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, SIDE / max(grey.shape))
    return cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def _spots(image):
    """Distinct spots of a photo: (positions in px, descriptions, reduction)."""
    grey, scale = _reduced(image)
    # Even out light and dark parts, as exposures differ.
    grey = cv2.createCLAHE(3, (8, 8)).apply(grey)
    points, about = cv2.SIFT_create(SPOTS).detectAndCompute(grey, None)
    return (np.float32([p.pt for p in points]).reshape(-1, 2) + 0.5) / scale - 0.5, about, scale


def overlap_match(first, other, matrix, known=None):
    """How alike two photos are where they overlap: 1 = the same, 0 = unrelated or misplaced.

    known is a mask of the px of the first that show something, for a mosaic that is not full yet.
    """
    (a, scale_a), (b, scale_b) = _reduced(first), _reduced(other)
    small = np.diag([scale_b, scale_b, 1]) @ matrix @ np.diag([1 / scale_a, 1 / scale_a, 1])
    b, seen = bring(b, small, a.shape[1::-1])
    if known is not None:
        seen &= cv2.resize(known.astype(np.uint8), a.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    # Blurring draws in what lies outside, so make that plain and keep off the edge.
    if seen.any():
        a, b = (np.where(seen, i, i[seen].mean()) for i in (a, b))
    seen = cv2.erode(seen.astype(np.uint8), np.ones((9, 9), np.uint8), borderValue=0) > 0
    if seen.sum() < OVERLAP_PX:
        return 0.0
    fine, coarse = DETAIL
    a, b = (cv2.GaussianBlur(i, (0, 0), fine) - cv2.GaussianBlur(i, (0, 0), coarse)
            for i in (a.astype(np.float32), b.astype(np.float32)))
    a, b = (np.where(seen, i - i[seen].mean(), 0) for i in (a, b))
    size = float(np.sqrt((a ** 2).sum() * (b ** 2).sum()))
    if not size:
        return 0.0

    # Likeness for each small shift; if another one fits better, this is the wrong cell.
    padded = [cv2.copyMakeBorder(i, 0, REACH, 0, REACH, cv2.BORDER_CONSTANT) for i in (a, b)]
    joint = np.fft.irfft2(np.conj(np.fft.rfft2(padded[1])) * np.fft.rfft2(padded[0]), padded[0].shape)
    near = np.roll(joint, (REACH, REACH), (0, 1))[:2 * REACH + 1, :2 * REACH + 1] / size
    down, right = np.unravel_index(near.argmax(), near.shape)
    if max(abs(down - REACH), abs(right - REACH)) > SLACK:
        return 0.0
    return float(near[REACH, REACH])


def _stretch(shape, matrix):
    """How far from its true shape a photo comes out: 1 = not at all, 2 = twice as long one way."""
    h, w = shape[:2]
    try:
        back = np.linalg.inv(matrix)
    except np.linalg.LinAlgError:
        return np.inf
    corners = cv2.perspectiveTransform(np.float32([[(0, 0), (w, 0), (w, h), (0, h)]]), back)[0]
    sides = np.hypot(*(np.roll(corners, -1, axis=0) - corners).T) / (w, h, w, h)
    return float(sides.max() / max(sides.min(), 1e-9))


def align(first, other, known=None):
    """Matrix that takes px of the first photo to px of the other, or None if they do not match."""
    (a, about_a, _), (b, about_b, scale) = _spots(first), _spots(other)
    if about_a is None or about_b is None or min(len(a), len(b)) < MATCHES:
        return None
    pairs = [p for p, q in cv2.BFMatcher().knnMatch(about_a, about_b, k=2)
             if p.distance < DISTINCT * q.distance]
    if len(pairs) < MATCHES:
        return None
    cv2.setRNGSeed(0)
    matrix, good = cv2.findHomography(a[[p.queryIdx for p in pairs]], b[[p.trainIdx for p in pairs]],
                                      cv2.RANSAC, NEAR / scale, maxIters=5000)
    if matrix is None or good.sum() < MATCHES:
        return None
    # Cells repeat, so many spots can agree on a wrong place; the photos themselves tell.
    if _stretch(other.shape, matrix) > STRETCH or overlap_match(first, other, matrix, known) < OVERLAP:
        return None
    return matrix


def bring(other, matrix, size):
    """The other photo as seen from the first, and where it has something to show."""
    how = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP
    seen = cv2.warpPerspective(np.full(other.shape[:2], 255, np.uint8), matrix, size, flags=how)
    return cv2.warpPerspective(other, matrix, size, flags=how), seen == 255


def in_view(seen, xs, ys):
    """Largest run of rows and columns that a photo shows whole: (row, row end, column, column end).

    Found by dropping the side that is most hidden until none is; None if too little is left.
    """
    h, w = seen.shape
    near = np.array([-0.6, 0.6])
    at_x = (xs[:, None] + near * np.median(np.diff(xs))).round().astype(int).clip(0, w - 1)
    at_y = (ys[:, None] + near * np.median(np.diff(ys))).round().astype(int).clip(0, h - 1)
    # A cell is hidden if one of its corners is.
    hidden = 1 - seen[at_y[:, None, :, None], at_x[None, :, None, :]].all(axis=(2, 3))
    r0, r1, c0, c1 = 0, len(ys), 0, len(xs)
    while min(r1 - r0, c1 - c0) >= 4:
        part = hidden[r0:r1, c0:c1]
        sides = [part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()]
        worst = int(np.argmax(sides))
        if sides[worst] == 0:
            return r0, r1, c0, c1
        r0, r1, c0, c1 = r0 + (worst == 0), r1 - (worst == 1), c0 + (worst == 2), c1 - (worst == 3)
    return None


def agreement(z, other):
    """Share of marks or of blanks, whichever is lower, that two reads agree on where both see."""
    both = np.isfinite(z) & np.isfinite(other)
    same = (z > 0) == (other > 0)
    kinds = [same[both & (z > 0)], same[both & (z <= 0)]]
    return min((float(kind.mean()) for kind in kinds if len(kind)), default=0.0)


def slide(values, down, right):
    """Move an array by whole rows and columns; what comes in from outside is NaN."""
    h, w = values.shape
    moved = np.full((h, w), np.nan)
    moved[max(0, down):h + min(0, down), max(0, right):w + min(0, right)] = values[
        max(0, -down):h + min(0, -down), max(0, -right):w + min(0, -right)]
    return moved


def surest(reads):
    """Take each cell from the photo that shows it best; reads are (confidence, oddness), NaN = unseen.

    Returns (confidence, oddness, whether the photos disagree). Averages do worse: a cell
    under dust is not a weak vote but a wrong one.
    """
    z, odd = (np.stack(part) for part in zip(*reads))
    unsure = np.where(np.isfinite(z), odd / np.maximum(np.abs(z), LEAST), np.inf)
    best = unsure.argmin(axis=0)[None]
    differ = (z > 0).any(axis=0) & (z <= 0).any(axis=0)
    return np.take_along_axis(z, best, 0)[0], np.take_along_axis(odd, best, 0)[0], differ


def stitch(photos):
    """Join overlapping photos in the frame of the first; returns (image, photos left out)."""
    whole = photos[0]
    seen = np.ones(whole.shape[:2], bool)
    left = list(range(1, len(photos)))
    while left:
        # A photo may only touch one that is added later, so go round until none fits.
        for i in left:
            matrix = align(whole, photos[i], seen)
            if matrix is not None:
                break
        else:
            break
        left.remove(i)
        h, w = photos[i].shape[:2]
        corners = cv2.perspectiveTransform(np.float32([[(0, 0), (w, 0), (w, h), (0, h)]]),
                                           np.linalg.inv(matrix))[0]
        # Grow the canvas to hold the new photo.
        height, width = whole.shape[:2]
        low = np.floor(np.minimum(corners.min(axis=0), 0)).astype(int)
        high = np.ceil(np.maximum(corners.max(axis=0), (width, height))).astype(int)
        edges = (-low[1], high[1] - height, -low[0], high[0] - width)
        whole = cv2.copyMakeBorder(whole, *map(int, edges), cv2.BORDER_CONSTANT)
        seen = np.pad(seen, (edges[:2], edges[2:]))
        shift = np.array([[1, 0, low[0]], [0, 1, low[1]], [0, 0, 1.0]])
        new, shown = bring(photos[i], matrix @ shift, whole.shape[1::-1])
        # Match its brightness and contrast to what is there, then fill only what was missing.
        both = seen & shown
        old, now = whole[both].astype(float), new[both].astype(float)
        matched = (new - now.mean(axis=0)) * (old.std(axis=0) / (now.std(axis=0) + 1e-9)) + old.mean(axis=0)
        fill = shown & ~seen
        whole[fill] = matched[fill].clip(0, 255).round().astype(np.uint8)
        seen |= shown
    return whole, left


def main():
    p = argparse.ArgumentParser(description="Stitch overlapping photos of one die, tilted or not")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True, help="image to write, in the frame of the first photo")
    args = p.parse_args()
    photos = [cv2.imread(str(path), cv2.IMREAD_COLOR) for path in args.images]
    for path, photo in zip(args.images, photos):
        if photo is None:
            p.error(f"cannot read image: {path}")
    whole, left = stitch(photos)
    if not cv2.imwrite(str(args.out), whole):
        p.error(f"cannot write image: {args.out}")
    print(f"wrote {args.out}, {whole.shape[1]} x {whole.shape[0]}")
    for i in left:
        print(f"warning: {args.images[i]} does not match the others and was left out")


if __name__ == "__main__":
    main()
