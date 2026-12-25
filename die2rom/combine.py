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
LEAST = 0.05           # confidence below which cells count as equally unsure
SAME_BITS = 0.9        # photos of one ROM agree on at least this share of marks and of blanks


def _spots(image):
    """Distinct spots of a photo: (positions in px, descriptions, reduction)."""
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, SIDE / max(grey.shape))
    grey = cv2.resize(grey, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Even out light and dark parts, as exposures differ.
    grey = cv2.createCLAHE(3, (8, 8)).apply(grey)
    points, about = cv2.SIFT_create(SPOTS).detectAndCompute(grey, None)
    return (np.float32([p.pt for p in points]).reshape(-1, 2) + 0.5) / scale - 0.5, about, scale


def align(first, other):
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
            matrix = align(whole, photos[i])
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
