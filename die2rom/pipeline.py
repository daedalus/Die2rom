"""Tiled die-photo analysis.

The detector looks for 2-D periodic texture (repeated cells), which can be
measured from one photograph. It does not identify what a structure does.

Measurements are made on windows laid out on one global grid. Tiles only decide
which windows are computed together, so tile size never changes the result.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

WINDOWS_PER_SIDE = 24      # window size is about 1/24 of the longer image side
WINDOW_RANGE = (48, 512)   # px
MIN_LAG = 4                # px; shorter repeats are indistinguishable from blur
LOW_CONTRAST_STD = 4.0     # grey levels; flatter windows get a score of 0
MAX_TILT = 5.0             # degrees searched either side of level
MIN_TILT = 0.3             # degrees; the estimate is only good to about 0.15
SMALL_REGION = 0.01        # share of the image; wire buses can pass below this
FAINT_MARGIN = 0.10        # how far below the threshold an even, wide area may score
FAINT_CELLS = 9            # grid cells; the narrowest faint area accepted
FAINT_CELLS_COARSE = 12    # the same for the quarter-resolution pass
CHANNELS = 6               # per window: score, x lag, y lag, std, x cell, y cell
PITCHES = [1, 2, 4, 5]     # the channels in px
MIN_FILL = 0.5             # arrays are rectangles; emptier boxes are doubtful
AGREE_CELLS = 21           # grid cells; neighbourhood whose windows vote on the pitch
AGREE_SCORE = 0.10         # windows below this do not vote
AGREE_GROW = 0.5           # share of agreeing votes needed to join an area
AGREE_SEED = 0.7           # share some part of the area must reach
LATTICE = 0.35             # repeat strength an agreeing area must show as a whole
EDGE_GAP = 0.03            # share of the longer side; nearer than this touches the edge
EDGE_DEPTH = 0.17          # regions at the edge that reach no deeper are likely pads
FUNDAMENTAL = 0.6          # share of the best repeat's strength a shorter repeat needs
                           # to be reported as the cell pitch


def _starts(length, tile, step):
    last = max(0, length - tile)
    return sorted(set(range(0, last + 1, step)) | {last})


def iter_tiles(image, tile, overlap):
    """Yield (x, y, crop) for overlapping tiles that cover the whole image."""
    if not 0 <= overlap < tile:
        raise ValueError(f"overlap must be in [0, tile); got {overlap} for tile {tile}")
    h, w = image.shape[:2]
    for y in _starts(h, tile, tile - overlap):
        for x in _starts(w, tile, tile - overlap):
            yield x, y, image[y:y + tile, x:x + tile]


def normalize_colors(image):
    """Stretch each color channel to the full range, removing a yellow or blue cast."""
    step = max(1, max(image.shape[:2]) // 1500)
    curves = []
    for channel in range(3):
        low, high = np.percentile(image[::step, ::step, channel], (1, 99))
        # The floor on the span keeps noise in a nearly flat channel from blowing up.
        curve = (np.arange(256) - low) * 255 / max(high - low, 32)
        curves.append(np.clip(curve, 0, 255).astype(np.uint8))
    return cv2.LUT(image, np.stack(curves, axis=1).reshape(256, 1, 3))


def estimate_tilt(image):
    """Return the rotation in degrees that levels the die's wiring.

    Row and column sums change most sharply when wires line up with the axes.
    """
    h, w = image.shape[:2]
    scale = min(1.0, 1600 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray -= cv2.GaussianBlur(gray, (0, 0), 8)
    h, w = gray.shape
    # A disc keeps the content the same at every angle.
    yy, xx = np.ogrid[:h, :w]
    gray *= (yy - h / 2) ** 2 + (xx - w / 2) ** 2 < (0.45 * min(h, w)) ** 2

    def sharpness(angle):
        turned = cv2.warpAffine(gray, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1), (w, h))
        return sum(float((np.diff(turned.sum(axis)) ** 2).sum()) for axis in (0, 1))

    coarse = max(np.arange(-MAX_TILT, MAX_TILT + 0.01, 0.25), key=sharpness)
    return round(float(max(coarse + np.arange(-0.25, 0.26, 0.05), key=sharpness)), 2)


def level(image, angle):
    """Rotate by angle on an enlarged canvas; return (image, 2x3 matrix)."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    cos, sin = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_w, new_h = int(np.ceil(w * cos + h * sin)), int(np.ceil(w * sin + h * cos))
    matrix[:, 2] += (new_w - w) / 2, (new_h - h) / 2
    return cv2.warpAffine(image, matrix, (new_w, new_h)), matrix


def to_source(regions, matrix, shape):
    """Convert region boxes from the leveled frame to source pixels, in place."""
    h, w = shape
    inverse = cv2.invertAffineTransform(matrix)
    for r in regions:
        x, y, rw, rh = r["bbox_xywh"]
        box = np.array([[[x, y], [x + rw, y], [x + rw, y + rh], [x, y + rh]]], np.float64)
        corners = np.rint(cv2.transform(box, inverse)[0]).astype(int)
        x0, y0 = np.clip(corners.min(axis=0), 0, (w, h))
        x1, y1 = np.clip(corners.max(axis=0), 0, (w, h))
        r["bbox_xywh"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
        r["corners_xy"] = corners.tolist()


def window_geometry(h, w):
    """Return (window, stride) in px for an image of this size."""
    size = int(np.clip(max(h, w) / WINDOWS_PER_SIDE, *WINDOW_RANGE))
    size = max(8, min(size, h, w) // 8 * 8)
    if size > min(h, w):
        raise ValueError(f"Image is too small to analyze: {w}x{h}")
    return size, size // 4


def _axis_peak(profile):
    """Prominence and lag of the best repeat, and the cell lag, in a 1-D autocorrelation.

    Prominence is measured from the lowest point before the peak, so parallel
    wires, which stay correlated along their length, score near 0 on that axis.
    Arrays built in groups (cells plus a strap every few columns) often repeat
    most strongly at the group. The cell lag is the shortest repeat nearly as
    strong as the best; it is only reported, never scored.
    """
    floor = np.minimum.accumulate(profile)
    rise = profile - floor
    rise[:MIN_LAG] = 0
    # Only a true local maximum counts, not a slope cut off by the lag limit.
    rise[-1] = 0
    rise[1:-1][(profile[1:-1] < profile[:-2]) | (profile[1:-1] < profile[2:])] = 0
    lag = int(np.argmax(rise))
    cell = int(np.argmax(rise >= FUNDAMENTAL * rise[lag])) if rise[lag] > 0 else lag
    return float(np.clip(rise[lag], 0, 1)), lag, cell


def _autocorrelate(patch):
    """Autocorrelation of a square float32 patch, zero-padded, unit zero lag."""
    n = patch.shape[0]
    padded = np.zeros((2 * n, 2 * n), np.float32)
    padded[:n, :n] = patch
    spectrum = cv2.dft(padded, nonzeroRows=n)
    acf = cv2.idft(cv2.mulSpectrums(spectrum, spectrum, 0, conjB=True))
    return acf / max(float(acf[0, 0]), 1e-6)


def window_metrics(win, taper, taper_acf):
    """Return (lattice score, x lag, y lag, intensity std, x cell pitch, y cell pitch).

    The lags are the strongest repeats; windows vote with them. The cell
    pitches are the shortest strong repeats and are only reported.
    """
    win = win.astype(np.float32)
    std = float(win.std())
    if std < LOW_CONTRAST_STD:
        return 0.0, 0, 0, std, 0, 0
    n = win.shape[0]
    # Remove shading larger than the lags of interest, then autocorrelate.
    flat = (win - cv2.GaussianBlur(win, (0, 0), n / 8)) * taper
    acf = _autocorrelate(flat)
    m = n // 3
    # +/-2 px across the axis tolerates slight rotation of the die.
    band = np.arange(-2, 3)
    along_x = (acf[band, :m] / taper_acf[band, :m]).max(axis=0)
    along_y = (acf[:m, band] / taper_acf[:m, band]).max(axis=1)
    px, lag_x, cell_x = _axis_peak(along_x)
    py, lag_y, cell_y = _axis_peak(along_y)
    return float(np.sqrt(px * py)), lag_x, lag_y, std, cell_x, cell_y


def _measure(image, tile, size, stride):
    """Measure every window on the grid, one tile per task."""
    h, w = image.shape[:2]
    rows, cols = (h - size) // stride + 1, (w - size) // stride + 1
    maps = np.zeros((rows, cols, CHANNELS), np.float32)

    hann = np.hanning(size + 2)[1:-1].astype(np.float32)
    taper = np.outer(hann, hann)
    taper_acf = _autocorrelate(taper)
    per_tile = max(1, (tile - size) // stride + 1)   # windows per tile side

    def run(origin):
        r0, c0 = origin
        r1, c1 = min(rows, r0 + per_tile), min(cols, c0 + per_tile)
        oy, ox = r0 * stride, c0 * stride
        crop = image[oy:(r1 - 1) * stride + size, ox:(c1 - 1) * stride + size]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        for r in range(r0, r1):
            for c in range(c0, c1):
                y, x = r * stride - oy, c * stride - ox
                maps[r, c] = window_metrics(gray[y:y + size, x:x + size], taper, taper_acf)

    origins = [(r, c) for r in range(0, rows, per_tile) for c in range(0, cols, per_tile)]
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(run, origins))
    return maps


def _measure_reduced(image, tile, size, stride, factor, grid):
    """Measure a downscaled copy, sampled onto the full-resolution window grid."""
    h, w = image.shape[0] // factor, image.shape[1] // factor
    if min(h, w) < size:
        return np.zeros((*grid, CHANNELS), np.float32)
    reduced = cv2.resize(image[:h * factor, :w * factor], (w, h), interpolation=cv2.INTER_AREA)
    maps = _measure(reduced, tile, size, stride)
    maps[..., PITCHES] *= factor    # pitches back to source px
    # Match cells by the source position of their window centres.
    pick = []
    for n, m in zip(grid, maps.shape[:2]):
        centre = (np.arange(n) * stride + size / 2) / factor
        pick.append(np.clip(np.round((centre - size / 2) / stride), 0, m - 1).astype(int))
    return maps[np.ix_(*pick)]


def periodicity_map(image, tile):
    """Return (maps, coarse, window, stride); both maps have shape (rows, cols, CHANNELS).

    maps keeps the better of a full- and a half-resolution pass. coarse is a
    quarter-resolution pass for very large cells. It is kept apart because its
    wide windows blur neighbouring arrays into one.
    """
    size, stride = window_geometry(*image.shape[:2])
    maps = _measure(image, tile, size, stride)
    grid = maps.shape[:2]
    half = _measure_reduced(image, tile, size, stride, 2, grid)
    better = half[..., 0] > maps[..., 0]
    maps[better] = half[better]
    return maps, _measure_reduced(image, tile, size, stride, 4, grid), size, stride


def _overlap(a, b):
    ax, ay, aw, ah = a["bbox_xywh"]
    bx, by, bw, bh = b["bbox_xywh"]
    return (max(0, min(ax + aw, bx + bw) - max(ax, bx))
            * max(0, min(ay + ah, by + bh) - max(ay, by)))


def merge_coarse(regions, coarse_regions, replace=True):
    """Add coarse regions that the finer ones do not already explain.

    A coarse region is dropped if finer boxes cover half of it. Otherwise it
    replaces the fragments lying mostly inside it, unless replace is False.
    """
    merged = list(regions)
    for c in coarse_regions:
        area = c["bbox_xywh"][2] * c["bbox_xywh"][3]
        if sum(_overlap(c, r) for r in merged) >= 0.5 * area:
            continue
        if replace:
            merged = [r for r in merged
                      if _overlap(c, r) < 0.5 * r["bbox_xywh"][2] * r["bbox_xywh"][3]]
        merged.append(c)
    merged.sort(key=lambda r: -r["area_px"])
    return [{**r, "id": f"region_{i:04d}"} for i, r in enumerate(merged)]


def propose_regions(maps, size, stride, shape, threshold, min_area,
                    margin_below=0.0, min_cells=3, exclude=()):
    """Group neighbouring high-scoring windows into candidate regions.

    margin_below lowers the bar for joining a region. Regions whose mean score
    is still under threshold are graded "faint". min_cells is the narrowest
    area kept, in grid cells. Cells inside the exclude regions are ignored.
    """
    h, w = shape
    # A window speaks for the stride-sized cell at its centre.
    margin = (size - stride) // 2
    score = cv2.blur(maps[..., 0], (3, 3))
    mask = (score >= threshold - margin_below).astype(np.uint8)
    for e in exclude:
        x, y, ew, eh = e["bbox_xywh"]
        c0, r0 = (x - margin) // stride, (y - margin) // stride
        mask[r0:r0 + -(-eh // stride), c0:c0 + -(-ew // stride)] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((min_cells, min_cells), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    regions = []
    for i in range(1, count):
        c, r, cw, ch, cells = (int(v) for v in stats[i])
        area = cells * stride * stride
        if area < min_area:
            continue
        x, y = c * stride + margin, r * stride + margin
        member = maps[labels == i]
        mean_score = float(member[:, 0].mean())
        if margin_below and mean_score < threshold:
            confidence = "faint"
        else:
            solid = area >= SMALL_REGION * h * w and cells >= MIN_FILL * cw * ch
            confidence = "normal" if solid else "low"
        regions.append({
            "bbox_xywh": [x, y, min(cw * stride, w - x), min(ch * stride, h - y)],
            "area_px": area,
            "confidence": confidence,
            "bbox_fill": round(cells / (cw * ch), 3),
            "periodicity_score": round(mean_score, 4),
            "median_pitch_px": [int(np.median(member[:, 4])), int(np.median(member[:, 5]))],
            "intensity_std": round(float(member[:, 3].mean()), 2),
            "structure": "periodic_texture",
            "semantic_label": "unclassified_candidate",
            "evidence_mode": "image_only",
        })
    regions.sort(key=lambda r: -r["area_px"])
    return [{"id": f"region_{i:04d}", **r} for i, r in enumerate(regions)]


def pitch_agreement(maps):
    """Share of the windows around each cell that agree on its pitch, per cell.

    The lower of the two axes counts. Chance peaks land on scattered pitches, so
    wide agreement is evidence even where every single score is weak.
    """
    votes = maps[..., 0] >= AGREE_SCORE
    axes = []
    for axis in (1, 2):
        pitch = maps[..., axis]
        best = np.zeros(pitch.shape, np.float32)
        for p in np.unique(pitch[votes]):
            same = (votes & (np.abs(pitch - p) <= max(1.5, 0.05 * p))).astype(np.float32)
            share = cv2.boxFilter(same, -1, (AGREE_CELLS, AGREE_CELLS),
                                  borderType=cv2.BORDER_CONSTANT)
            best = np.maximum(best, share)
        axes.append(best)
    return np.minimum(*axes)


def lattice(gray, size):
    """Return (strength, x pitch, y pitch) of the repeat across a whole area.

    Unlike a window, this sees lags up to half the area, so it can measure cells
    larger than any window can, and only a true array stays in step throughout.
    """
    scale = min(1.0, 512 / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    flat = small.astype(np.float32)
    flat -= cv2.GaussianBlur(flat, (0, 0), max(4, size * scale / 3))
    limit = 3 * float(flat.std())
    if limit < 1e-3:
        return 0.0, 0, 0
    flat = np.clip(flat, -limit, limit)
    h, w = flat.shape

    def correlate(patch):
        spectrum = np.fft.rfft2(patch, (2 * h, 2 * w))
        return np.fft.irfft2(np.abs(spectrum) ** 2, (2 * h, 2 * w))

    acf = correlate(flat) / np.maximum(correlate(np.ones_like(flat)), 1)
    acf /= acf[0, 0]
    band = np.arange(-2, 3)
    shortest = max(MIN_LAG, int(size * scale / 6))
    found = []
    for profile in (acf[band, :w // 2].max(axis=0), acf[:h // 2, band].max(axis=1)):
        tail = profile[shortest:]
        if len(tail) < 8:
            return 0.0, 0, 0
        rise = tail - np.median(tail)
        # Multiples of the pitch peak too; take the first that is nearly as strong.
        first = int(np.argmax(rise >= 0.8 * rise.max()))
        first += int(np.argmax(rise[first:first + MIN_LAG]))
        found.append((float(rise.max()), round((first + shortest) / scale)))
    return min(found[0][0], found[1][0]), found[0][1], found[1][1]


def agreeing_regions(image, coarse, size, stride, min_area):
    """Find arrays of very large cells from windows that agree on a pitch."""
    h, w = image.shape[:2]
    margin = (size - stride) // 2
    share = pitch_agreement(coarse)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (share >= AGREE_GROW).astype(np.uint8), connectivity=4)
    regions = []
    for i in range(1, count):
        c, r, cw, ch, cells = (int(v) for v in stats[i])
        member = labels == i
        if cells * stride * stride < min_area or share[member].max() < AGREE_SEED:
            continue
        x, y = c * stride + margin, r * stride + margin
        rw, rh = min(cw * stride, w - x), min(ch * stride, h - y)
        crop = cv2.cvtColor(image[y:y + rh, x:x + rw], cv2.COLOR_BGR2GRAY)
        strength, pitch_x, pitch_y = lattice(crop, size)
        if strength < LATTICE:
            continue
        regions.append({
            "bbox_xywh": [x, y, rw, rh],
            "area_px": cells * stride * stride,
            "confidence": "faint",
            "bbox_fill": round(cells / (cw * ch), 3),
            "periodicity_score": round(float(coarse[member][:, 0].mean()), 4),
            "median_pitch_px": [pitch_x, pitch_y],
            "intensity_std": round(float(coarse[member][:, 3].mean()), 2),
            "structure": "periodic_texture",
            "semantic_label": "unclassified_candidate",
            "evidence_mode": "image_only",
        })
    return regions


def grade_edges(regions, shape):
    """Regrade shallow regions along the image border as "edge", in place.

    Bond pads, their drivers and meshed power rails repeat, but are not arrays.
    """
    h, w = shape
    for r in regions:
        x, y, rw, rh = r["bbox_xywh"]
        gap = min(x, y, w - x - rw, h - y - rh)
        depth = min(x + rw, y + rh, w - x, h - y)
        if gap <= EDGE_GAP * max(h, w) and depth <= EDGE_DEPTH * max(h, w):
            r["confidence"] = "edge"
    return regions


def find_regions(maps, coarse, size, stride, shape, threshold, min_area, image=None):
    """Combine the passes: clear regions first, then wide areas that score lower.

    Chance matches rarely stay above a lowered bar across a wide area, so width
    stands in for the missing score. Given the image, also look for arrays whose
    cells are too large to score well in any window.
    """
    def propose(m, smallest, **kwargs):
        return propose_regions(m, size, stride, shape, threshold, smallest, **kwargs)

    # A coarse window spans about 1/6 of the image side, so small finds mean little.
    coarse_min = max(min_area, SMALL_REGION * shape[0] * shape[1])
    regions = merge_coarse(propose(maps, min_area), propose(coarse, coarse_min))
    # A faint area may replace fragments of the same array...
    regions = merge_coarse(regions, propose(
        maps, min_area, margin_below=FAINT_MARGIN, min_cells=FAINT_CELLS))
    # ...but a coarse one is too blurred for that and only fills uncovered space.
    regions = merge_coarse(regions, propose(
        coarse, coarse_min, margin_below=FAINT_MARGIN, min_cells=FAINT_CELLS_COARSE,
        exclude=regions), replace=False)
    if image is not None:
        regions = merge_coarse(
            regions, agreeing_regions(image, coarse, size, stride, coarse_min))
    return grade_edges(regions, shape)


def _write_overviews(image, maps, regions, size, stride, matrix, out_dir):
    h, w = image.shape[:2]
    scale = min(1600 / max(h, w), 1.0)
    dims = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(image, dims, interpolation=cv2.INTER_AREA)

    # Place each window's score at its centre; borders hold the nearest score.
    margin = (size - stride) / 2
    gx, gy = np.meshgrid(np.arange(dims[0]) / scale, np.arange(dims[1]) / scale)
    lx = matrix[0, 0] * gx + matrix[0, 1] * gy + matrix[0, 2]
    ly = matrix[1, 0] * gx + matrix[1, 1] * gy + matrix[1, 2]
    lx = np.clip((lx - margin) / stride - 0.5, 0, maps.shape[1] - 1).astype(np.float32)
    ly = np.clip((ly - margin) / stride - 0.5, 0, maps.shape[0] - 1).astype(np.float32)
    score = cv2.remap(maps[..., 0].copy(), lx, ly, cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((np.clip(score, 0, 1) * 255).astype(np.uint8),
                             cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(str(out_dir / "periodicity.png"), cv2.addWeighted(small, 0.4, heat, 0.6, 0))

    for i, r in enumerate(regions):
        corners = np.rint(np.array(r["corners_xy"]) * scale).astype(np.int32)
        color, width = {"normal": ((0, 0, 255), 3), "faint": ((255, 255, 0), 2),
                        "low": ((0, 220, 255), 1), "edge": ((255, 0, 255), 1)}[r["confidence"]]
        cv2.polylines(small, [corners], True, color, width, cv2.LINE_AA)
        x, y = (int(v) for v in corners[0])
        for color, width in (((0, 0, 0), 5), ((255, 255, 255), 2)):
            cv2.putText(small, str(i), (x + 6, y + 26), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, color, width, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "overview.png"), small)


def analyze(image_path, out_dir, tile=1024, overlap=128, min_area=None,
            threshold=0.35, save_tiles=True, deskew=True, even_colors=False):
    """Analyze one die photo. min_area is in px, or a string like "1%"."""
    image_path, out_dir = Path(image_path), Path(out_dir)
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    if even_colors:
        image = normalize_colors(image)
    h, w = image.shape[:2]
    if min_area is None:
        min_area = "0.25%"
    if isinstance(min_area, str) and min_area.endswith("%"):
        min_area = float(min_area[:-1]) / 100 * h * w
    min_area = int(min_area)
    tiles = iter_tiles(image, tile, overlap)
    first = next(tiles)             # rejects a bad tile/overlap before any work

    out_dir.mkdir(parents=True, exist_ok=True)
    tilt = estimate_tilt(image) if deskew else 0.0
    leveled, matrix = image, np.eye(2, 3)
    if abs(tilt) >= MIN_TILT:
        leveled, matrix = level(image, tilt)
    else:
        tilt = 0.0
    maps, coarse, size, stride = periodicity_map(leveled, tile)
    shape = leveled.shape[:2]
    regions = find_regions(maps, coarse, size, stride, shape, threshold, min_area,
                           leveled)
    better = coarse[..., 0] > maps[..., 0]
    maps[better] = coarse[better]   # the heatmap shows the best of all passes
    to_source(regions, matrix, (h, w))
    del leveled

    tile_count = 0
    if save_tiles:
        tile_dir = out_dir / "tiles"
        tile_dir.mkdir(exist_ok=True)
        for stale in tile_dir.glob("tile_*_x*_y*.png"):
            stale.unlink()
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        for x, y, crop in (first, *tiles):
            enhanced = clahe.apply(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            cv2.imwrite(str(tile_dir / f"tile_{tile_count:05d}_x{x}_y{y}.png"), enhanced)
            tile_count += 1

    _write_overviews(image, maps, regions, size, stride, matrix, out_dir)
    metadata = {
        "input": image_path.name,
        "width_px": w, "height_px": h,
        "tile_size": tile, "overlap": overlap, "tiles_written": tile_count,
        "window_px": size, "stride_px": stride,
        "leveling_rotation_deg": tilt,
        "colors_normalized": even_colors,
        "threshold": threshold, "min_area_px": min_area,
        "region_count": len(regions),
        "warning": "Regions are heuristic image structures, not verified circuit blocks.",
        "regions": regions,
    }
    (out_dir / "regions.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (out_dir / "candidate.v").write_text(verilog_scaffold(regions))
    low, faint, edge = (sum(r["confidence"] == k for r in regions)
                        for k in ("low", "faint", "edge"))
    print(f"Image: {w}x{h}; leveled by: {tilt} deg; window: {size}px; "
          f"tiles written: {tile_count}; candidate regions: {len(regions)} ({low} low confidence, {faint} faint, {edge} edge)")
    print(f"Results: {out_dir.resolve()}")
    return metadata


def verilog_scaffold(regions):
    return f"""// die2rom generated scaffold
// Candidate image regions: {len(regions)}
// No electrical connectivity has been established.
// Do not treat this module as the recovered chip.
module die2rom_candidate (
    input  wire clk,
    input  wire rst_n,
    input  wire [7:0] observed_inputs,
    output wire [7:0] observed_outputs
);
    // TODO: Replace only after netlist evidence and validation.
    assign observed_outputs = 8'h00;
endmodule
"""
