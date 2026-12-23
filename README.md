# Die2RTL — image-to-circuit reverse-engineering prototype

**Status:** research prototype, not a transistor extractor and not a claim of recovered RTL.

This version is an auditable image-analysis front end. It:
1. loads a die photograph without resizing it, and levels it if it is tilted by 0.3° to 5°;
2. measures 2-D texture periodicity on a fixed grid of windows, tile by tile;
3. groups periodic windows into candidate regions with a cell pitch in pixels;
4. exports region metadata, an annotated overview and a periodicity heatmap;
5. writes overlapping contrast-enhanced tiles for inspection;
6. emits a deliberately conservative Verilog scaffold.

The window grid is global, so `--tile` affects memory and speed but never the regions found.
A second pass at half resolution covers cells too large for the first.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python -m die2rtl.cli path/to/die.png --out runs/die1 --tile 1024 --overlap 128
```

Options: `--threshold` (periodicity score needed to join a region, default 0.35),
`--min-area` (source px or a share such as `1%`, default `0.25%`), `--no-tiles`, `--no-deskew`.
`--overlap` only affects the saved tile images.

Outputs:
- `overview.png`: downscaled overview (longest side 1600 px) with numbered candidate boxes;
  thick red is normal confidence, thin yellow is low
- `periodicity.png`: heatmap of the periodicity score
- `regions.json`: source-pixel coordinates, score, pitch and confidence for each region.
  On a leveled photo `corners_xy` is the exact box and `bbox_xywh` its upright bounds
- `tiles/`: enhanced tiles for inspection
- `candidate.v`: safe RTL scaffold (no invented logic)

Tests: `pip install pytest && python -m pytest`

## Important interpretation rules

- Candidate regions are image-structure hypotheses, not labels such as ROM, RAM, CPU, or ALU.
- A single top-metal die image generally cannot expose transistor connectivity.
- `candidate.v` is intentionally a stub. Generating functional RTL requires extracted connectivity and validated logic, not visual resemblance.
- Use multiple delayered images (one per layer) and physical scale calibration for serious netlist reconstruction.

## Known limits

- Only repeated cells are found. Random logic, pads and buses are not reported.
- Cells finer than about 4 px are missed. The large ROM-like blocks on the 80186 and 80286
  photos below are examples; a higher-resolution photo is needed.
- Neighbouring arrays can merge into one box, and one array can be split into several.
- Regions under 1% of the image are marked low confidence. In the photos below, 8 of those 32
  were bent or diagonal wire buses, which look periodic along both axes; most of the rest were
  real repeats. `--min-area 1%` drops them all. The 1% line was chosen on these same photos.
- Top-layer metal can hide the cells beneath it, so a box may follow the metal pattern instead.
- The reported pitch may be a whole multiple of the true cell pitch.

## Photos tried

Regions found with default settings, by confidence. There is no ground truth here; the boxes were only
checked by eye. The photos are not included, and each has its own license.

| Photo | Size (px) | Normal | Low | Source |
|---|---|---|---|---|
| Intel 4004 | 670 × 488 | 3 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 8008 | 3565 × 2549 | 2 | 5 | [Ken Shirriff](https://www.righto.com/2016/12/die-photos-and-analysis-of_24.html) |
| Intel 8080 | 5000 × 4359 | 1 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 8085A | 2938 × 2160 | 2 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 80186 | 2418 × 2160 | 1 | 5 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 80286 | 2179 × 2160 | 2 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| MOS 6502D, surface | 1500 × 1635 | 1 | 0 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |
| MOS 6502D, substrate | 1500 × 1635 | 0 | 2 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |
| Fujitsu MBL8742H | 2799 × 2160 | 2 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am9080A | 2786 × 2160 | 2 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am2901C | 2652 × 2790 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Data General microNOVA | 3276 × 3052 | 2 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am8088 | 5000 × 5323 | 6 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fairchild 68A00 | 10000 × 9655 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD D87C51 | 10000 × 7157 | 2 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel AT89S51 (hazy, 1.05° tilt) | 4509 × 5497 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel ATtiny84A | 7022 × 7159 | 3 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel AT90CAN32 | 8530 × 7881 | 1 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |

A stand-in image at the D8742's full size (13,730 × 17,792) ran in 268 s with 1.5 GB of RAM on
4 cores. The D8742 photo itself has not been run yet.

## Dataset attribution

The proposed initial specimen is the Intel D8742 die photograph by Zom-B, Wikimedia Commons,
CC BY-SA 4.0:
https://commons.wikimedia.org/wiki/File:D8742_microscope_die_shot.png

The original is 13,730 × 17,792 pixels and was stitched from 336 microscope photographs.
If you redistribute the photograph or derivatives, retain attribution and comply with CC BY-SA 4.0.
