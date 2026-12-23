# Die2RTL — image-to-circuit reverse-engineering prototype

**Status:** research prototype, not a transistor extractor and not a claim of recovered RTL.

This version is an auditable image-analysis front end. It:
1. loads a die photograph without resizing it;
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
`--min-area` (source px, default 0.25% of the image), `--no-tiles`.
`--overlap` only affects the saved tile images.

Outputs:
- `overview.png`: downscaled overview (longest side 1600 px) with numbered candidate boxes
- `periodicity.png`: heatmap of the periodicity score
- `regions.json`: source-pixel coordinates, score and pitch for each region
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
- Small regions can be chance matches. Trust large regions with high scores first.
- The reported pitch may be a whole multiple of the true cell pitch.

## Photos tried

Regions found with default settings. There is no ground truth here; the boxes were only
checked by eye. The photos are not included, and each has its own license.

| Photo | Size (px) | Regions | Source |
|---|---|---|---|
| Intel 4004 | 670 × 488 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Timeline_on_Intel_chips) |
| Intel 8008 | 3565 × 2549 | 7 | [Ken Shirriff](https://www.righto.com/2016/12/die-photos-and-analysis-of_24.html) |
| Intel 8080 | 5000 × 4359 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Timeline_on_Intel_chips) |
| Intel 8085A | 2938 × 2160 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Timeline_on_Intel_chips) |
| Intel 80186 | 2418 × 2160 | 6 | [CPU Graveyard](https://happytrees.org/dieshots/Timeline_on_Intel_chips) |
| Intel 80286 | 2179 × 2160 | 4 | [CPU Graveyard](https://happytrees.org/dieshots/Timeline_on_Intel_chips) |
| MOS 6502D, surface | 1500 × 1635 | 1 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |
| MOS 6502D, substrate | 1500 × 1635 | 2 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |

A stand-in image at the D8742's full size (13,730 × 17,792) ran in 268 s with 1.5 GB of RAM on
4 cores. The D8742 photo itself has not been run yet.

## Dataset attribution

The proposed initial specimen is the Intel D8742 die photograph by Zom-B, Wikimedia Commons,
CC BY-SA 4.0:
https://commons.wikimedia.org/wiki/File:D8742_microscope_die_shot.png

The original is 13,730 × 17,792 pixels and was stitched from 336 microscope photographs.
If you redistribute the photograph or derivatives, retain attribution and comply with CC BY-SA 4.0.
