# die2rom — image-to-circuit reverse-engineering prototype

I, Darío Clavijo can only take credit for prompting several LLMs to make this piece of work.

**Status:** research prototype, not a transistor extractor and not a claim of a recovered circuit.
The one exception is mask ROM contents; see [Read a mask ROM](#read-a-mask-rom).

This version is an auditable image-analysis front end. It:
1. loads a die photograph without resizing it, and levels it if it is tilted by 0.3° to 5°;
2. measures 2-D texture periodicity on a fixed grid of windows, tile by tile;
3. groups periodic windows into candidate regions with a cell pitch in pixels;
4. exports region metadata, an annotated overview and a periodicity heatmap;
5. writes overlapping contrast-enhanced tiles for inspection;
6. emits a deliberately conservative Verilog scaffold.

The window grid is global, so `--tile` affects memory and speed but never the regions found.
A second pass at half resolution covers larger cells. A third at quarter resolution covers very
large ones, and only adds a region where the finer passes explain less than half of it.
Last, areas scoring up to 0.10 below `--threshold` are accepted if they are wide and unbroken
(about a tenth of the longer image side). They are graded `faint`.
Cells too large to score in any window are found another way: many windows must agree on the same
repeat distance, and the whole area must then line up with itself. These are also graded `faint`.
Regions that fill less than half of their box are graded `low`, because arrays are rectangles.
Shallow regions along the photo's border are graded `edge`, whatever they scored: they are usually
bond pads, pad drivers or patterned power rails.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python -m die2rom.cli path/to/die.png --out runs/die1 --tile 1024 --overlap 128
```

Options: `--threshold` (periodicity score needed to join a region, default 0.35),
`--min-area` (source px or a share such as `1%`, default `0.25%`), `--no-tiles`, `--no-deskew`,
`--normalize-colors` (evens out a yellow or blue cast; see known limits).
`--overlap` only affects the saved tile images.

Outputs:
- `overview.png`: downscaled overview (longest side 1600 px) with numbered candidate boxes;
  thick red is normal confidence, thin yellow is low, cyan is faint,
  thin magenta is edge
- `periodicity.png`: heatmap of the periodicity score
- `regions.json`: source-pixel coordinates, score, pitch and confidence for each region.
  On a leveled photo `corners_xy` is the exact box and `bbox_xywh` its upright bounds
- `tiles/`: enhanced tiles for inspection
- `candidate.v`: safe Verilog scaffold (no invented logic)

Tests: `pip install -r requirements-dev.txt && python -m pytest -n auto` (about 4 minutes on 4 cores;
one test needs Icarus Verilog and is skipped without it)

## Read a mask ROM

If each programmed cell shows a visible mark, `die2rom.rom` can read the bits and write a real
Verilog ROM:

```bash
python -m die2rom.rom die.jpg --box 3118 3221 2652 1554 --rows 64 --cols 128 --layout tms1000 --out runs/rom
```

You supply the box around the array, cut to within about a cell, and the number of rows and columns
of bits. For a tilted or skewed photo give its four corners instead, clockwise from the top left:
`--corners X1 Y1 X2 Y2 X3 Y3 X4 Y4`. If the array is split into banks, give one `--corners` per bank, with
`--rows` and `--cols` of one bank. The tool warns if a photo seems tilted. Ground lines between the bits are not counted. The reader places the grid, sorts the cells
into marked and blank without any examples, and lists the cells it is unsure of. Lines may sit in
pairs or have wide gaps between groups, and alternate rows or columns may look different.
Where the first read is not clear, it is repeated with local contrast (each pixel against its
surroundings), which helps when marks fade across the photo. It cannot show bits hidden by dirt or metal.
Arrays of 8192 cells or more are then sorted a second time, taught by the cells of the first pass. On 34
photos with known contents this cut the wrong bits from 196 to 135, and those not marked as uncertain from
33 to 13. A few photos got up to 4 bits worse. Arrays of 512 to 8191 cells get a simpler second pass. On pieces of
2048 cells from six photos it cut the wrong bits from 35 to 23, and those not listed from 14 to 7.

Dirt often darkens the middle of a mark, which then looks like a blank. In a last step every spot of a
cell gets one small vote and spots that look like neither kind get none. A blank with the outline of a mark on all
four sides becomes a mark, always listed as uncertain. On 22 photos with known contents this cut the wrong bits
from 248 to 180, 74 turned rightly and 6 wrongly, and made no photo worse. The thresholds were chosen on
these photos, so expect less on a new one. Marks fully under dirt stay hidden.

A cell read as blank whose middle looks like a mark is listed as uncertain, even where its edges look like
neither. On 24 photos with known contents 131 wrong bits were not listed; this lists 75 of them, 64 on one
photo, and adds 366 right ones to a list of 1954. The rule was chosen on these photos.

Filters add up only one way. On a photo of a TMC0350 with all 131,072 bits known, reads of the same photo through
filters found different marks, but averaging them or letting them vote gave more wrong bits (1158 to 1188) than the
plain read (1051), as did each blur, median, bilateral or contrast filter used in place of it. Dirt hides marks far
more often than it makes them (1006 missed, 45 false), so the outlines of the photo are read as well, and a doubtful
blank with the outline of a mark becomes an uncertain mark. That cut
1051 wrong bits to 747 there, and 338 to 333 on 55 other photos with known contents, where six got better by up to 7
bits and five worse by up to 3. The thresholds were chosen on these photos. Outlines that differ from the first read on more than 1.5% of cells are ignored.

Several photos of one die, or of two chips with the same ROM, read better together:

```bash
python -m die2rom.rom first.jpg --box X Y W H --rows R --cols C --also second.jpg --also third.jpg
```

The others may be turned, tilted, or show only a part. They are lined up with the first by themselves. If that
fails, as with chips etched differently, give the array's box or corners after the file name. Each cell is taken from
the photo that shows it best, and cells on which photos disagree are listed as uncertain. A photo that agrees with
the first on less than 90% of marks or blanks is not used. If no photo shows the whole array, stitch them
first with `python -m die2rom.combine a.jpg b.jpg c.jpg --out whole.png`, then read `whole.png` with `--also` for
each part.

Cells repeat, so photos can seem to fit in the wrong place. A fit is only used if the photos look alike where they
overlap and no small shift looks better. It cannot catch a slip by one cell where a cell is under about 3 px once the
photo is reduced to 1600 px. In a test cut from two real photos every tile was placed at 20% overlap or more; at 10%
some were left out. Overlap photos by 30%.

| Photos | Wrong bits, one photo | Together |
|---|---|---|
| Fabulous Fred, two chips etched differently | 30 and 80 | 1 |
| MYK-82 program, two exposures | 44 (first one) | 31 |
| EVA-11, 4 simulated tilted shots | 17 (first one) | 3 |
| Battleship, the same | 17, 12, 10, 18 | 3 |
| Entex Baseball 1, the same | 35, 25, 78, 22 | 15 |
| EVA-11, 4 simulated parts, stitched | 24, 9, 6, 14, 9 (stitched, then each part) | 10 |
| Battleship, the same | | 7 |
| Entex Baseball 1, the same | 46, 28, 5, 96, 8 | 78 |

The simulated shots are real photos turned by up to 4°, blurred, and given noise and dust of their own. The
last row shows the limit: at about 9 px per cell a bad shot can be sure of wrong bits. Copies of one photo
add nothing.

If someone has published the checksums of a dump, `--dump CRC SHA1` (as [MAME](https://www.mamedev.org/) lists
them) tells whether `rom.bin` matches. If not, it looks for the misread bits. A CRC-32 is 32 linear equations, so any number
of errors among the 48 most doubtful cells is solved for directly, as is up to 14 among the 36 most doubtful plus one anywhere; the SHA-1
picks the right set. Doubt is measured in several ways, each tried in turn. After that comes a wider search: up to 6 among the 200 most doubtful
cells, 3 there and any 2 others, or 6 among the 120 most doubtful and any one other. The changed bits are listed as
`repaired` in `rom.json`; the SHA-1 leaves no doubt about them, but they come from the dump, not from the photo.
The search takes seconds, or a minute or more where it fails. On 7 TI chips with 1 to 7 wrong bits it found all of them.
The solver came later and found 8, 8 and 9 wrong bits on three more, mostly cells under dirt, each in seconds.

If the words have a parity bit, `--parity odd 9 rows` corrects misread bits without a dump: here 9 bits per word, with
all first bits in the top ninth of the rows (`cols`: of the columns). How often parity fails for cells that look alike
to the reader tells how far to trust them, and in a word that fails the likeliest bit is changed. The uncertain list
then holds the cells that parity leaves open. Two errors in one word go unseen.
It refuses to run if fewer than 60% of the words pass, as chance alone gives half. On a dirty photo of an IBM ROM
([Ken Shirriff](https://www.righto.com/2021/03/two-dies-in-one-package-teardown-of.html), 18,432 bits) the differences
from the final version fell from 307 to 123, 117 of them listed as uncertain. That version was itself settled with
parity and may hold about 45 wrong bits.

The contents alone do not give the address order. Repeated word sequences were tried as a guide: in all 9 pieces tested,
from 7 chips, some wrong order had more repeats than the right one. Trace the decoders first.

- `rom.v`: synchronous Verilog ROM; `rom.bin`: the same contents as bytes
- `rom_bits.txt`: the bits as they lie on the die, 1 for a mark
- `rom_overlay.png`: what was read; cyan is a mark, black a blank, magenta uncertain. **Always check it.**
- `rom.json`: grid positions, the uncertain cells and `quality` (good reads are near 0.5 or above; below
  0.3 the tool warns that the bits may show the wiring, not the marks)

`--layout raw` (default) gives one word per physical row. These give words in address order:

| `--layout` | Chips | Rows × columns | Word |
|---|---|---|---|
| `tms1000` | TMS1000, TMS1100 | 64 × 128, 128 × 128 | 8 bits |
| `tms1000c` | TMS1000C (CMOS) | 64 × 128 | 8 bits |
| `tms1400` | TMS1400, TMS1470, TMS1670 | 128 × 256 | 8 bits |
| `tms1700` | TMS1700 | 32 × 128 | 8 bits |
| `tms0980` | TMS0980, TMS1980, TMS0270 | 128 × 144 | 9 bits |
| `myk82` | Mykotronx MYK-82 (Fortezza), needs `--pairs` | 256 × 544 | 32 bits |
| `ucom4` | NEC uCOM-4 (D557L, D650C) | 128 × 128 | 8 bits |
| `d8041` | NEC D8041A | 64 × 128 | 8 bits |
| `dmg` | Game Boy DMG-CPU boot ROM | 16 × 128 | 8 bits |
| `msp430` | TI MSP430F149 boot loader | 64 × 128 | 8 bits |
| `mk51` | Elektronika MK51, Casio FX-2500 | 64 × 352 | 22 bits |
| `hp35` | HP-35 ROM 1818-0006 | 32 × 80 | 10 bits |
| `z8611` | Zilog Z8611, without its test ROM | 130 × 256 | 8 bits |
| `mcs6530` | MOS 6530, data lines at the left | 128 × 64 | 8 bits |
| `kr3600` | SMC KR3600 keyboard encoder | 36 × 100 | 10 bits |
| `tms0800` | TI TMS0801, TMS0855 calculators, needs `--invert`; TMC0805, without | 55 × 64 | 11 bits |
| `tmc0430` | TI TMC0430 GROM (TI-99/4A), 16 straps counted as columns | 128 × 400 | 8 bits |
| `tms6125` | TI CD2610 speech memory (TMS6125), 5 straps counted as columns | 128 × 261 | 8 bits |
| `tmc0350` | TI TMC0350 speech memory (CD2319), 4 straps counted as columns | 256 × 516 | 8 bits |
| `pic7040` | GI PIC7040-510 (TMS7040 type), 7 strap rows left out | 256 × 128 | 8 bits |

The PIC7040's contacts zigzag from row to row, which `--sides` cannot read; its layout is for bits read elsewhere.

The TMS1000 order is Sean Riddle's published bit map. The others were worked out from ROMs that match
[MAME](https://www.mamedev.org/)'s checksums. The MYK-82 order is
[Travis Goodspeed's](https://github.com/travisgoodspeed/myk82rom). The MSP430 and Z8611 orders are the ones in his
[MaskRomTool](https://github.com/travisgoodspeed/maskromtool), the MK51's is
[Tomek Malesinski's](https://github.com/tmalesinski/mk51fx2500re) and the HP-35's is
[Peter Monta's](http://www.pmonta.com/calculators/hp-35/reorder.c). The MOS 6530's follows the
[dissection by Frank Wolf and Dieter (ttlworks)](http://retro.hansotten.nl/6502-sbc/6530-6532/tim-6530-004/6530-004-dissected/),
the KR3600's [Sean Riddle's](https://seanriddle.com/kr3600.html) table, and the TMS0801's
[Veniamin Ilmer's](https://github.com/veniamin-ilmer/decoding_rom). In `rom.bin` a 9, 10 or 11 bit word takes two
bytes and a 22 or 32 bit word four, high byte first. `--invert` reads a mark as 0. `--column-gap EVERY FIRST`
says where ground lines sit, if you know (`16 8` on the TMS1000; `--layout tms1000` and `tms1000c` set it by themselves where
many columns are blank, and `dmg` and `mcs6530` try `8 8` and `16 8` where the first grid leaves out marks). `--row-gap EVERY FIRST` is the same for rows; `tms0800` sets `5 5`, and `tms0980` tries `64 64`
where the first grid leaves out marks, as some of these chips have a strap halfway down. The reader takes the rarer kind of cell for the mark; it warns where
both are about as common, as then all bits may be turned over.
Where straps are as wide as a column but not evenly spaced, count them in `--cols` and drop them after reading, as `tmc0430` does.
Where gaps come in two sizes, as on the OKI M5268 (one after every 8 columns, a wider one after every 32), read each block between
the wide gaps as its own bank, with one `--box` each. Read as one array there, the grid slips and thousands of bits are wrong.

On some chips every contact serves two bits, one above it and one below. Add `--pairs` for those:

```bash
python -m die2rom.rom rom20x7.tif --box 270 400 6590 2360 --rows 256 --cols 544 --pairs --layout myk82 --out runs/myk82
```

`--rows` counts bits, so there is one more row of contacts than half of it. The reader finds gaps between
columns itself and follows small steps where a photo was stitched. `--cols` includes guard columns that
hold contacts; the MYK-82 has one on either side of every 32 columns, and its layout drops them. In
`rom.json` the positions are then averages per row and column.

On others a contact serves the bit to its left and the bit to its right, and is left out where both are blank.
Add `--sides` for those:

```bash
python -m die2rom.rom microcode_crop_01.jpg --box 68 40 6659 6440 --rows 116 --cols 128 --sides --out runs/v20
```

`--cols` counts bits, two per contact. The contacts are read first, then the two sides of each. The read is refused
if many contacts serve neither side, or if one side is always or never marked, as then the grid is off. In drawn
test arrays that happened from 40% marks on.

Many ROMs are split into banks with decoders or drivers between them. Give one `--box` per bank, in any
order; `--rows` and `--cols` then count the bits of one bank, which must be the same for all:

```bash
python -m die2rom.rom die.jpg --box 900 400 2600 1500 --box 4100 400 2600 1500 --rows 64 --cols 64 --layout tms1000
```

The banks are read one by one and joined as they lie on the die, before `--layout` applies. Mirrored banks
are not turned back. A mark gets the same value in every bank, even where most bits of one are set: banks
are compared by the edges a mark has, and the rarer kind over all banks counts as the mark. If marks look
different from bank to bank, all banks are also read together on one shared grid, which helps under the
color fringes of a thin film. `rom.json` lists `bank_quality` from top left to bottom right, and
`banks_alike`; below 0.6 the tool warns.

An array with a gap every few rows can be read the same way, one box per block. On part of the Soviet
581RU2 ([photo](http://www.1801bm1.com/files/retro/581/images/581ru2u.jpg), 22 blocks of 8 × 24 bits),
reading each block alone gave 2206 wrong bits of 4224. Together it was 1, and that one was listed as
uncertain. This was the photo the method was built on, so expect less elsewhere.

`--layout solve --known 0x31,0x10:0x80:0x80` finds the byte order from a few bytes you expect,
such as a first instruction. It tries every rotation and flip, inverted or not, with the five
column layouts of John McMaster's [zorrom](https://github.com/JohnDMcMaster/zorrom) (BSD-2), and
writes the best to `rom.bin` and `rom.v`. `rom.json` lists the top candidates in zorrom's names.
Each byte is `VALUE` (the next address), `ADDR:VALUE` or `ADDR:VALUE:MASK`. It warns unless exactly
one layout matches every known bit; add bytes until it does. Scrambled orders such as the TMS1000's
are not found this way; use the layouts above, or learn the order as follows. `rom_bits.txt` is also valid zorrom input.

If the contents of one chip are known, its order can be learned, scrambled or not, and then used on other chips
with the same array:

```bash
python -m die2rom.order learn runs/known/rom_bits.txt known.bin --out order.json
python -m die2rom.order apply runs/other/rom_bits.txt order.json --out other.bin
```

`--word-bits` sets words other than 8 bits. It finds orders in which each address line flips a fixed set of row and
column lines, if the array holds nothing but the words: leave out straps, guard columns and spare rows. The number of
words must be a power of two, from 32 to 16384. With made-up contents and 1% misreads it found 13 of the 20 layouts
above. `kr3600` and `tms0800` are not of this kind, and `myk82`, `z8611`, `tmc0430`, `tms6125` and `tmc0350` have such extra lines.

On three MOS 6530 dumps, laid out by `mcs6530` with random misreads, the order learned from each read the other two
without error at up to 3% misreads. At 5% two of the three did, and no order was found from the third. It has not been
tried on a photo, nor on a chip whose order is unknown.

It warns if the contents leave the order open, as blank halves do, and refuses contents with fewer than 32 words that
are not blank, because those can match by chance. 8192 bits take about 4 seconds, or 30 if nothing fits; 131,072 bits
about 80 seconds, or 9 minutes (estimated).

Well-known tables in a ROM can be looked for, misread or not:

```bash
python -m die2rom.tables runs/rom/rom.bin
```

It knows the AES and DES tables, the constants of SHA-256 and MD5, nine CRC tables, 16 bit squares, powers of ten and
the hex digits: with either byte first or split into bytes, in every byte or every second one, and with the data lines
inverted or in reverse order. `--table FILE` looks for a piece of your own, such as a part of a related ROM. A table that
is found supports the order the ROM was read in. The bits that differ from it are listed, with their cells if `rom.json` lies
beside `rom.bin`: they are likely misreads, unless the chip has a table of its own. `rom.bin` is not changed.

In made-up ROMs with 5% misreads it found every table each time, but powers of ten and hex digits only 4 times of 5.
In 1 MB of Linux libraries, taken as real code and data, it raised no false hit. It has not found a table in a die photo yet;
three MOS 6530 dumps hold none of these. 64 KB take 4 seconds.

How well it did, against electronic dumps made by Kevin Horton (Kevtris):

| Chip | Photo | Wrong bits |
|---|---|---|
| TMS1000 M32018 | [Visual 6502](http://www.visual6502.org/images/pages/Texas_Instruments_TMS1000_die_shots.html), metal still on | 4 of 7168, all 4 listed as uncertain |
| TMS1100 MP3438A | [Sean Riddle](https://www.seanriddle.com/tms1100.html), badly corroded | 2783 of 16384 (17%), a third of them listed as uncertain |

The M32018 dump has its top bit stuck, so only 7 bits of each byte could be compared.

Shared contacts (`--pairs`), against dumps published by the people who took the photos. Those dumps were
read from photos too:

| Chip | Photo | Wrong bits |
|---|---|---|
| Mykotronx MYK-82, first photo | [Travis Goodspeed](https://github.com/travisgoodspeed/myk82rom) | 64 of 131,072 |
| Mykotronx MYK-82, second photo | the same | 269 of 131,072, about 200 of them in one row that a stitch cuts through |
| Nintendo CIC 3195A, 64 × 96 | [neviksti](https://www.neviksti.com/CIC/3195A/), 30 tiles, stitched first | 44 of 6144 |

Two bits of the MYK-82 dump are taken as errors in the dump, because both photos show the opposite.

Contacts that serve both sides (`--sides`), against a listing made from the same photo by its owner:

| Chip | Photo | Wrong bits |
|---|---|---|
| NEC V20 microcode, two halves | [MartyPC blog, photo by InfoSecDJ](https://martypc.blogspot.com/2026/09/decoding-nec-v20-microcode.html) | 3 of 29,696, all 3 listed as uncertain |

The method was built on this photo, so expect less elsewhere.

Chips from other makers, read with their own `--layout`, against a MAME dump or, for the MSP430, a dump read
from the same photo:

| Chip | Photo | Wrong bits | Of these, listed as uncertain |
|---|---|---|---|
| Game Boy boot ROM | [Travis Goodspeed](https://github.com/travisgoodspeed/gbrom-tutorial), with `--corners` | 0 of 2048 | |
| MSP430F149 boot loader | [Travis Goodspeed](https://github.com/travisgoodspeed/msp430f149rom) | 1 of 8192 | 1 |
| NEC D557L, Fabulous Fred | [Sean Riddle](https://www.seanriddle.com/ffredrom2s.jpg) | 30 of 16,384 | 20 |
| NEC D650C, Computer Gin | [Sean Riddle](https://www.seanriddle.com/mattelgintopmetalremovedroms.jpg) | 87 of 16,384 | 81 |

Nearly all the wrong uCOM-4 bits are marks read as blank.

The `d8041`, `mk51`, `hp35` and `z8611` orders were checked on reads made with other scripts, not with this reader.
No dump of a Z8611 was at hand; its order is supported by a sine table and by code without illegal instructions.

Uneven arrays, with the reader before and after it learned about them. The settings were chosen on these
three photos, so expect less on a new chip:

| Chip | Photo | Wrong bits before | Now | Not listed as uncertain | Checked against |
|---|---|---|---|---|---|
| HP-35 ROM 1818-0006 | [Peter Monta](http://www.pmonta.com/calculators/hp-35/chips/index.html) | 8 of 2560 | 0 | 0 | his listing |
| TI TMS0119 | [ZeptoBars](https://zeptobars.com/en/read/Ti-TMS0119-single-chip-calculator-Texas-Instruments-1971-TI-2500) | 1728 of 3520 | 18 | 3 | a read checked by eye |
| Milandr 1986VE91T | [ZeptoBars](https://zeptobars.com/en/read/MDR32F9Q2I-1986VE91T-whats-inside-russian-arm) | 2687 of 8192 | 76 | 41 | a corrected read |

Many of the wrong Milandr cells look clean and empty in the photo, so doubt cannot be raised. All three reads
warn about marks in a gap; on these chips that is a strap with contacts of its own.

Four reads checked against a dump or listing made without the photo, or by the photo's owner:

| Chip | Photo | Wrong bits | Not listed as uncertain | Checked against |
|---|---|---|---|---|
| MOS 6530-004, metal still on, 6 px a cell | [Hans Otten's site](http://retro.hansotten.nl/6502-sbc/6530-6532/tim-6530-004/6530-004-dissected/) | 0 of 8192 | 0 | [dump](http://retro.hansotten.nl/uploads/riot653x/ROMS/6530-004.bin) |
| SMC KR3600 | [Sean Riddle](https://seanriddle.com/kr3600acid.jpg) | 0 of 3600 | 0 | his listing |
| TI TMS0855 | [Sean Riddle](https://seanriddledecap.blogspot.com/) | 5 of 3520; 868 without `--row-gap` | 0 | [electrical dump](http://www.datamath.org/Chips/ROM/TMS0855_ROM.txt) |
| TI TMC0805 (Sinclair Scientific), metal still on, 6 px a row | [Datamath, photo by John McMaster](http://www.datamath.org/Chips/JPEG_TMS0800.htm) | 12 of 3520 | 1 | [electrical dump](http://www.datamath.org/Chips/ROM/TMC0805_ROM.txt) |

The GROM of the TI-99/4A Disk Manager 2 ([photo](https://seanriddledecap.blogspot.com/), TMC0430) is the coarsest array read so far, 4.3 px a
column. Its text can be read, with 75 of 7640 bits wrong in the words that are plain to see, 35 of them not listed as uncertain, so it does not match
MAME's checksum. A larger photo would be needed.

That photo also showed a new way to fail: the grid lay half a cell off, on the dark edges between the marks, and scored better there. Each mark then
darkens two cells, so hardly any blank stands alone: 1% of the runs of blanks were one cell long, against 36% on the right grid. The reader now
checks this and moves the grid. Among 20 older raw files the same check found one bad file, the CD2705B of the Speak & Read. Read anew, 6 bits
of 18432 were wrong and it has MAME's SHA-1.

Three more old raw files were wrong for plainer reasons, and all three match MAME since: on the TI Programmer the strap halfway down was read as a row, the
box around the CD2701 of the Speak & Spell cut off its last columns, and the Spelling B's TMC0272 had 8 wrong bits, more than the search could then find.

Another 57 reads of TI chips, two of them of one Battleship die, now have the SHA-1 of a MAME dump:

- 5 were exact as read. The rest needed 1 to 30 bits changed, 339 of 761,856 bits (0.04%) in all.
- 279 of the wrong bits were marks read as blank, mostly because dirt covered them.
- The uncertain list missed 61 of the 339 (18%), so a bit that is not listed can still be wrong.
- The changes were found by searching for the bits that make the checksum match, so reads with too
  many errors are not counted here. At least 14 more did not match any dump.
- Two photos of the same die are not a check: both Battleship reads had the same 8 wrong bits.

Three ways the grid went wrong on these photos:

- Monkey See uses only half its columns. The grid slipped and moved about a quarter of the bits
  until `--column-gap 16 8` was given; `--layout tms1000` now does so.
- Seven photos had about two extra columns of margin on the left. Every one was misread until the
  margin was cut off with `--box`; six gave a warning, and EVA-11 was silently one column off.
- MP2139 has one more row past the bottom. The grid took it in and left out the row next to the strap
  in the middle, so half the rows were one off. A row left out beside a strap is now put back.

The tool now warns about both. A useful check on a TMS1000 or TMS1100 ROM is its code: a load page
instruction (`0x10` to `0x1F`) is nearly always followed, in program counter order, by a branch or
call (`0x80` and up). That held for 100% of them on the M32018 and 34% on the corroded MP3438A. The
confirmed ROMs gave 57% to 100%. Data tables lower the figure, and it cannot show whole pages in the
wrong order. XL 25, a TMS1000C, gave 60% in the TMS1000 order and 82% in its own. With
`--layout tms1000`, `tms1000c` or `tms1400` the tool prints this figure for each of them that fits the array. On the 9 bit
chips, look for `0x080` to `0x08F` followed by `0x100` and up.

Limits: most reads so far are of TI chips. The bit order of the CIC 3195A is not known here.
The orders of the TMS1500, TP0320 and TP0456 are not known either, so only their raw bits can be read.
Rows that are nearly all full and all empty in turn look like wiring and can be misread.
The uncertain list misses more errors when a photo is badly damaged or the grid is wrong. A photo
cannot show the contents of an EPROM or flash memory, which hold charge, not shapes.

## Ledger of processed photos

A ledger is a CSV file that lists photos by SHA-1, so none is processed twice, whatever its file name:

```bash
python -m die2rom.ledger ledger.csv photos/*.jpg                       # new or known?
python -m die2rom.ledger ledger.csv a.jpg --add unreadable --note "metal hides the bits"
python -m die2rom.rom a.jpg --rows 64 --cols 128 --ledger ledger.csv   # stops if known, else adds it
python crawl.py zeptobars --ledger ledger.csv                          # does not keep known photos
```

`rom.py --again` reads a known photo anyway. The columns are `sha1` (the photo),
`rom_sha1` (the ROM read from it), `result` (`read` or `unreadable`), `rom`, `photo`
(the photo's address) and `note`. A copy that was resized or saved again has another
hash and counts as new. `die2rom.ledger --add` takes `--rom-sha1` for the ROM hash;
`die2rom.rom --ledger` records the hash of the `rom.bin` it writes. Reading a photo again with other bits
adds a line. A ledger without the `rom_sha1` column still works, and gets it when something is added.

## Collect die photos

`die2rom.crawl` collects die photos from the public sites used for this project. It needs only Python 3.9
or later, so `die2rom/crawl.py` can be copied to another machine and run there by itself:

```bash
python crawl.py --list                                # the sites, with what to expect from each
python crawl.py zeptobars 1801bm1 --dry-run           # only list the photos
python crawl.py all --out die_photos --contact you@example.com
```

For each site it writes `images/`, `manifest.csv` (file, URL, page, size, SHA-1, time) and `skipped.csv`
(what was left out and why). Run it again to continue; photos in the manifest are not fetched twice.
`--match`, `--max-pages`, `--max-images`, `--min-kb` and `--max-mb` narrow it down. A whole site can take
many gigabytes.

- It reads each host's `robots.txt` first (as in RFC 9309), also for image hosts and redirects, and never
  requests what is forbidden there. If the rules cannot be read, it leaves the host alone.
- It asks for one thing at a time per host, 3 s apart (`--delay`), or slower if `Crawl-delay` says so. It
  waits as long as `Retry-After` asks, and stops at a host that refuses three times in a row.
- It calls itself `die-photo-crawler` and does not get around bot checks or blocks.
- CPU Graveyard (`happytrees`) forbids the folder its photos are in, so they are only listed. ZeptoBars
  forbids image names starting with `s` or `i`, among others. siliconpr0n.org and Visual 6502 at times show
  a bot check; `archive` reads the Internet Archive's copy of siliconpr0n.org.

`robots.txt` is not a license: check each site's terms before you republish a photo.

## Important interpretation rules

- Candidate regions are image-structure hypotheses, not labels such as ROM, RAM, CPU, or ALU.
- A single top-metal die image generally cannot expose transistor connectivity.
- `candidate.v` is intentionally a stub. Generating a working circuit requires extracted connectivity and validated logic, not visual resemblance.
- Use multiple delayered images (one per layer) and physical scale calibration for serious netlist reconstruction.

## Known limits

- Only repeated cells are found. Random logic is not reported.
- Cells finer than about 4 px are missed. The large ROM-like blocks on the 80186 and 80286
  photos below are examples; a higher-resolution photo is needed.
- Neighbouring arrays can merge into one box, and one array can be split into several.
- The large-cell search was built around the ADSP-1009 multiplier. Besides that it changed only the
  uCOM-4, and it added nothing on 14 later photos, right or wrong. Its boxes can stop short of the
  array's outer rows.
- Regions under 1% of the image are marked low confidence. In the first 18 photos below,
  8 of 32 such regions were bent or diagonal wire buses, which look periodic along both axes;
  most of the rest were real repeats. `--min-area 1%` drops them. The 1% line was chosen on
  those 18 photos.
- Faint boxes are less certain than normal ones. On the 51 photos the rule was tuned on, 3 of 12
  looked wrong. It did well on 14 closely related TI chips (6 of 6), but on 20 dies from other
  makers only 3 of 6 were clearly right. The edge grade now catches 4 of the 6 wrong or
  doubtful ones.
- The edge grade goes by position alone, so a real array at the border can get it, as on the TP0456.
  It expects the photo to be cropped close to the die, and misses pads if there is a wide margin.
- Logic routed on a strict grid can look exactly like a ROM. On the Holtek HT48C06 such an area is
  graded `low` only because of its ragged outline; it fills 0.496 of its box and the limit is 0.5.
  The same rule wrongly lowers one half of the 74189's RAM. None of 18 other chips with dense
  logic got a normal box over it.
- On chips with several metal layers, boxes tend to follow the power grid on top, as on the
  ESP8266, GD32F130, MCS52 and CYBL10563.
- Arrays can be missed, such as the large block on the MicroVAX FPU, or only partly boxed, as on the CD2802.
- `--normalize-colors` rarely matters. Detection uses brightness patterns, so on 99 of the photos
  below it changed the larger boxes on only 4, for better or worse. It is off by default.
- Scans of printed pictures do not work: the printing dots are periodic themselves.
- Very large cells are located only roughly: a quarter-resolution window spans about 1/6 of the
  image side, so a box can overshoot the array or take in a narrow neighbour.
- Top-layer metal can hide the cells beneath it, so a box may follow the metal pattern instead.
- The reported pitch is the shortest repeat at least 60% as strong as the strongest one, so
  arrays built in groups (a strap every few cells) report the cell, not the group. A cell whose
  own repeat is weaker than that is still reported at a multiple.

## Photos tried

Regions found with default settings, by confidence. The analog chips (three 555s, LM308, LM185,
TL084, TDA7000) are controls: they have no arrays, so no regions is the right answer. The TDA7000
fails that with two low and one edge box. There is no ground truth here; the boxes were only
checked by eye. The photos are not included, and each has its own license.

| Photo | Size (px) | Normal | Low | Faint | Edge | Source |
|---|---|---|---|---|---|---|
| Intel 4004 | 670 × 488 | 3 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 8008 | 3565 × 2549 | 2 | 3 | 3 | 0 | [Ken Shirriff](https://www.righto.com/2016/12/die-photos-and-analysis-of_24.html) |
| Intel 8080 | 5000 × 4359 | 2 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 8085A | 2938 × 2160 | 2 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 80186 | 2418 × 2160 | 1 | 5 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Intel 80286 | 2179 × 2160 | 2 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| MOS 6502D, surface | 1500 × 1635 | 1 | 0 | 0 | 0 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |
| MOS 6502D, substrate | 1500 × 1635 | 1 | 2 | 0 | 0 | [Visual6502 mirror](https://gmofishsauce.github.io/v6502demo/wiki/index.php-title-Photos_of_MOS_6502D.html) |
| Fujitsu MBL8742H | 2799 × 2160 | 2 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am9080A | 2786 × 2160 | 3 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am2901C | 2652 × 2790 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Data General microNOVA | 3276 × 3052 | 3 | 1 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD Am8088 | 5000 × 5323 | 6 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fairchild 68A00 | 10000 × 9655 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AMD D87C51 | 10000 × 7157 | 2 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel AT89S51 (hazy, 1.05° tilt) | 4509 × 5497 | 0 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel ATtiny84A | 7022 × 7159 | 2 | 3 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel AT90CAN32 | 8530 × 7881 | 1 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| TI TMS1000, metal on | 2500 × 2460 | 4 | 1 | 0 | 1 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMS1000, metal stripped | 2500 × 2460 | 4 | 2 | 0 | 3 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMS0980 | 1829 × 2000 | 4 | 3 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMC0271H | 2500 × 2350 | 3 | 2 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| Motorola MC6805P2, metal stripped | 2000 × 2207 | 3 | 0 | 0 | 1 | [Sean Riddle](https://seanriddle.com/decap.html) |
| Panasonic MN1400, metal stripped | 2000 × 1575 | 4 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| GI AY-3-8800-1 | 4000 × 4025 | 1 | 3 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI SN76477 | 5000 × 4778 | 2 | 7 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| 80C52 (Sound Blaster) | 2000 × 2007 | 2 | 1 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| Creative CT1341 | 2000 × 1960 | 3 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| IBM 3274 chip | 4017 × 3997 | 2 | 10 | 1 | 0 | [Ken Shirriff](https://www.righto.com/) |
| HP PHI | 7600 × 6250 | 2 | 2 | 0 | 0 | [Ken Shirriff](https://www.righto.com/) |
| 555 timer, bipolar | 2044 × 1688 | 0 | 0 | 0 | 0 | [Ken Shirriff](https://www.righto.com/2016/02/555-timer-teardown-inside-worlds-most.html) |
| 555 timer, early variant | 4544 × 4231 | 0 | 0 | 0 | 0 | [Ken Shirriff](https://www.righto.com/2022/01/silicon-die-teardown-look-inside-early.html) |
| LMC555, CMOS | 800 × 764 | 0 | 0 | 0 | 0 | [Zeptobars via Ken Shirriff](https://www.righto.com/2016/04/teardown-of-cmos-555-timer-chip-how.html) |
| TI CD2802 | 2000 × 1977 | 3 | 1 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TP0320 | 2500 × 2517 | 3 | 2 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TP0456 | 2500 × 3075 | 3 | 1 | 1 | 2 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMS1025 | 2000 × 2015 | 0 | 0 | 2 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| GI KR3600 | 2500 × 2135 | 4 | 1 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| NEC uCOM-4 | 2000 × 1823 | 0 | 0 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| National COP400 | 2000 × 1836 | 1 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| SCUS0488 | 3000 × 1721 | 2 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| Williams SC1 | 6928 × 6053 | 0 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| Harris HC55516 | 7000 × 6080 | 0 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| 74189 RAM | 1800 × 1761 | 1 | 3 | 1 | 1 | [Ken Shirriff](https://www.righto.com/) |
| IBM token ring chip | 5819 × 5168 | 1 | 2 | 0 | 0 | [Ken Shirriff](https://www.righto.com/) |
| DEC MicroVAX FPU | 2701 × 2160 | 3 | 2 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Analog Devices ADSP-2100A | 2678 × 2160 | 7 | 7 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| LM308 op-amp | 3020 × 2776 | 0 | 0 | 0 | 0 | [Ken Shirriff](https://www.righto.com/) |
| LM185 voltage reference | 1800 × 1577 | 0 | 0 | 0 | 0 | [Ken Shirriff](https://www.righto.com/) |
| TL084 op-amp, quarter die | 750 × 438 | 0 | 0 | 0 | 0 | [Ken Shirriff](https://www.righto.com/) |
| TI TMS1000 family, Breakup | 2000 × 1719 | 3 | 2 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI CD2610 | 2000 × 1380 | 1 | 0 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI CD8011 | 2000 × 2348 | 3 | 1 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Coleco quarterback game (damaged) | 2000 × 2347 | 1 | 0 | 2 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Dark Tower | 2000 × 1645 | 4 | 4 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, D&D game | 1798 × 2000 | 3 | 2 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Entex Jackpot | 2000 × 1640 | 3 | 1 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Little Professor 1976 (damaged) | 2000 × 1678 | 1 | 0 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Little Professor 1978 (damaged) | 2000 × 1485 | 1 | 1 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Math Marvel | 2500 × 2456 | 3 | 2 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI, Simon | 2000 × 1967 | 4 | 1 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI CD2705B, Speak & Read | 2000 × 1883 | 3 | 1 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMC0274 | 2500 × 2351 | 4 | 3 | 0 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TI TMS0952 | 2000 × 2116 | 3 | 2 | 1 | 0 | [Sean Riddle](https://seanriddle.com/decap.html) |
| TDA7000 radio, labelled picture | 2265 × 1234 | 0 | 2 | 0 | 1 | [Ken Shirriff](https://www.righto.com/) |
| AT&T BELLMAC-4 | 2210 × 2160 | 4 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AT&T DSP16A | 2204 × 2160 | 2 | 11 | 2 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| BIT B2110 | 2216 × 2160 | 2 | 5 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Brooktree Bt457 | 3669 × 2160 | 1 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Bull DPS 6000 CPU | 2317 × 2160 | 4 | 2 | 0 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Commodore 65CE02 r1 | 2515 × 2160 | 2 | 3 | 0 | 4 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Cyrix FasMath | 2320 × 2160 | 3 | 4 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC T-11 | 2457 × 2160 | 4 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Data General microECLIPSE AP-02 | 2241 × 2160 | 4 | 0 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fairchild 3851 | 2150 × 2160 | 1 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fairchild F9445 | 2482 × 2160 | 2 | 0 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| HP Nanoprocessor | 2588 × 2160 | 5 | 3 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| HP BPC | 2293 × 2160 | 1 | 4 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Harris 80C286 | 2188 × 2160 | 3 | 4 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Hitachi 68HC000 | 2407 × 2160 | 4 | 4 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Hitachi HD10181 | 5000 × 4743 | 0 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Holtek HT48C06 | 2289 × 2160 | 1 | 1 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Hudson HuC6270 | 2167 × 2160 | 2 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| IDT R3081 | 2916 × 2160 | 1 | 5 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| IIT 2C87 | 2377 × 2160 | 2 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Analog Devices ADSP-1009 | 2437 × 2160 | 0 | 0 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AT&T DSP1604 | 2294 × 2160 | 3 | 14 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Brooktree Bt459 | 2381 × 2160 | 4 | 1 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Bull DPS 6000 VMMU | 2389 × 2160 | 4 | 4 | 1 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Commodore 65CE02 r2 | 2528 × 2160 | 3 | 1 | 2 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC F-11 control | 2504 × 2160 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC J-11 control | 2316 × 2160 | 3 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Data General microECLIPSE AP-03 | 2230 × 2160 | 4 | 0 | 1 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fujitsu MBL8089 | 2240 × 2160 | 3 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| GI DSP32010 | 2542 × 2160 | 4 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| HP EMC | 2351 × 2160 | 3 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| HP IOC | 2188 × 2160 | 1 | 1 | 1 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Hitachi 68450 | 2552 × 2160 | 2 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| IIT 3C87 | 2376 × 2160 | 6 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel ATmega8 | 2260 × 2160 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Atmel ATmega48 | 1954 × 2160 | 1 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Chipcon CC1110 | 3173 × 4096 | 0 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Creative CT1741 | 2743 × 2160 | 2 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Cypress CY8C4245 | 1423 × 2160 | 0 | 0 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Cypress CYBL10563 | 2403 × 2160 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| ELAN EM78P153 | 1278 × 2160 | 0 | 4 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Espressif ESP8266 | 2051 × 2160 | 1 | 5 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Etoms MCX835 | 1200 × 1189 | 2 | 0 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Freescale MCS52 | 2202 × 2160 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Generalplus GPC11128A | 5000 × 3875 | 3 | 0 | 0 | 3 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Generalplus GPCE4P096 | 5000 × 2820 | 0 | 6 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Generalplus GPL168001A | 1865 × 2160 | 0 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Genesys GL852 | 1000 × 930 | 0 | 2 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| GHH393 | 3072 × 2584 | 1 | 0 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| GigaDevice GD32F130 | 4626 × 4245 | 2 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Holtek HT49R50A | 1853 × 2160 | 1 | 2 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| PortalPlayer PP5020E | 2196 × 2160 | 0 | 0 | 0 | 7 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Analog Devices ADSP-2111 | 2270 × 2160 | 4 | 6 | 0 | 1 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Analog Devices ADSP-3210 | 2318 × 2160 | 2 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Analog Devices ADSP-3220 | 2216 × 2160 | 2 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| AT&T WE DSP32 | 4300 × 2160 | 2 | 6 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| BIT B2120 | 2195 × 2160 | 4 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| BIT B8045 | 2172 × 2160 | 4 | 1 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Butterfly DSP 9124 | 2410 × 2160 | 3 | 6 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Cyrix FasMath Cx83S87 | 2754 × 2160 | 3 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC F-11 data | 2580 × 2160 | 3 | 3 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC J-11 data | 2581 × 2160 | 3 | 2 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| DEC J-11 FPA | 2536 × 2160 | 4 | 1 | 0 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Fujitsu MB86901A | 2222 × 2160 | 1 | 1 | 2 | 2 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| Hitachi HD62001 | 2220 × 2160 | 4 | 3 | 2 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |
| HP 1TL1 | 2237 × 2160 | 1 | 0 | 0 | 0 | [CPU Graveyard](https://happytrees.org/dieshots/Main_Page) |

A stand-in image at the D8742's full size (13,730 × 17,792) ran in 268 s with 1.5 GB of RAM on
4 cores, measured before leveling and the later passes were added. The D8742 photo itself has not been run yet.

## Dataset attribution

The proposed initial specimen is the Intel D8742 die photograph by Zom-B, Wikimedia Commons,
CC BY-SA 4.0:
https://commons.wikimedia.org/wiki/File:D8742_microscope_die_shot.png

The original is 13,730 × 17,792 pixels and was stitched from 336 microscope photographs.
If you redistribute the photograph or derivatives, retain attribution and comply with CC BY-SA 4.0.
