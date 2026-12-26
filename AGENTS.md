# AGENTS.md — die2rom

die2rom is an image-to-circuit reverse-engineering prototype: it finds 2-D periodic
texture in a die photograph (repeated cells), groups it into candidate regions, and
emits a deliberately conservative Verilog scaffold. It is **not** a transistor extractor
and **not** a claim of a recovered circuit.

Regions are heuristic image-structure hypotheses, not circuit blocks. Never label a
region as a specific function (ROM, RAM, CPU, ALU) or claim connectivity that the image
does not show. `candidate.v` must stay a stub until netlist evidence exists.
The one exception is `die2rom/rom.py`: it reads mask ROM bits the user has boxed and
writes them as a Verilog ROM.

## References (read on demand)

| File | Open when |
|------|-----------|
| `README.md` | Changing CLI flags, outputs, interpretation rules, known limits, or the photo table. |
| `die2rom/pipeline.py` | Changing detection, scoring, confidence grading, region merging, or output writing. |
| `die2rom/tables.py` | Changing which known tables are looked for, or how. |
| `die2rom/order.py` | Changing how an address order is learned from known contents. |
| `requirements.txt` | Adding or checking runtime dependencies. |

## Hard Rules

### Scope and conventions

0. Always make surgical changes.
1. **Always follow existing conventions.** Before adding anything, find the closest
   existing example in `pipeline.py` and match it: function shape, constant naming,
   return tuples, docstring style. Concretely:
   - Tuning constants live as module-level named constants at the top of
     `die2rom/pipeline.py` with a short comment; no magic numbers in function bodies.
   - Detection passes combine in `find_regions`; every pass is a pure function taking
     arrays (or an image) and returning regions/arrays, so it can be unit-tested without
     writing files.
   - If a convention appears wrong, fix it in one place for everything rather than
     working around it locally, and say so.
2. Never bypass the pre-commit hooks (`--no-verify`). Fix the warnings, then recommit.
3. Always fix impactguard breaking changes.
4. Never commit binary files, images, or run output (`runs/`, `die2rom_run/`). Write
   artifacts outside the repo.
5. Before deleting code, find where it should be wired first; if not found, clean up.
   Stay strictly within the scope of the removal.
6. Do not nuke the repo.
7. Always make sure new functionality is wired up everywhere it is needed (CLI flag in
   `cli.py`, function in `pipeline.py`, test in `tests/test_pipeline.py`).
8. `try: ... except: pass` is a bad pattern.
9. Keep the window grid global: `--tile`/`--overlap` may affect memory and speed but
   never the regions found (`test_tile_size_does_not_change_measurements`).
10. Regions are only ever graded `normal`, `low`, `faint` or `edge`. Never invent a
    new grade or widen an existing one without updating the README and its grading rule.

### Testing

11. Bug fix: write the test first, watch it fail, then fix and watch it pass.
12. New feature: test first (TDD), same loop.
13. Every new feature gets one falsification test and one adversarial test.
14. Every fixed bug gets a regression test named
    `test_regression_<brief_description>`.
15. No retry-until-random-hit loops. Seed `np.random.default_rng(seed)` deterministically
    and assert exact or bounded values.
16. No hardcoded counts in tests where features can grow. Use `>=` for minimum bounds.
17. Every test cleans up after itself (write temporary images and outputs under
    `tmp_path`, never into the repo).
18. Think of edge cases: empty/flat images, tiny images, bad tile/overlap values,
    border-touching regions, tilted photos, colour casts.
19. Doc-only changes (`*.md`, comments, docstrings) run no tests.

### Code style

20. No magic numbers or strings: extract recurring or meaningful values into named
    constants at the top of `pipeline.py`.
21. Reduce indentation. Avoid the arrow anti-pattern; use early return and `continue`.
22. Function names under 30 characters.
23. Add a short comment per block explaining *what* it does and *why*.
24. Empty lines between logical blocks.
25. Keep docs (`README.md`, this file) brief and current.

### Process and communication

26. Always create TODOs. Commit and push after tests pass; don't re-run tests after
    pushing. Do not add already completed items to TODOs only pending, and update
    TODOs on completion.
27. When told to commit, commit and push. No questions.
28. Use subagents for multi-file exploration or long tasks.
29. Human-facing text (comments, commit messages, replies): as few words as possible.
30. No superlatives or praise. Give the cold hard truth.
31. **Evidence over assumptions. Verification over confidence.** Read the code before
    acting on behaviour, type or API shape.
32. Do not run the full pytest suite unless a source file was modified.
33. When implementing a confidence rule or threshold, verify it against the existing
    synthetic fixtures and record the measured effect in a test rather than guessing.
34. If you find code, see what can be cannibalized to help our extraction.
35. **Always update the program with the learnings.**

## Key Files

| File | Purpose |
|------|---------|
| `die2rom/cli.py` | argparse entry point (`python -m die2rom.cli IMAGE ...`) |
| `die2rom/pipeline.py` | Tiled die-photo analysis: tiling, tilt/leveling, periodicity map, region proposal, coarse/large-cell passes, confidence grading, output writing, Verilog scaffold |
| `die2rom/rom.py` | mask ROM reader (`python -m die2rom.rom`): grid fit, bit classification, local contrast for fading marks, second pass taught by the first, vote that finds marks under dirt, marks added from their outlines, shared contacts (`--pairs` above and below, `--sides` left and right), several banks (one `--box` or `--corners` each), ground lines in columns and rows (`--column-gap`, `--row-gap`), grids half a cell off, chip layouts, layout solver ported from zorrom, code check, tilted photos (`--corners`), Verilog ROM |
| `die2rom/repair.py` | finds misread bits from the CRC-32 and SHA-1 of a known dump (`--dump`): linear solver first, then a search; or from parity bits (`--parity`) |
| `die2rom/combine.py` | several photos of one die (`--also`): lines them up, picks the surest read per cell; stitches parts (`python -m die2rom.combine`) |
| `die2rom/crawl.py` | die photo crawler (`python -m die2rom.crawl`): standard library only, keeps to robots.txt |
| `die2rom/ledger.py` | list of processed photos by SHA-1 (`python -m die2rom.ledger`); used by `rom.py` and `crawl.py --ledger` |
| `die2rom/__init__.py` | package version |
| `tests/test_pipeline.py` | unit and integration tests over synthetic die images |
| `tests/test_combine.py` | tests of combining and stitching photos |
| `tests/test_crawl.py` | crawler tests over a pretend web; they never go online |
| `tests/test_ledger.py` | ledger tests |
| `tests/test_repair.py` | checksum search and parity tests |
| `tests/test_rom.py` | ROM reader and solver tests over synthetic arrays |
| `requirements.txt` | runtime deps: numpy, opencv-python, Pillow |
| `requirements-dev.txt` | what tests, lint and hooks need |

## CLI

```bash
python -m die2rom.cli path/to/die.png --out runs/die1 --tile 1024 --overlap 128
```

Flags: `--out`, `--tile`, `--overlap`, `--min-area` (px or share like `1%`, default
`0.25%`), `--threshold` (default 0.35), `--no-tiles`, `--no-deskew`,
`--normalize-colors`.

Outputs written under `--out`: `overview.png`, `periodicity.png`, `regions.json`,
`tiles/` (unless `--no-tiles`), `candidate.v`.

## Pipeline Stages

In `die2rom/pipeline.py`:

1. `normalize_colors` (optional) — per-channel 1–99 percentile stretch.
2. `estimate_tilt` / `level` — find rotation in ±5°, level with an affine matrix.
3. `periodicity_map` — full, half and quarter resolution passes on one global window
   grid; `window_metrics` scores autocorrelation peaks for x/y lags, std and cell pitch.
4. `find_regions` — combines `propose_regions` (normal) with faint, coarse and
   `agreeing_regions`/`lattice` (very large cells) passes via `merge_coarse`.
5. `grade_edges` — shallow regions on the image border become `edge`.
6. `to_source` — map level-frame boxes back to source pixels (`corners_xy`,
   `bbox_xywh`).
7. `_write_overviews` + `analyze` — writes PNGs, `regions.json`, `candidate.v`.

## Testing

- **Test framework:** pytest
- **Command:** `.venv/bin/python -m pytest -q -n auto` (the Verilog test needs Icarus Verilog)
- **Runtime deps installed in `.venv`:** numpy, opencv-python, Pillow, pytest
- Synthetic fixtures build images in-memory (`die`, `_cells`, `_maps`) and write to
  `tmp_path` only.

## Code Quality

- Lint: `ruff check .` (settings in `pyproject.toml`). CI (`.github/workflows/ci.yml`) runs it, the
  tests on Python 3.10 and 3.13, and `crawl.py` alone on 3.9.
- A fresh clone has no hooks: run `pip install -r requirements-dev.txt && pre-commit install` once.
  They run ruff and impactguard; the latter needs Python 3.13 on the machine.
- Not set up yet: `ruff format` (would reformat most files), strict mypy, `lizard --CCN=15`.
- `git status` must stay clean of generated images/JSON/tiles; `runs/` and
  `die2rom_run/` are gitignored.

## Workflow: finish a task

1. Create a TODO tracking the work.
2. Make surgical changes; every fixed bug ships with a regression test.
3. Run the affected tests: `.venv/bin/python -m pytest -q tests/test_pipeline.py`.
4. Update docs (`README.md`, this file) if user-visible behaviour changed.
5. `git commit` (hooks run) then `git push`.

## Layout

```
die2rom/
  __init__.py     __version__
  cli.py           argparse CLI
  pipeline.py      all analysis, grading and output logic
tests/
  test_pipeline.py synthetic-die tests
requirements.txt  numpy, opencv-python, Pillow
runs/, die2rom_run/  generated output (gitignored)
```

## Known Limits

The README's "Known limits" section is the binding list: only repeated cells are found,
cells finer than ~4 px are missed, boxes are heuristic, faint/edge grades are
probabilistic, very large cells are located only roughly, and top-layer metal can hide
cells. Keep that section true when changing detection rules.
