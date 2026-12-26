import argparse
from pathlib import Path

from .pipeline import analyze


def main():
    p = argparse.ArgumentParser(description="die2rom image-analysis prototype")
    p.add_argument("image", type=Path)
    p.add_argument("--out", type=Path, default=Path("die2rom_run"))
    p.add_argument("--tile", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=128)
    p.add_argument("--min-area", default="0.25%",
                   help="smallest region to report: source px, or a share of the image such as "
                        "1%% (default: 0.25%%)")
    p.add_argument("--threshold", type=float, default=0.35,
                   help="periodicity score, 0-1, needed to join a region")
    p.add_argument("--no-tiles", action="store_true", help="do not write enhanced tile images")
    p.add_argument("--no-deskew", action="store_true", help="do not level tilted photos")
    p.add_argument("--normalize-colors", action="store_true",
                   help="even out a yellow or blue color cast before measuring")
    args = p.parse_args()
    analyze(args.image, args.out, args.tile, args.overlap, args.min_area,
            args.threshold, not args.no_tiles, not args.no_deskew, args.normalize_colors)

if __name__ == "__main__":
    main()
