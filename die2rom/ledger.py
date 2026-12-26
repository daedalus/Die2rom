"""Keep a list of the photos already processed, told apart by the hash of the file.

The list is a CSV file with one line per photo and ROM, with the SHA-1 of both the
photo and the ROM read from it. Lines are only ever added, so several runs can share
one file; only a ledger from before rom_sha1 is rewritten once, when something is added.
Uses only the standard library.
"""
import argparse
import csv
import hashlib
import io
import re
from pathlib import Path

FIELDS = ("sha1", "rom_sha1", "result", "rom", "photo", "note")
OLD_FIELDS = ("sha1", "result", "rom", "photo", "note")     # before rom_sha1 was added
RESULTS = ("read", "unreadable")    # bits came out of it, or it was looked at and none can be read
CHUNK = 1 << 20                     # bytes hashed at a time


def file_sha1(path):
    digest = hashlib.sha1()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hash(text):
    return bool(re.fullmatch("[0-9a-f]{40}", text or ""))


def load(book):
    """All lines of a ledger by photo hash; a ledger that does not exist yet is empty."""
    if not Path(book).exists():
        return {}
    known = {}
    with Path(book).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) not in (FIELDS, OLD_FIELDS):
            raise ValueError(f"not a ledger: {book}")
        for row in reader:
            row.setdefault("rom_sha1", "")
            if (None in row or None in row.values()
                    or not _is_hash(row["sha1"])
                    or (row["rom_sha1"] and not _is_hash(row["rom_sha1"]))):
                raise ValueError(f"bad ledger line {reader.line_num}: {book}")
            known.setdefault(row["sha1"], []).append(row)
    return known


def lookup(book, image):
    """The ledger's lines for this image file, none if it is new."""
    return load(book).get(file_sha1(image), [])


def _upgrade(book):
    """Give a ledger from before rom_sha1 that column, left empty; others stay as they are."""
    with book.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != OLD_FIELDS:
            return
        rows = list(reader)

    # Swapped in whole, so a crash cannot leave half a ledger.
    fresh = book.with_name(book.name + ".new")
    with fresh.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, restval="", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fresh.replace(book)


def add(book, image, result, rom="", photo="", note="", rom_sha1=""):
    """Add a line for this image. Returns False if the same result is already there.

    The same ROM name with another rom_sha1 is another result.
    """
    if result not in RESULTS:
        raise ValueError(f"result must be one of: {', '.join(RESULTS)}")
    # One line per entry, whatever the text holds.
    rom, photo, note, rom_sha1 = (" ".join(str(text).split())
                                    for text in (rom, photo, note, rom_sha1))
    if rom_sha1 and not _is_hash(rom_sha1):
        raise ValueError("rom_sha1 must be 40 lowercase hex characters")
    book, digest = Path(book), file_sha1(image)
    if any((row["result"], row["rom"]) == (result, rom) and rom_sha1 in ("", row["rom_sha1"])
           for row in load(book).get(digest, [])):
        return False
    if book.exists():
        _upgrade(book)

    # Written in one go, so runs side by side do not mix their lines.
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    old = book.read_bytes() if book.exists() else b""
    if not old:
        writer.writerow(FIELDS)
    elif not old.endswith(b"\n"):
        text.write("\n")
    writer.writerow((digest, rom_sha1, result, rom, photo, note))
    book.parent.mkdir(parents=True, exist_ok=True)
    with book.open("ab") as handle:
        handle.write(text.getvalue().encode())
    return True


def describe(rows):
    return "; ".join(f"{row['result']} {row['rom'] or row['note']}".strip() for row in rows)


def main():
    p = argparse.ArgumentParser(description="Tell which photos were already processed, or record them")
    p.add_argument("ledger", type=Path)
    p.add_argument("images", type=Path, nargs="+", metavar="IMAGE")
    p.add_argument("--add", choices=RESULTS, metavar="RESULT",
                   help=f"record the images with this result: {' or '.join(RESULTS)}")
    p.add_argument("--rom", default="", help="with --add: the file read from the photo")
    p.add_argument("--rom-sha1", default="", help="with --add: SHA-1 of the file read from the photo")
    p.add_argument("--photo", default="", help="with --add: where the photo is published")
    p.add_argument("--note", default="", help="with --add: anything else, such as why it is unreadable")
    args = p.parse_args()
    if not args.add and not args.ledger.exists():
        p.error(f"no such ledger: {args.ledger}")
    try:
        # Read once for all images. add reads it each time, as other runs may add lines meanwhile.
        known = {} if args.add else load(args.ledger)
        for image in args.images:
            if args.add:
                fresh = add(args.ledger, image, args.add, args.rom, args.photo, args.note,
                            args.rom_sha1)
                print(f"{'added' if fresh else 'already there'}: {image}")
                continue
            rows = known.get(file_sha1(image), [])
            print(f"known: {image}: {describe(rows)}" if rows else f"new: {image}")
    except (OSError, ValueError) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
