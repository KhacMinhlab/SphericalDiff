"""Concatenate the per-target report CSVs into one table."""

from __future__ import annotations

import argparse
import csv
import os
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    parent = os.path.dirname(args.out)
    if parent:
        os.makedirs(parent, exist_ok=True)

    fieldnames = None
    rows = []
    for path in args.inputs:
        if not os.path.exists(path):
            continue
        with open(path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames and fieldnames is None:
                fieldnames = list(reader.fieldnames)
            rows.extend(reader)

    if fieldnames is None:
        fieldnames = ["target", "molecule", "Vina"]

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames,
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("merged %d row(s) from %d file(s) -> %s"
          % (len(rows), len(args.inputs), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
