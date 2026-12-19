"""Verify or restore the original figures from the first-year report export."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--restore-from", type=Path, help="Original PDF asset directory"
    )
    source = parser.parse_args().restore_from
    figures = json.loads((ROOT / "assets/evidence.json").read_text())["figures"]
    originals = {}
    if source:
        for path in source.glob("figure-*"):
            originals[hashlib.sha256(path.read_bytes()).hexdigest()] = path

    verified = {}
    for figure in figures:
        target = ROOT / figure["path"]
        digest = figure["sha256"]
        path = originals.get(digest) if source else target
        if not path or not path.is_file():
            raise SystemExit(f"Missing original for {target.name}")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Unexpected figure content in {path}")
        verified[target] = data

    if source:
        for target, data in verified.items():
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)
    print(f"Verified {len(verified)} figures.")


if __name__ == "__main__":
    main()
