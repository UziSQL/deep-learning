"""Verify MachineLearningCSV.zip against the official MachineLearningCSV.md5 file.

Usage (from the repository root):
    python scripts/check_md5.py
    python scripts/check_md5.py --zip path/to/MachineLearningCSV.zip --md5 path/to/MachineLearningCSV.md5

Only the hash is compared: the official .md5 file names the archive
"MachineLearningCVE.zip" while the download is called "MachineLearningCSV.zip".
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md5_of_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Stream the file in 1 MiB chunks so a 235 MB zip never sits fully in memory."""
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--zip", type=Path, default=ROOT / "MachineLearningCSV.zip")
    parser.add_argument("--md5", type=Path, default=ROOT / "MachineLearningCSV.md5")
    args = parser.parse_args()

    expected = args.md5.read_text(encoding="utf-8").split()[0].lower()
    actual = md5_of_file(args.zip)
    print(f"expected: {expected}")
    print(f"actual  : {actual}")
    if actual == expected:
        print("OK: checksum matches")
        return 0
    print("FAIL: checksum does not match, download the zip again")
    return 1


if __name__ == "__main__":
    sys.exit(main())
