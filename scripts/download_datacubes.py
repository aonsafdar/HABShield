#!/usr/bin/env python3
"""
Download HABShield datacubes from Google Drive and extract to data/datacubes_habnet_day10_2016_2024/.

Usage:
  python scripts/download_datacubes.py [--output-dir DATA/datacubes_habnet_day10_2016_2024]

Google Drive file: https://drive.google.com/file/d/1oTpdKd0ET-rK_kqTBBmPWzZv2I4aWkBM/view?usp=drive_link
~29.3 GB compressed; 6,681 .npy files after extraction.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

# Google Drive file ID (from the share link)
GDRIVE_FILE_ID = "1oTpdKd0ET-rK_kqTBBmPWzZv2I4aWkBM"


def main():
    parser = argparse.ArgumentParser(description="Download HABShield datacubes from Google Drive")
    project_root = Path(__file__).resolve().parent.parent
    default_out = project_root / "data" / "datacubes_habnet_day10_2016_2024"
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help=f"Directory to extract .npy files (default: {default_out})",
    )
    parser.add_argument(
        "--skip-extract",
        action="store_true",
        help="Only download the archive, do not extract",
    )
    args = parser.parse_args()

    try:
        import gdown
    except ImportError:
        print("Install gdown: pip install gdown", file=sys.stderr)
        sys.exit(1)

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # gdown downloads to current dir or a given path; for folder we use output
    archive_path = output_dir / "datacubes_habnet_day10_2016_2024.zip"

    url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
    print(f"Downloading from Google Drive to {archive_path} ...")
    print("(This may take a while; file is ~29 GB.)")

    try:
        gdown.download(url, str(archive_path), quiet=False, fuzzy=True)
    except Exception as e:
        print(f"Download failed: {e}", file=sys.stderr)
        print("You can download manually from:", file=sys.stderr)
        print(f"  https://drive.google.com/file/d/{GDRIVE_FILE_ID}/view?usp=drive_link", file=sys.stderr)
        sys.exit(1)

    if not archive_path.exists():
        # gdown might have saved with a different name
        for f in output_dir.glob("*.zip"):
            archive_path = f
            break
        else:
            print("Downloaded file not found.", file=sys.stderr)
            sys.exit(1)

    if args.skip_extract:
        print(f"Downloaded to {archive_path}. Skipping extraction.")
        return

    print("Extracting archive...")
    shutil.unpack_archive(str(archive_path), str(output_dir))
    print(f"Done. Datacubes in {output_dir}")
    # Optionally remove zip to save space
    # archive_path.unlink()


if __name__ == "__main__":
    main()
