"""Download the IMUWiFine dataset from the Hugging Face Hub.

Standard practice: large data lives on a data host (here, the HF Hub), NOT in Git.
Anyone who clones this repo runs this script to fetch the data locally.

Full dataset is ~30.6 GB, so by default we only download one split at a time.
Use --split all to fetch everything.

Examples
--------
    # Download just the validation split (smallest, good for a first test)
    python scripts/download_data.py --split val

    # Download the training split
    python scripts/download_data.py --split training

    # Download everything (~30 GB)
    python scripts/download_data.py --split all
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "issai/IMUWiFine"
REPO_TYPE = "dataset"

# Subfolders inside IMU_DATA/ on the Hub.
SPLITS = {
    "training": "IMU_DATA/training/**",
    "val": "IMU_DATA/val/**",
    "test": "IMU_DATA/test/**",
    "raw": "IMU_DATA/raw_IUMIWiFi/**",
    "all": "IMU_DATA/**",
}

# Download target: data/IMU_DATA/... (this whole folder is gitignored).
DEST = Path(__file__).resolve().parent.parent / "data"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=sorted(SPLITS),
        default="val",
        help="Which subset of IMU_DATA to download (default: val).",
    )
    args = parser.parse_args()

    pattern = SPLITS[args.split]
    print(f"Downloading '{args.split}' ({pattern}) from {REPO_ID} into {DEST} ...")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type=REPO_TYPE,
        allow_patterns=[pattern],
        local_dir=DEST,
        # Resumes automatically if interrupted; verifies file hashes.
    )

    print("Done. Files are under:", DEST / "IMU_DATA")


if __name__ == "__main__":
    main()
