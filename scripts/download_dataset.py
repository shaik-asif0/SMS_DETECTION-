from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen


DATASET_ZIP_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = data_dir / "SMSSpamCollection"
    if dataset_path.exists():
        print(f"Dataset already exists at: {dataset_path}")
        return

    print("Downloading dataset...")
    with urlopen(DATASET_ZIP_URL) as resp:
        content = resp.read()

    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        # Zip contains: SMSSpamCollection and readme
        zf.extract("SMSSpamCollection", path=data_dir)

    print(f"Saved dataset to: {dataset_path}")


if __name__ == "__main__":
    main()
