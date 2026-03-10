from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spam_detector.text_preprocessing import preprocess_message


def main() -> None:
    print(preprocess_message("Congratulations! You won a free ticket"))


if __name__ == "__main__":
    main()
