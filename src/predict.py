from __future__ import annotations

import sys

try:
    import joblib
except ModuleNotFoundError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: joblib\n\n"
        "Fix (recommended):\n"
        "  1) Activate venv: .\\.venv\\Scripts\\Activate.ps1\n"
        "  2) Install deps: python -m pip install -r requirements.txt\n"
        "  3) Run: python -m src.predict \"your message\"\n\n"
        "Alternative (no activation):\n"
        "  .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
        "  .\\.venv\\Scripts\\python.exe -m src.predict \"your message\"\n"
    ) from e

from .spam_detector.config import get_paths


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print('Usage: python -m src.predict "your message here"')
        return 2

    message = " ".join(argv).strip()
    paths = get_paths()

    if not paths.model_path.exists():
        print(f"Model not found at {paths.model_path}")
        print("Train first: python -m src.train")
        return 2

    pipeline = joblib.load(paths.model_path)
    pred = pipeline.predict([message])[0]

    # Normalize output
    pred_norm = "Spam" if str(pred).lower() == "spam" else "Ham"
    print(pred_norm)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
