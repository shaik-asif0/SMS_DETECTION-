from __future__ import annotations

from datetime import datetime

try:
    import joblib
except ModuleNotFoundError as e:  # pragma: no cover
    raise SystemExit(
        "Missing dependency: joblib\n\n"
        "Fix (recommended):\n"
        "  1) Create/activate venv: .\\.venv\\Scripts\\Activate.ps1\n"
        "  2) Install deps: python -m pip install -r requirements.txt\n"
        "  3) Run: python -m src.train\n\n"
        "Alternative (no activation):\n"
        "  .\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt\n"
        "  .\\.venv\\Scripts\\python.exe -m src.train\n"
    ) from e

from .spam_detector.config import get_paths
from .spam_detector.data import load_sms_spam_collection, train_test_split_stratified
from .spam_detector.modeling import ModelResult, build_models, evaluate_model, select_best_model
from .spam_detector.reporting import save_confusion_matrix, save_metrics


def main() -> None:
    paths = get_paths()
    df = load_sms_spam_collection(paths.dataset_path)

    X_train, X_test, y_train, y_test = train_test_split_stratified(df)

    candidates = build_models()
    results: dict[str, ModelResult] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = ModelResult(name=name, pipeline=pipeline, metrics=metrics)

    best = select_best_model(results)

    # Save model
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best.pipeline, paths.model_path)

    # Reporting
    y_pred = best.pipeline.predict(X_test)

    save_confusion_matrix(y_test, y_pred, paths.reports_dir / "confusion_matrix.png")

    out = {
        "trained_at": datetime.utcnow().isoformat() + "Z",
        "dataset_rows": int(len(df)),
        "test_size": 0.2,
        "models": {k: v.metrics for k, v in results.items()},
        "selected_model": best.name,
        "selected_model_metrics": best.metrics,
        "model_path": str(paths.model_path),
    }
    save_metrics(out, paths.reports_dir / "metrics.json")

    print("Training complete")
    print(f"Selected model: {best.name}")
    print(f"Saved model to: {paths.model_path}")
    print(f"Metrics written to: {paths.reports_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
