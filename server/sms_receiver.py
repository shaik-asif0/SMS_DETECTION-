from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from fastapi import FastAPI, Form, Response


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _model_path() -> Path:
    return _project_root() / "models" / "spam_pipeline.joblib"


def _inbox_path() -> Path:
    return _project_root() / "data" / "inbox_twilio.jsonl"


def _safe_label(pred: Any) -> str:
    return "Spam" if str(pred).strip().lower() == "spam" else "Ham"


def _spam_score(pipeline, text: str) -> Optional[float]:
    """Return spam probability if available, else decision score, else None."""

    clf = getattr(pipeline, "named_steps", {}).get("clf")
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        classes = list(getattr(pipeline, "classes_", []))
        if not classes and clf is not None:
            classes = list(getattr(clf, "classes_", []))
        classes_l = [str(c).lower() for c in classes]
        if "spam" in classes_l:
            idx = classes_l.index("spam")
            return float(proba[idx])
        return None

    if hasattr(pipeline, "decision_function"):
        score = pipeline.decision_function([text])
        try:
            import numpy as np

            return float(np.ravel(score)[0])
        except Exception:
            return None

    return None


app = FastAPI(title="SMS Receiver", version="0.1")


@app.get("/health")
def health() -> Dict[str, Any]:
    mp = _model_path()
    return {
        "ok": True,
        "model_exists": mp.exists(),
        "model_path": str(mp),
        "inbox_path": str(_inbox_path()),
    }


@app.post("/twilio/sms")
def twilio_sms(
    # Twilio sends x-www-form-urlencoded
    From: str = Form(default=""),
    To: str = Form(default=""),
    Body: str = Form(default=""),
    MessageSid: str = Form(default=""),
) -> Response:
    """Receive inbound SMS from Twilio and persist it with a model prediction.

    IMPORTANT:
    - This endpoint is intended to be used with a Twilio phone number webhook.
    - It does NOT read SMS from arbitrary phone numbers directly.
    """

    model_path = _model_path()
    if not model_path.exists():
        # Twilio expects 200 OK responses; still return 200 but include note.
        return Response(
            content="<Response></Response>",
            media_type="application/xml",
            status_code=200,
        )

    pipeline = joblib.load(model_path)
    pred = pipeline.predict([Body])[0]

    item: Dict[str, Any] = {
        "ts": time.time(),
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "from": From,
        "to": To,
        "sid": MessageSid,
        "message": Body,
        "prediction": _safe_label(pred),
    }

    score = _spam_score(pipeline, Body)
    if score is not None:
        item["score"] = score

    inbox_path = _inbox_path()
    inbox_path.parent.mkdir(parents=True, exist_ok=True)
    with inbox_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Minimal TwiML response
    return Response(content="<Response></Response>", media_type="application/xml")
