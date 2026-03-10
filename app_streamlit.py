from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st


@dataclass(frozen=True)
class PredictionResult:
    label: str  # "Spam" or "Ham"
    spam_score: Optional[float] = None  # probability if available
    debug: Optional[Dict[str, Any]] = None


def get_model_path() -> Path:
    project_root = Path(__file__).resolve().parent
    return project_root / "models" / "spam_pipeline.joblib"


@st.cache_resource
def load_pipeline(model_path: Path):
    return joblib.load(model_path)


def _safe_label(pred: Any) -> str:
    return "Spam" if str(pred).strip().lower() == "spam" else "Ham"


def predict_one(pipeline, text: str, threshold: Optional[float] = None) -> PredictionResult:
    pred = pipeline.predict([text])[0]
    label = _safe_label(pred)

    spam_score: Optional[float] = None
    debug: Dict[str, Any] = {}

    clf = getattr(pipeline, "named_steps", {}).get("clf")
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba([text])[0]
        classes = list(getattr(pipeline, "classes_", []))
        if not classes:
            classes = list(getattr(clf, "classes_", []))
        if classes and "spam" in [str(c).lower() for c in classes]:
            spam_idx = [str(c).lower() for c in classes].index("spam")
            spam_score = float(proba[spam_idx])
            debug["method"] = "predict_proba"

            if threshold is not None:
                label = "Spam" if spam_score >= float(threshold) else "Ham"
    elif hasattr(pipeline, "decision_function"):
        # Not a probability; still useful as a confidence-like score.
        score = pipeline.decision_function([text])
        spam_score = float(np.ravel(score)[0])
        debug["method"] = "decision_function"

        if threshold is not None:
            # For linear models, a 0.0 threshold is the typical decision boundary.
            label = "Spam" if spam_score >= float(threshold) else "Ham"

    return PredictionResult(label=label, spam_score=spam_score, debug=debug)


def explain_top_terms(pipeline, text: str, top_k: int = 10) -> List[Tuple[str, float]]:
    """Best-effort explanation: top terms contributing toward SPAM for linear models.

    Works best for LogisticRegression inside a Pipeline(tfidf, clf).
    """
    steps = getattr(pipeline, "named_steps", {})
    tfidf = steps.get("tfidf")
    clf = steps.get("clf")
    if tfidf is None or clf is None:
        return []

    if not hasattr(tfidf, "transform") or not hasattr(tfidf, "get_feature_names_out"):
        return []

    X = tfidf.transform([text])
    feature_names = tfidf.get_feature_names_out()

    # LogisticRegression (binary) explanation via coef_ * tfidf
    if hasattr(clf, "coef_"):
        coef = np.asarray(clf.coef_)
        if coef.ndim == 2 and coef.shape[0] == 1:
            coef = coef[0]
        else:
            return []

        contrib = X.multiply(coef).toarray().ravel()
        if contrib.size == 0:
            return []

        idx = np.argsort(contrib)[::-1]
        out: List[Tuple[str, float]] = []
        for i in idx[: top_k * 5]:
            if contrib[i] <= 0:
                continue
            out.append((str(feature_names[i]), float(contrib[i])))
            if len(out) >= top_k:
                break
        return out

    return []


def _load_optional_dataset_messages(project_root: Path, limit: int = 2000) -> List[str]:
    """Best-effort message source for inbox simulation.

    Uses data/SMSSpamCollection if present; otherwise returns an empty list.
    """
    dataset_path = project_root / "data" / "SMSSpamCollection"
    if not dataset_path.exists():
        return []

    # Keep it simple + robust; we only need the message column.
    try:
        df = pd.read_csv(
            dataset_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8",
            on_bad_lines="skip",
        )
    except Exception:
        df = pd.read_csv(
            dataset_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="latin-1",
            on_bad_lines="skip",
        )

    msgs = df["message"].astype(str).tolist()
    return msgs[:limit]


def _get_sample_messages() -> List[str]:
    return [
        "Congratulations! You won a free lottery. Reply WIN to claim.",
        "URGENT! Your account has been compromised. Click link to verify.",
        "Win ₹10000 now! Limited time offer.",
        "Free entry in 2 a weekly competition to win tickets.",
        "Hey, are we still meeting at 6?",
        "I'm going to attend class today.",
        "Call me when you are free.",
        "You have been selected for a special prize. Click here.",
        "Ok see you at 7.",
    ]


def _preview(text: str, max_len: int = 60) -> str:
    t = " ".join(str(text).split())
    if len(t) <= max_len:
        return t
    return t[: max_len - 1] + "…"


def _make_sender(seed: int, counter: int) -> str:
    """Deterministic sender identity (name + phone-like number)."""
    names = [
        "Amit",
        "Priya",
        "Rahul",
        "Neha",
        "Suresh",
        "Ananya",
        "Vikram",
        "PayTM",
        "Bank",
        "Courier",
        "Unknown",
    ]
    rng = random.Random(seed * 1000003 + counter)
    name = names[rng.randrange(0, len(names))]
    # India-like 10-digit mobile starting with 6-9
    first = rng.choice([6, 7, 8, 9])
    rest = rng.randrange(10**8, 10**9)
    number = f"+91 {first}{rest}"[-14:]
    return f"{name} ({number})"


def _normalize_phone(s: str) -> str:
    return "".join(ch for ch in str(s) if ch.isdigit())


def _read_jsonl(path: Path, max_items: int = 200) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    items: List[Dict[str, Any]] = []
    # Read last N lines in a simple way (file is small in this project).
    with path.open("r", encoding="utf-8") as f:
        lines = f.readlines()[-max_items:]
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        try:
            items.append(json.loads(ln))
        except Exception:
            continue
    # newest first
    return list(reversed(items))


def main() -> None:
    st.set_page_config(page_title="SMS Spam Detection", layout="centered")

    st.title("SMS Spam Detection")
    st.caption("TF-IDF + Machine Learning (Spam vs Ham)")

    model_path = get_model_path()
    if not model_path.exists():
        st.error("Model not found.")
        st.code(".\\.venv\\Scripts\\python.exe -m src.train", language="powershell")
        st.stop()

    try:
        pipeline = load_pipeline(model_path)
    except Exception as e:
        st.error("Failed to load model pipeline.")
        st.write(e)
        st.stop()

    project_root = Path(__file__).resolve().parent

    # Session state for the live inbox
    st.session_state.setdefault("inbox_running", False)
    st.session_state.setdefault("inbox_items", [])  # list[dict]
    st.session_state.setdefault("inbox_last_emit", 0.0)
    st.session_state.setdefault("inbox_seed", 42)
    st.session_state.setdefault("inbox_counter", 0)

    with st.sidebar:
        st.header("Options")
        realtime = st.toggle("Real-time detection", value=True)
        advanced = st.toggle("Advanced mode", value=False)
        top_k = st.slider("Top terms (advanced)", 5, 20, 10, disabled=not advanced)

        st.divider()
        st.subheader("Live SMS detector (real)")
        st.caption("Connects via Twilio webhook → local receiver → this UI")
        real_enabled = st.toggle("Enable real SMS (Twilio)", value=False)
        twilio_number = st.text_input(
            "Connected Twilio number (optional filter — last 10 digits)",
            placeholder="e.g., 4155552671",
            disabled=not real_enabled,
        )
        user_phone = st.text_input(
            "Your phone number (filter)",
            placeholder="e.g., +91 9876543210",
            disabled=not real_enabled,
        )
        show_full_text_real = st.toggle(
            "Show full SMS text (real)",
            value=False,
            disabled=not real_enabled,
        )
        real_interval_s = st.slider(
            "Refresh every (seconds)",
            1,
            10,
            2,
            disabled=not real_enabled,
        )
        live_sms_button = st.button("Live SMS Detector", disabled=not real_enabled)

        st.divider()
        st.subheader("Live inbox simulation")
        live_enabled = st.toggle("Enable live inbox feed", value=False)
        interval_s = st.slider("New SMS every (seconds)", 1, 10, 3, disabled=not live_enabled)
        source = st.selectbox(
            "Message source",
            ["Sample messages", "From dataset (data/SMSSpamCollection)"],
            disabled=not live_enabled,
        )

        show_full_text = st.toggle("Show full message text", value=False, disabled=not live_enabled)

        threshold_ui: Optional[float] = None
        if advanced:
            # If predict_proba exists, user can choose a probability threshold.
            # If only decision_function exists, typical threshold is 0.0.
            if hasattr(pipeline, "predict_proba"):
                threshold_ui = st.slider(
                    "Spam threshold (probability)",
                    0.05,
                    0.95,
                    0.50,
                    0.05,
                    disabled=not live_enabled and not advanced,
                )
            elif hasattr(pipeline, "decision_function"):
                threshold_ui = st.slider(
                    "Spam threshold (score)",
                    -3.0,
                    3.0,
                    0.0,
                    0.1,
                    disabled=not live_enabled and not advanced,
                )

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            if st.button("Start", disabled=not live_enabled):
                st.session_state.inbox_running = True
        with col_b:
            if st.button("Stop", disabled=not live_enabled):
                st.session_state.inbox_running = False
        with col_c:
            if st.button("Clear", disabled=not live_enabled):
                st.session_state.inbox_items = []
                st.session_state.inbox_counter = 0
                st.session_state.inbox_last_emit = 0.0

    st.subheader("Enter SMS")
    message = st.text_area(
        "Paste or type a single SMS message",
        height=120,
        placeholder="Example: Congratulations! You won a free lottery...",
    )

    run_now = realtime or st.button("Detect")
    if run_now:
        if not message.strip():
            st.warning("Please enter a message.")
        else:
            result = predict_one(pipeline, message, threshold=threshold_ui)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Prediction", result.label)
            with col2:
                if result.spam_score is None:
                    st.metric("Confidence", "N/A")
                else:
                    if 0.0 <= result.spam_score <= 1.0:
                        st.metric("Spam probability", f"{result.spam_score:.3f}")
                    else:
                        st.metric("Spam score", f"{result.spam_score:.3f}")

            if advanced:
                with st.expander("Why this prediction? (top contributing terms)"):
                    terms = explain_top_terms(pipeline, message, top_k=top_k)
                    if not terms:
                        st.info(
                            "Explanation is available when the saved model is a linear model (e.g., Logistic Regression)."
                        )
                    else:
                        df_terms = pd.DataFrame(terms, columns=["term", "contribution"]).head(top_k)
                        st.dataframe(df_terms, width="stretch")

                with st.expander("Batch check (one SMS per line)"):
                    batch_text = st.text_area(
                        "Paste multiple messages (each on a new line)",
                        height=140,
                        placeholder="Win ₹10000 now\nLet's meet tomorrow\n...",
                    )
                    if st.button("Detect batch"):
                        lines = [ln.strip() for ln in batch_text.splitlines() if ln.strip()]
                        if not lines:
                            st.warning("No messages found.")
                        else:
                            preds = pipeline.predict(lines)
                            out = pd.DataFrame(
                                {"message": lines, "prediction": [ _safe_label(p) for p in preds ]}
                            )
                            st.dataframe(out, width="stretch")

    # Real SMS (Twilio) view
    if real_enabled:
        st.subheader("Real-time SMS (Twilio)")
        st.caption(
            "This shows SMS that were received by your Twilio number and posted to the local receiver."
        )

        inbox_path = project_root / "data" / "inbox_twilio.jsonl"
        st.code(str(inbox_path), language="text")

        # Load + filter
        items = _read_jsonl(inbox_path, max_items=300)
        phone_filter = _normalize_phone(user_phone)
        twilio_filter = _normalize_phone(twilio_number)
        if twilio_filter:
            twilio_filter = twilio_filter[-10:]
        if phone_filter:
            def _match(it: Dict[str, Any]) -> bool:
                frm = _normalize_phone(it.get("from", ""))
                to = _normalize_phone(it.get("to", ""))
                ok_user = phone_filter in frm or phone_filter in to
                if not twilio_filter:
                    return ok_user
                return ok_user and (twilio_filter in to)

            items = [it for it in items if _match(it)]
        elif twilio_filter:
            items = [
                it
                for it in items
                if twilio_filter in _normalize_phone(it.get("to", ""))
            ]

        if not items:
            st.info(
                "No real SMS found yet. Make sure the receiver server is running and Twilio webhook is configured."
            )
        else:
            df_real = pd.DataFrame(items)
            # Phone inbox-style columns
            df_real = df_real.rename(
                columns={
                    "from": "sender",
                    "to": "to",
                    "prediction": "prediction",
                    "score": "score",
                    "message": "message",
                    "time": "time",
                }
            )
            df_real["preview"] = df_real["message"].map(lambda x: _preview(x))

            cols = ["time", "sender", "preview", "prediction"]
            if advanced and "score" in df_real.columns:
                cols.append("score")
            if show_full_text_real:
                cols.insert(3, "message")
            cols = [c for c in cols if c in df_real.columns]

            st.dataframe(df_real[cols], width="stretch", hide_index=True)

        # When user clicks the Live SMS Detector button, start auto-refreshing.
        # This does not read SMS directly from a phone number; it refreshes the UI.
        if live_sms_button:
            st.session_state["real_sms_running"] = True

        if st.session_state.get("real_sms_running", False):
            time.sleep(0.2)
            # basic timed refresh
            st.session_state.setdefault("real_sms_last", 0.0)
            now = time.time()
            if now - float(st.session_state["real_sms_last"]) >= float(real_interval_s):
                st.session_state["real_sms_last"] = now
                st.rerun()

    # Live inbox simulation (same page)
    if live_enabled:
        st.subheader("Live Inbox")
        st.caption("Simulated incoming SMS messages with real-time spam detection")

        if source == "From dataset (data/SMSSpamCollection)":
            pool = _load_optional_dataset_messages(project_root)
            if not pool:
                st.info("Dataset not found. Using sample messages instead.")
                pool = _get_sample_messages()
        else:
            pool = _get_sample_messages()

        # Emit at most 1 message per rerun, spaced by interval
        now = time.time()
        if st.session_state.inbox_running and (now - float(st.session_state.inbox_last_emit) >= float(interval_s)):
            st.session_state.inbox_last_emit = now
            st.session_state.inbox_counter = int(st.session_state.inbox_counter) + 1

            # Deterministic selection based on seed + counter
            seed = int(st.session_state.inbox_seed)
            counter = int(st.session_state.inbox_counter)
            msg_rng = random.Random(seed + counter)
            msg = pool[msg_rng.randrange(0, len(pool))]

            sender = _make_sender(seed=seed, counter=counter)

            res = predict_one(pipeline, msg, threshold=threshold_ui)
            item = {
                "time": time.strftime("%H:%M:%S"),
                "sender": sender,
                "preview": _preview(msg),
                "message": msg,
                "prediction": res.label,
            }
            if res.spam_score is not None:
                item["score"] = res.spam_score

            st.session_state.inbox_items = [item] + list(st.session_state.inbox_items)
            st.session_state.inbox_items = st.session_state.inbox_items[:50]

        # Render inbox table
        inbox_df = pd.DataFrame(st.session_state.inbox_items)
        if inbox_df.empty:
            st.info("Click Start to begin receiving messages.")
        else:
            cols = ["time", "sender", "preview", "prediction"]
            if advanced and "score" in inbox_df.columns:
                cols.append("score")
            if show_full_text:
                cols.insert(3, "message")

            # Only show columns that exist
            cols = [c for c in cols if c in inbox_df.columns]
            st.dataframe(inbox_df[cols], width="stretch", hide_index=True)

        # Auto-rerun while running to simulate real-time incoming messages.
        if st.session_state.inbox_running:
            time.sleep(0.2)
            st.rerun()

    st.divider()
    st.caption(f"Model: {model_path}")


if __name__ == "__main__":
    main()
