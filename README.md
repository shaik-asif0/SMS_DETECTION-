# SMS Spam Detection using Machine Learning

This project builds a machine learning system to classify SMS messages as **Spam** or **Ham (Not Spam)** using **TF-IDF** text vectorization and supervised learning models.

## Project Structure

- `data/` — dataset (downloaded or placed manually)
- `models/` — saved trained model pipeline
- `reports/` — evaluation outputs (confusion matrix, metrics)
- `src/` — training + prediction code
- `scripts/` — helper scripts (dataset download)
- `notebooks/` — Jupyter notebook walkthrough

## Setup

```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

## Get the Dataset

This project expects the **SMS Spam Collection** dataset file named `SMSSpamCollection`.

Option A (recommended): download automatically

```bash
python scripts\\download_dataset.py
```

Option B: place it manually

- Put the raw file at: `data/SMSSpamCollection`
- Format: tab-separated lines: `<label>\t<message>`

## Train + Evaluate

```bash
python -m src.train
```

Outputs:

- Saved model pipeline: `models/spam_pipeline.joblib`
- Metrics JSON: `reports/metrics.json`
- Confusion matrix image: `reports/confusion_matrix.png`

## Predict (CLI)

```bash
python -m src.predict "You won a free iPhone. Click here to claim."
python -m src.predict "Are you coming to class today?"
```

## Optional: Streamlit App

```bash
streamlit run app_streamlit.py
# If streamlit uses the wrong Python, run:
# .\.venv\Scripts\streamlit.exe run app_streamlit.py
```

## Notes

- Preprocessing includes lowercasing, removing non-alphabetic characters, tokenization, and stop-word removal.
- Models included: **Multinomial Naive Bayes** and **Logistic Regression**. The best one on the test split is saved.
