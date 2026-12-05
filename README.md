# Fake Email Detection System

A Streamlit application that classifies email text as likely legitimate or suspicious using supervised machine learning.

The app uses a Linear SVM text classifier. Its score is a scaled decision signal, not a calibrated probability. Paste a complete subject and body; the model does not inspect sender authentication, URLs, attachments, or mail headers. Never treat its verdict as proof that an email is safe.

## Models

- Logistic Regression
- Linear SVM
- Random Forest and Extra Trees

Training compares four models on a development validation split, then evaluates the selected model once on a separate stratified 20% holdout. The latest local run achieved 99.20% holdout accuracy, with phishing precision and recall both 99.20% (4 false alarms and 4 missed suspicious emails among 999 test messages). This is a corpus-specific benchmark, not a production guarantee. The artifact stores the model, threshold, data hash and holdout report in `models/fake_email_detector.joblib`.

## Run it

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Add your dataset

The project uses `data/kaggle_emails.csv`, a balanced sample of 5,000 emails from CEAS_08 in the [Kaggle Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset). Exact normalized duplicates are removed; the final 20% is held untouched until final evaluation. For a production decision, gather recent, representative emails from the intended inboxes and have them reliably labelled, then evaluate on a future-time/source-separated test set. Retrain and monitor drift before deployment. No classifier can be made right for every email from a finite dataset.

## Notebook

Open `notebooks/fake_email_detection.ipynb` in Jupyter and run every cell to see dataset loading, TF-IDF feature extraction, separate model accuracies, and comparison.
