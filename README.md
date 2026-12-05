# Fake Email Detection System

A Streamlit application that classifies email text as likely legitimate or suspicious using supervised machine learning.

The app compares 14 supervised text classifiers and combines their predictions using a suspicious-vote cutoff selected on validation data. A tied vote is sent for manual review. Paste a complete subject and body; the models do not inspect sender authentication, URLs, attachments, or mail headers. Never treat a verdict as proof that an email is safe.

## Models

- Logistic Regression
- Multinomial, Complement, and Bernoulli Naive Bayes
- Linear SVM and RBF SVM
- SGD, Passive Aggressive, Perceptron, and Ridge classifiers
- Decision Tree, Random Forest, Extra Trees, and K-Nearest Neighbors

Training compares these 14 classifiers on the same development validation split and displays every accuracy. It selects the lowest vote cutoff meeting at least 90% suspicious precision and recall on validation data when possible, then evaluates once on a separate stratified 20% holdout; ties are counted as suspicious for holdout metrics and sent for manual review in the app. Results are corpus-specific benchmarks, not production guarantees. The artifact stores the models, validation scores, cutoff, data hash and holdout report in `models/fake_email_detector.joblib`.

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
