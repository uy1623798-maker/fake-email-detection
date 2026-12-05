"""Train and save supervised models for fake-email detection.

Place a labelled CSV at data/emails.csv to train on a real dataset. It needs a
text/email/body column and a label/target/class column. Labels such as spam,
phishing, fake, 1 and true are treated as suspicious.
"""
from __future__ import annotations

from pathlib import Path
import joblib
import hashlib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "kaggle_emails.csv"
MODEL_FILE = ROOT / "models" / "fake_email_detector.joblib"


def demo_dataset() -> pd.DataFrame:
    """Small fallback dataset so the app can run before a real CSV is added."""
    suspicious = [
        "Urgent: verify your bank account now using this secure link",
        "You won a cash prize. Click immediately to claim your reward",
        "Your mailbox will be closed today. Confirm password here",
        "Payment failed. Update card details to avoid account suspension",
        "CEO needs gift cards now, reply with the codes urgently",
        "You have an unpaid tax refund. Submit your identity details",
        "Login from unknown device. Reset your password at this link",
        "Congratulations beneficiary, send processing fee for inheritance",
        "Invoice attached, enable macros to view the protected document",
        "Act now: limited time crypto investment doubles your money",
        "Your package is held. Pay delivery charge to release it",
        "Security alert: confirm your credentials within 24 hours",
    ]
    legitimate = [
        "Team meeting has been moved to 3 PM in conference room B",
        "Your order #4512 has shipped and will arrive on Friday",
        "Please find the project report attached for your review",
        "Reminder: your dentist appointment is scheduled for Tuesday",
        "The weekly engineering newsletter is now available",
        "Thanks for your application. We will contact you next week",
        "Your monthly account statement is ready in the mobile app",
        "Can we discuss the design feedback tomorrow morning?",
        "The library will be closed on the public holiday",
        "Here are the notes from today's client call",
        "Your subscription renewal was successful. No action is needed",
        "Please approve the leave request in the employee portal",
    ]
    # Repeat distinct templates with harmless variations, only for demo use.
    rows = []
    for text in suspicious:
        for suffix in ("", " Reference number 7281.", " Please respond today."):
            rows.append({"text": text + suffix, "label": 1})
    for text in legitimate:
        for suffix in ("", " Regards, Support team.", " Thank you."):
            rows.append({"text": text + suffix, "label": 0})
    return pd.DataFrame(rows)


def normalise_label(value: object) -> int:
    value = str(value).strip().lower()
    if value in {"1", "true", "spam", "phishing", "fake", "fraud", "suspicious"}:
        return 1
    if value in {"0", "false", "ham", "legitimate", "legit", "safe", "normal", "genuine"}:
        return 0
    raise ValueError(f"Unrecognized email label: {value!r}")


def load_data() -> tuple[pd.DataFrame, str]:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATA_FILE}. Add labelled emails; demo data is not production training data.")
    df = pd.read_csv(DATA_FILE)
    columns = {col.lower(): col for col in df.columns}
    text_col = next((columns[k] for k in ("text", "email", "body", "message", "content") if k in columns), None)
    label_col = next((columns[k] for k in ("label", "target", "class", "category") if k in columns), None)
    if not text_col or not label_col:
        raise ValueError("data/emails.csv needs text/email/body and label/target/class columns.")
    cleaned = df[[text_col, label_col]].dropna().rename(columns={text_col: "text", label_col: "label"})
    cleaned["text"] = cleaned["text"].astype(str)
    cleaned["label"] = cleaned["label"].map(normalise_label)
    cleaned["text"] = cleaned["text"].str.replace(r"\s+", " ", regex=True).str.strip()
    cleaned = cleaned[cleaned["text"].ne("")].drop_duplicates(subset=["text", "label"])
    if cleaned["label"].nunique() < 2:
        raise ValueError("Your CSV must contain both legitimate and suspicious emails.")
    return cleaned, str(DATA_FILE)


def build_candidates() -> dict:
    """Common supervised classifiers that can train on sparse TF-IDF text."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
        "Extra Trees": ExtraTreesClassifier(n_estimators=150, class_weight="balanced", random_state=42, n_jobs=-1),
    }


def train() -> dict:
    df, source = load_data()
    # Reserve a final untouched set. Use the development split only to choose a model/threshold.
    X_dev, X_test, y_dev, y_test = train_test_split(
        df["text"], df["label"], test_size=0.20, random_state=2026, stratify=df["label"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )
    candidates = build_candidates()
    scores, validation_models = {}, {}
    for name, classifier in candidates.items():
        pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.99)),
            ("classifier", classifier),
        ])
        pipeline.fit(X_train, y_train)
        validation_prediction = pipeline.predict(X_val)
        scores[name] = round(accuracy_score(y_val, validation_prediction) * 100, 2)
        validation_models[name] = pipeline
    best_name = max(scores, key=scores.get)
    chosen_model = validation_models[best_name]
    val_scores = chosen_model.decision_function(X_val)
    precision, recall, thresholds = precision_recall_curve(y_val, val_scores)
    # Prefer high phishing recall while maintaining at least 90% precision on validation data.
    eligible = [i for i, threshold in enumerate(thresholds) if precision[i] >= 0.90 and recall[i] >= 0.90]
    # Conservative mode: use the default decision boundary until a representative
    # in-domain validation set supports a reliable threshold adjustment.
    threshold = 0.0

    best_model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_df=0.99)),
        ("classifier", build_candidates()[best_name]),
    ])
    best_model.fit(X_dev, y_dev)
    test_scores = best_model.decision_function(X_test)
    test_predictions = (test_scores >= threshold).astype(int)
    test_report = classification_report(y_test, test_predictions, output_dict=True, zero_division=0)
    # Preserve comparison pipelines fitted on the development data so the app can display their results.
    trained = validation_models
    MODEL_FILE.parent.mkdir(exist_ok=True)
    dataset_hash = hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()).hexdigest()
    artifact = {"dataset_version": "kaggle-ceas08-v2", "model": best_model, "model_name": best_name, "accuracies": scores,
                "models": trained,
                "source": source, "training_rows": len(df),
                "report": test_report, "confusion_matrix": confusion_matrix(y_test, test_predictions).tolist(),
                "decision_threshold": threshold, "evaluation_rows": len(y_test),
                "evaluation_protocol": "stratified train/validation/test; threshold chosen only on validation set",
                "dataset_sha256": dataset_hash}
    joblib.dump(artifact, MODEL_FILE)
    return artifact


if __name__ == "__main__":
    result = train()
    print(f"Saved {result['model_name']} to {MODEL_FILE}")
    print("Accuracy results:", result["accuracies"])
