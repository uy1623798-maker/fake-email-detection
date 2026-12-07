from __future__ import annotations

import hashlib
import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

import train_model
MODEL_FILE, train = train_model.MODEL_FILE, train_model.train
PRETRAINED_MODEL_FILE = train_model.ROOT / "models" / "pretrained_detector.joblib"

st.set_page_config(page_title="EmailShield | Fake Email Detector", page_icon="✉️", layout="wide")
st.markdown("""
<style>
  :root { --ink: #142a43; --muted: #64748b; --blue: #2563eb; --line: #e4ebf4; }
  .stApp { background: radial-gradient(ellipse at 12% 0%, #e6efff 0, transparent 38%), #f6f8fc; color: var(--ink); }
  [data-testid="stHeader"] { background: transparent; }
  [data-testid="stMainBlockContainer"] { padding-top: 2.2rem; max-width: 1320px; }
  [data-testid="stMain"] p, [data-testid="stMain"] label, [data-testid="stMain"] [data-testid="stWidgetLabel"] p { color: #243b58; }
  h1 { color: var(--ink); letter-spacing: -.045em; font-weight: 800; }
  h2, h3 { color: #1e3552; letter-spacing: -.025em; }
  [data-testid="stCaptionContainer"] { color: var(--muted); }
  [data-testid="stMetric"] { background: rgba(255,255,255,.92); border: 1px solid var(--line); border-radius: 18px; padding: 17px 20px; box-shadow: 0 8px 26px #18365a0b; }
  [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 650; }
  [data-testid="stMetricValue"] { color: var(--blue); font-weight: 800; }
  [data-testid="stForm"] { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 20px; box-shadow: 0 12px 34px #18365a0c; }
  [data-testid="stTextArea"] textarea { border-radius: 12px; border: 1px solid #c9d7e8; background: #f8fbff; color: #142a43; }
  [data-testid="stTextArea"] textarea::placeholder { color: #667b95; opacity: 1; }
  [data-testid="stTextArea"] textarea:focus { border-color: var(--blue); box-shadow: 0 0 0 2px #2563eb20; }
  [data-testid="stSelectbox"] [data-baseweb="select"] > div { border-radius: 12px; background: #f8fbff; border-color: #c9d7e8; color: #142a43; }
  [data-testid="stSelectbox"] [data-baseweb="select"] span, [data-testid="stSelectbox"] svg { color: #142a43; fill: #142a43; }
  .stApp .stButton button[kind="secondary"] { border-radius: 12px; min-height: 2.8rem; font-weight: 700; background: #ffffff; border: 1px solid #aebfd4; color: #142a43; }
  .stApp .stButton button[kind="secondary"] p { color: #142a43 !important; }
  .stApp .stButton button[kind="secondary"]:hover { background: #eaf2ff; border-color: #2563eb; color: #142a43; }
  .stApp [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] { border-radius: 12px; min-height: 2.8rem; font-weight: 750; background: #1d4ed8; border: 1px solid #1d4ed8; color: #ffffff; box-shadow: 0 5px 14px #2563eb28; }
  .stApp [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"] p { color: #ffffff !important; }
  .stApp [data-testid="stFormSubmitButton"] button[kind="primaryFormSubmit"]:hover { background: #1e40af; border-color: #1e40af; }
  [data-testid="stSidebar"] { background: #101d31; }
  [data-testid="stSidebar"] * { color: #e7eef9; }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #a9b8ce; }
  [data-testid="stAlert"] { border-radius: 14px; }
  [data-testid="stAlertContentSuccess"] { background: #dcfce7; color: #14532d; }
  [data-testid="stAlertContentError"] { background: #fee2e2; color: #7f1d1d; }
  [data-testid="stAlertContentWarning"] { background: #fef3c7; color: #78350f; }
  [data-testid="stAlertContentInfo"] { background: #dbeafe; color: #1e3a8a; }
  [data-testid="stAlert"] p, [data-testid="stAlert"] strong { color: #172c45 !important; }
  [data-testid="stExpander"] { border-color: var(--line); border-radius: 14px; background: #ffffffb8; }
  @media (max-width: 720px) { [data-testid="stMainBlockContainer"] { padding: 1.2rem 1rem 2rem; } [data-testid="stForm"] { padding: 14px; } }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifact():
    for path in (PRETRAINED_MODEL_FILE, MODEL_FILE):
        if path.exists():
            artifact = joblib.load(path)
            if artifact.get("dataset_version") == "kaggle-ceas08-v4":
                return artifact
    return train()

artifact = load_artifact()

@st.cache_resource
def evaluate_models_on_holdout(dataset_hash: str, model_names: tuple[str, ...]):
    """Recreate the untouched test split and measure each packaged model on it."""
    frame, _ = train_model.load_data()
    current_hash = hashlib.sha256(
        pd.util.hash_pandas_object(frame, index=False).values.tobytes()
    ).hexdigest()
    if current_hash != dataset_hash:
        return None
    _, X_test, _, y_test = train_test_split(
        frame["text"], frame["label"], test_size=0.20,
        random_state=2026, stratify=frame["label"],
    )
    models = artifact.get("models", {})
    if any(name not in models for name in model_names):
        return None
    rows = []
    for name in model_names:
        predicted = models[name].predict(X_test)
        matrix = confusion_matrix(y_test, predicted, labels=[0, 1])
        tn, fp, fn, tp = matrix.ravel()
        rows.append({
            "Algorithm": name,
            "Holdout accuracy (%)": accuracy_score(y_test, predicted) * 100,
            "Suspicious precision (%)": precision_score(y_test, predicted, pos_label=1, zero_division=0) * 100,
            "Suspicious recall (%)": recall_score(y_test, predicted, pos_label=1, zero_division=0) * 100,
            "Suspicious F1 (%)": f1_score(y_test, predicted, pos_label=1, zero_division=0) * 100,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
            "Confusion Matrix": matrix.tolist(),
        })
    return rows

st.title("✉️ EmailShield")
st.write("**Check an email in two steps:** paste its subject and message, then click **Check email**. After changing the text, click the button again to refresh that email's result.")
st.caption("Want to try it first? Use either example below. No model setup is needed.")

if "email_text" not in st.session_state:
    st.session_state.email_text = ""

example_columns = st.columns(3)
with example_columns[0]:
    spam_example = st.button("Try suspicious example", width="stretch")
with example_columns[1]:
    good_example = st.button("Try normal example", width="stretch")
with example_columns[2]:
    clear = st.button("Clear", width="stretch")

if spam_example:
    st.session_state.email_text = "Congratulations! You won a cash prize. Send your bank details now to claim it."
elif good_example:
    st.session_state.email_text = "Hi team, our project meeting is scheduled for Tuesday. Please review the agenda."
elif clear:
    st.session_state.email_text = ""

with st.form("email_check_form"):
    email_text = st.text_area(
        "Email subject and message", key="email_text", height=200,
        placeholder="Paste the complete email subject and message here...",
    )
    submitted = st.form_submit_button("Check email", type="primary", width="stretch")

if submitted or spam_example or good_example:
    st.subheader("Result for this email")
    if not email_text.strip():
        st.info("Paste an email first, then click **Check email**.")
    else:
        main_model = artifact["model"]
        features = main_model.named_steps["tfidf"].transform([email_text])
        if features.nnz == 0:
            st.warning("The model does not recognize words in this message. Paste the complete subject and message to try again.")
        else:
            predictions = {
                name: int(candidate.predict([email_text])[0])
                for name, candidate in artifact["models"].items()
            }
            votes = sum(predictions.values())
            vote_count = len(predictions)
            is_tied = votes * 2 == vote_count
            vote_threshold = int(artifact.get("vote_threshold", (vote_count + 1) // 2))
            is_suspicious = not is_tied and votes >= vote_threshold
            suspicious_score = 100 * votes / vote_count
            if is_suspicious:
                st.error("🚨 **Likely suspicious email**")
                st.write("**What to do:** Do not open links or attachments. Verify the sender through an official website or known phone number.")
            elif is_tied:
                st.warning("⚠️ **Models disagree — review this email manually**")
                st.write("Do not rely on an automatic verdict. Verify the sender and any links through a trusted channel.")
            else:
                st.success("✅ **Likely legitimate email**")
                st.write("**What to do:** Check the sender and links before taking action. This result is not a safety guarantee.")
            st.metric("Models flagging this email", f"{votes}/{vote_count}")
            vote_cols = st.columns(2)
            vote_cols[0].metric("Suspicious predictions for this email", votes)
            vote_cols[1].metric("Legitimate predictions for this email", vote_count - votes)
            st.progress(suspicious_score / 100)
            st.caption("This is a model vote count, not a probability. A tie is flagged for review. Verify the sender and links independently; the models can make mistakes.")
            if 0 < votes < vote_count and not is_tied:
                st.warning("The models disagree. Treat this email cautiously and verify it through a trusted channel.")

            st.subheader(f"How all {len(artifact['models'])} compared models classified this email")
            holdout_rows = evaluate_models_on_holdout(
                artifact.get("dataset_sha256", ""), tuple(artifact["models"].keys())
            ) if artifact.get("dataset_sha256") else None
            holdout_by_name = {row["Algorithm"]: row for row in holdout_rows} if holdout_rows else {}
            st.caption("These predictions update for the last email submitted with **Check email**. Holdout accuracy and F1 are fixed aggregate measurements on a separate, labeled test set; they are not confidence scores for this email.")
            comparison = pd.DataFrame([
                {
                    "Algorithm": name,
                    "Prediction for this email": "Suspicious" if predictions[name] == 1 else "Legitimate",
                    "Holdout accuracy": f"{holdout_by_name[name]['Holdout accuracy (%)']:.2f}%" if name in holdout_by_name else f"{artifact['accuracies'][name]:.2f}% validation",
                    "Suspicious F1": f"{holdout_by_name[name]['Suspicious F1 (%)']:.2f}%" if name in holdout_by_name else "Not available",
                    "TN / FP / FN / TP": "{TN} / {FP} / {FN} / {TP}".format(**holdout_by_name[name]) if name in holdout_by_name else "Not available",
                    "Included in verdict vote": "Yes",
                }
                for name, candidate in artifact["models"].items()
            ])
            st.dataframe(comparison, hide_index=True, width="stretch")
            if holdout_by_name:
                with st.expander("Fixed holdout confusion matrix for each model"):
                    st.info("These matrices evaluate each model on the same held-out emails with known labels, so they intentionally stay the same when you change the email above. For a new unlabeled email, see the changing model predictions and vote counts; its confusion matrix cannot be calculated until its true label is known.")
                    st.caption("Rows are actual labels and columns are predicted labels. Label 0 = legitimate; label 1 = suspicious. A false negative means a suspicious email was labeled legitimate.")
                    for name, row in holdout_by_name.items():
                        st.markdown(f"**{name}** — accuracy {row['Holdout accuracy (%)']:.2f}%, suspicious F1 {row['Suspicious F1 (%)']:.2f}%")
                        st.dataframe(pd.DataFrame(
                            row["Confusion Matrix"],
                            index=["Actual legitimate (0)", "Actual suspicious (1)"],
                            columns=["Predicted legitimate (0)", "Predicted suspicious (1)"],
                        ), width="stretch")
            else:
                st.info("Per-model holdout scores are unavailable because this model artifact does not match the current labeled dataset. The validation accuracy above is shown without implying it is a per-email confidence score.")

with st.expander(f"About the dataset and {len(artifact['models'])} model comparison"):
    st.write(f"**Dataset:** balanced Kaggle CEAS_08 sample with {artifact['training_rows']:,} labelled emails.")
    st.write(f"**Top validation model:** {artifact['model_name']} - {artifact['accuracies'][artifact['model_name']]:.2f}% validation accuracy. The app flags an email at {artifact.get('vote_threshold', (len(artifact['models']) + 1) // 2)} or more suspicious votes out of {len(artifact['models'])}; ties go to manual review.")
    report = artifact["report"]
    st.write(f"**Untouched holdout ({artifact['evaluation_rows']:,} emails):** {report['accuracy'] * 100:.2f}% accuracy; suspicious-email precision {report['1']['precision'] * 100:.2f}%, recall {report['1']['recall'] * 100:.2f}%, F1 {report['1']['f1-score'] * 100:.2f}%.")
    st.markdown("**Ensemble confusion matrix** — rows are actual labels, columns are predicted labels; label 0 = legitimate, label 1 = suspicious.")
    st.dataframe(pd.DataFrame(
        artifact["confusion_matrix"],
        index=["Actual legitimate (0)", "Actual suspicious (1)"],
        columns=["Predicted legitimate (0)", "Predicted suspicious (1)"],
    ), width="stretch")
    st.caption("The vote threshold is selected from validation data to meet at least 90% suspicious precision and recall where feasible. Holdout metrics are aggregate results on this Kaggle sample; tied votes are counted as suspicious there and sent for manual review in the app. These figures are not confidence for an individual email and may not predict performance on a different inbox.")
    accuracy_frame = pd.DataFrame(
        {"Algorithm": list(artifact["accuracies"].keys()), "Validation accuracy (%)": list(artifact["accuracies"].values())}
    ).sort_values("Validation accuracy (%)", ascending=False).set_index("Algorithm")
    st.bar_chart(accuracy_frame, horizontal=True, color="#3978c5", height=480)
    st.dataframe(accuracy_frame.style.format("{:.2f}%"), width="stretch")
    st.caption(f"{len(artifact['accuracies'])} supervised algorithms compared on the same validation split; final metrics come from the separate untouched holdout.")

with st.expander("How this system works"):
    st.markdown("""
1. The labelled Kaggle CEAS_08 email dataset is split into training and test portions.
2. Email text is converted into TF-IDF features.
3. Fourteen supervised text classifiers are compared on one validation split.
4. A suspicious-vote cutoff is selected on validation data; ties are sent for manual review. Final metrics use a separate untouched holdout set.

Dataset performance does not guarantee performance on new emails. Use a representative, independently labelled test set before production deployment.
""")
