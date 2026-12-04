from __future__ import annotations

import math
import joblib
import pandas as pd
import streamlit as st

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
            if artifact.get("dataset_version") == "kaggle-ceas08-v1":
                return artifact
    return train()

artifact = load_artifact()

st.title("✉️ EmailShield")
st.write("**Check an email in two steps:** paste its subject and message, then click **Check email**.")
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
        model = artifact["models"][artifact["model_name"]]
        features = model.named_steps["tfidf"].transform([email_text])
        if features.nnz == 0:
            st.warning("The model does not recognize words in this message. Paste the complete subject and message to try again.")
        else:
            margin = float(model.decision_function([email_text])[0])
            suspicious_score = 100 / (1 + math.exp(-max(-50, min(50, margin))))
            if margin >= 0:
                st.error("🚨 **Likely suspicious email**")
                st.write("**What to do:** Do not open links or attachments. Verify the sender through an official website or known phone number.")
            else:
                st.success("✅ **Likely legitimate email**")
                st.write("**What to do:** Check the sender and links before taking action. This result is not a safety guarantee.")
            st.metric("Suspicious score for this email", f"{suspicious_score:.2f}%")
            st.progress(suspicious_score / 100)
            st.caption("The verdict and score come from the same Linear SVM. The score is a scaled model signal, not a verified probability or safety guarantee.")

            st.subheader("How all 14 models classified this email")
            st.caption("Prediction is for the email above. Test accuracy is each model's score on the held-out 25% of labelled emails; it does not change for each email or measure confidence in this prediction.")
            comparison = pd.DataFrame([
                {
                    "Algorithm": name,
                    "Prediction for this email": "Suspicious" if int(candidate.predict([email_text])[0]) == 1 else "Legitimate",
                    "Test accuracy": f"{artifact['accuracies'][name]:.2f}%",
                    "Used for main result": "Yes" if name == artifact["model_name"] else "",
                }
                for name, candidate in artifact["models"].items()
            ])
            st.dataframe(comparison, hide_index=True, width="stretch")

with st.expander("About the dataset and 14 model test results"):
    st.write(f"**Dataset:** balanced Kaggle CEAS_08 sample with {artifact['training_rows']:,} labelled emails.")
    st.write(f"**Highest test accuracy:** {artifact['model_name']} - {artifact['accuracies'][artifact['model_name']]:.2f}% on this dataset.")
    st.caption("These scores were measured once on the held-out test dataset. They are not the accuracy or confidence of the email you paste.")
    accuracy_frame = pd.DataFrame(
        {"Algorithm": list(artifact["accuracies"].keys()), "Accuracy (%)": list(artifact["accuracies"].values())}
    ).sort_values("Accuracy (%)", ascending=False).set_index("Algorithm")
    st.bar_chart(accuracy_frame, horizontal=True, color="#3978c5", height=480)
    st.dataframe(accuracy_frame.style.format("{:.2f}%"), width="stretch")
    st.caption(f"{len(artifact['accuracies'])} supervised algorithms evaluated on the same held-out 25% test split.")

with st.expander("How this system works"):
    st.markdown("""
1. The labelled Kaggle CEAS_08 email dataset is split into training and test portions.
2. Email text is converted into TF-IDF features.
3. Fourteen commonly used supervised text classifiers are trained and compared on the same split.
4. The app uses the highest-scoring Linear SVM for both the verdict and a scaled email-specific score.

Accuracy on this dataset does not guarantee performance on new emails.
""")
