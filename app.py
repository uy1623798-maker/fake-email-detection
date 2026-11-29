from __future__ import annotations

import importlib
import joblib
import streamlit as st

import train_model
train_model = importlib.reload(train_model)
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
  .stButton button[kind="primary"] { border-radius: 12px; min-height: 2.8rem; font-weight: 750; background: #2563eb; border-color: #2563eb; color: #fff; box-shadow: 0 5px 14px #2563eb28; }
  .stButton button[kind="primary"] p { color: #fff !important; }
  [data-testid="stSidebar"] { background: #101d31; }
  [data-testid="stSidebar"] * { color: #e7eef9; }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color: #a9b8ce; }
  [data-testid="stAlert"] { border-radius: 14px; }
  [data-testid="stAlert"] p { color: #172c45 !important; }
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
st.caption("Check an email and compare the test accuracy of supervised machine learning models.")

with st.sidebar:
    st.header("Dataset & model")
    st.write(f"**Best test model:** {artifact['model_name']}")
    st.write(f"**Labelled emails:** {artifact['training_rows']}")
    st.caption(f"Dataset: {artifact['source']}")
    if st.button("Retrain models"):
        artifact = train()
        st.cache_resource.clear()
        st.success("Models retrained successfully.")
    st.caption("Dataset: balanced CEAS_08 sample from Kaggle. Results may vary on new emails.")

left, right = st.columns([1.25, 1])
with left:
    st.subheader("Email checker")
    st.caption("Paste the email below, choose a model, and see its prediction.")
    with st.form("email_check_form"):
        email_text = st.text_area(
            "Email content", height=230,
            placeholder="Paste the subject and message body here...",
        )
        model_choice = st.selectbox("Choose a model", list(artifact["accuracies"].keys()),
                                    index=list(artifact["accuracies"].keys()).index(artifact["model_name"]))
        check = st.form_submit_button("Check email", type="primary", use_container_width=True)

    # Keep the verdict directly below the checker so users do not miss it
    # beneath the longer model-comparison section.
    if check:
        st.markdown("---")
        st.subheader("Email check result")
        if not email_text.strip():
            st.info("Paste the email subject and message above, then click **Check email**.")
        else:
            probability_model = artifact["models"]["Logistic Regression"]
            features = probability_model.named_steps["tfidf"].transform([email_text])
            prediction = int(artifact["models"][model_choice].predict([email_text])[0])
            if features.nnz == 0:
                st.warning("This email contains no words recognized by the model. Please paste the complete subject and message; the result may be unreliable.")
            elif prediction:
                st.error("🚨 **This email appears suspicious or fake.**")
                st.write(f"Selected model: **{model_choice}**")
                st.warning("Do not open links or attachments. Verify the sender using an official website or a known phone number.")
            else:
                st.success("✅ **This email appears likely to be legitimate.**")
                st.write(f"Selected model: **{model_choice}**")
                st.warning("This is a model prediction, not a guarantee of safety. Check the sender's address and links before taking action.")

            if features.nnz:
                suspicious_probability = probability_model.predict_proba([email_text])[0][1] * 100
                st.metric("This email: suspicious score", f"{suspicious_probability:.2f}%")
                st.progress(float(suspicious_probability / 100))
                st.caption("This score is calculated from this email by Logistic Regression; it may differ from the selected model's verdict. It is not a verified probability or a guarantee.")

with right:
    st.subheader("Model test accuracy")
    st.caption("These scores describe each model on the same test dataset. They do not change with the email you enter.")
    accuracy_frame = __import__("pandas").DataFrame(
        {"Algorithm": list(artifact["accuracies"].keys()), "Accuracy (%)": list(artifact["accuracies"].values())}
    ).sort_values("Accuracy (%)", ascending=False).set_index("Algorithm")
    st.bar_chart(accuracy_frame, horizontal=True, color="#3978c5", height=480)
    st.dataframe(accuracy_frame.style.format("{:.2f}%"), use_container_width=True)
    st.caption("Accuracy is measured on the held-out 25% test split from the CSV dataset.")

st.subheader("Supervised model accuracy")
st.caption(f"{len(artifact['accuracies'])} algorithms evaluated on the same held-out 25% test split. These test scores stay the same for different emails.")
accuracy_items = list(artifact["accuracies"].items())
for row_start in range(0, len(accuracy_items), 4):
    metric_cols = st.columns(4)
    for col, (name, score) in zip(metric_cols, accuracy_items[row_start:row_start + 4]):
        col.metric(name, f"{score:.2f}%", "test accuracy")

with st.expander("How this system works"):
    st.markdown("""
1. The labelled Kaggle CEAS_08 email dataset is split into training and test portions.
2. Email text is converted into TF-IDF features.
3. Fourteen commonly used supervised text classifiers are trained and compared on the same split.
4. Select any model above to classify the pasted email.

Accuracy on this dataset does not guarantee performance on new emails.
""")
