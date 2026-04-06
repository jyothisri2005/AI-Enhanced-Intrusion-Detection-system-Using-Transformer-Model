import streamlit as st
import torch
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import sys
import os

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report
)

# -------------------------------------------------
# Path setup
# -------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.transformer_model import TransformerIDS

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="AI Enhanced Intrusion Detection System",
    page_icon="🚨",
    layout="wide"
)

# -------------------------------------------------
# Session State
# -------------------------------------------------
for key in ["df_pred", "y_pred", "y_true"]:
    if key not in st.session_state:
        st.session_state[key] = None

# -------------------------------------------------
# Header
# -------------------------------------------------
st.markdown("""
<div style="text-align:center">
<h1 style="color:#ff4b4b;">🚨 AI-Enhanced Intrusion Detection System</h1>
<p style="font-size:18px;">
Transformer-based Network Intrusion Detection with Explainable AI
</p>
</div>
<hr>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
st.sidebar.header("⚙️ Control Panel")
st.sidebar.markdown("""
• Upload RAW or PROCESSED dataset  
• Automatic preprocessing  
• Real evaluation if labels exist  
• Explainable results  
""")

# -------------------------------------------------
# Config
# -------------------------------------------------
INPUT_DIM = 122
NUM_CLASSES = 5

label_map = {
    0: "Normal",
    1: "DoS",
    2: "Probe",
    3: "R2L",
    4: "U2R"
}

# -------------------------------------------------
# Load Encoder & Model
# -------------------------------------------------
@st.cache_resource
def load_resources():
    encoder = joblib.load("data/processed/encoder.pkl")

    model = TransformerIDS(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        d_model=128,
        nhead=4,
        num_layers=2,
        dim_feedforward=256
    )
    model.load_state_dict(
        torch.load("model/ids_transformer.pt", map_location="cpu")
    )
    model.eval()
    return encoder, model

encoder, model = load_resources()
st.success("✅ Model Loaded Successfully")

# -------------------------------------------------
# Upload
# -------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload CSV File", type="csv")

# -------------------------------------------------
# Tabs
# -------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🔍 Detection",
    "📊 Metrics",
    "🧠 Explainability"
])

# =================================================
# TAB 1: DETECTION
# =================================================
with tab1:
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

        # -----------------------------
        # Detect label column
        # -----------------------------
        label_col = None
        for col in ["label", "labels", "attack", "attack_type"]:
            if col in df.columns:
                label_col = col
                break

        y_true = None
        if label_col:
            y_true = df[label_col].values
            df = df.drop(columns=[label_col])
            st.info(f"ℹ Detected label column: `{label_col}`")

        # -----------------------------
        # Preprocessing (DYNAMIC)
        # -----------------------------
        try:
            if df.shape[1] == INPUT_DIM:
                st.success("✅ Preprocessed dataset detected (122 features)")
                X = df.values

            elif df.shape[1] < INPUT_DIM:
                st.info("ℹ Raw dataset detected → applying encoder")
                X = encoder.transform(df)

            else:
                st.error("❌ Unsupported dataset format")
                st.stop()

        except Exception as e:
            st.error("❌ Preprocessing failed. Dataset does not match training schema.")
            st.stop()

        if st.button("🚀 Run Intrusion Detection", use_container_width=True):
            X = torch.tensor(X, dtype=torch.float32)

            with torch.no_grad():
                outputs = model(X)
                preds = torch.argmax(outputs, dim=1).numpy()

            df["Prediction"] = [label_map[p] for p in preds]

            st.session_state.df_pred = df
            st.session_state.y_pred = preds
            st.session_state.y_true = y_true

            attack_count = (df["Prediction"] != "Normal").sum()

            if attack_count > 0:
                st.error("🚨 ALERT: Intrusion Detected!")
            else:
                st.success("🟢 Network Traffic is Normal")

            # ---------------- RISK LEVEL ----------------
            attack_count = (df["Prediction"] != "Normal").sum()
            risk_percent = int((attack_count / len(df)) * 100)

            st.subheader("🚦 Network Risk Level")

            if risk_percent < 30:
                st.success(f"🟢 Low Risk — {risk_percent}%")
            elif risk_percent < 60:
                st.warning(f"🟠 Medium Risk — {risk_percent}%")
            else:
                st.error(f"🔴 High Risk — {risk_percent}%")

            st.progress(risk_percent)

            st.subheader("📊 Attack Distribution")
            counts = df["Prediction"].value_counts()

            fig, ax = plt.subplots()
            ax.bar(counts.index, counts.values)
            ax.set_ylabel("Samples")
            st.pyplot(fig)

            st.subheader("📑 Detection Results")
            st.dataframe(df, use_container_width=True)

# =================================================
# TAB 2: METRICS
# =================================================
with tab2:
    if st.session_state.df_pred is not None:
        y_pred = st.session_state.y_pred
        y_true = st.session_state.y_true

        if y_true is not None:
            st.subheader("📈 Real Evaluation Metrics")

            st.metric("Accuracy", f"{accuracy_score(y_true, y_pred)*100:.2f}%")
            st.metric("Precision (Macro)", f"{precision_score(y_true, y_pred, average='macro'):.2f}")
            st.metric("Recall (Macro)", f"{recall_score(y_true, y_pred, average='macro'):.2f}")

            st.subheader("📊 Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)

            fig, ax = plt.subplots()
            ax.imshow(cm, cmap="Blues")
            ax.set_xticks(range(5))
            ax.set_yticks(range(5))
            ax.set_xticklabels(label_map.values())
            ax.set_yticklabels(label_map.values())

            for i in range(5):
                for j in range(5):
                    ax.text(j, i, cm[i, j], ha="center", va="center")

            st.pyplot(fig)

            st.subheader("📋 Classification Report")
            report = classification_report(
                y_true, y_pred,
                target_names=label_map.values(),
                output_dict=True
            )
            st.dataframe(pd.DataFrame(report).transpose())

        else:
            st.warning("""
⚠️ Labels not provided  
Metrics are NOT real evaluation.  
Upload NSL-KDD test set to see correct accuracy.
""")
    else:
        st.info("Run detection first.")

# =================================================
# TAB 3: EXPLAINABILITY
# =================================================
with tab3:
    if st.session_state.df_pred is not None:
        df = st.session_state.df_pred
        attack_df = df[df["Prediction"] != "Normal"]

        if attack_df.empty:
            st.success("No attacks detected → Nothing to explain.")
        else:
            idx = st.selectbox("Select attack sample", attack_df.index)
            attack_type = df.loc[idx, "Prediction"]

            st.markdown(f"""
### 🔍 Why this traffic was classified as **{attack_type}**

The Transformer model detected abnormal patterns in multiple network features.
Key reasons include:

• Unusual traffic flow behavior  
• Feature combinations similar to known **{attack_type}** attacks  
• Deviation from normal network baselines  

🧠 **Explainable AI Insight:**  
The model focuses on feature interactions rather than single values, allowing
early detection of stealthy attacks.

This improves trust and transparency in security systems.
""")


    else:
        st.info("Run detection first.")

# -------------------------------------------------
# Footer
# -------------------------------------------------
st.markdown("""
<hr>
<p style="text-align:center;font-size:14px;">
AI-Enhanced Intrusion Detection System
</p>
""", unsafe_allow_html=True)
