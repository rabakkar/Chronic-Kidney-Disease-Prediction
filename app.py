import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, silhouette_score,
    classification_report
)

RED = "#B30000"
PURPLE = "#6A0DAD"
BLUE = "#0047AB"
ORANGE = "#ff7f0e"

# Page setup
st.set_page_config(page_title="CKD ML Project", layout="wide")

st.markdown("""
<style>
.big-table [data-testid="stDataFrame"]{
  width: 1100px !important;
  max-width: 1100px !important;
}
.big-table [data-testid="stDataFrame"] *{
  font-size: 16px !important;
}
.wide-table [data-testid="stDataFrame"]{
  width: 100% !important;
}
.wide-table [data-testid="stDataFrame"] *{
  font-size: 16px !important;
}
.small-text { color:#374151; font-size: 1.05rem; line-height: 1.5; }
</style>
""", unsafe_allow_html=True)

# Title + optional image
st.title("CKD Classification Project")

col1, col2 = st.columns([1, 3], vertical_alignment="top")
with col1:
    try:
        img = Image.open("kidney.jpg")
        st.image(img, use_container_width=True)
    except:
        st.info("kidney.jpg not found (optional).")


@st.cache_data
def load_data():
    df = pd.read_csv("kidney_disease.csv")

    data = df.drop(columns=["id"]).copy()

    data["classification"] = data["classification"].astype(str).str.strip()
    data["classification"] = data["classification"].map({"ckd": 1, "notckd": 0})
    data = data.dropna(subset=["classification"])

    y = data["classification"].astype(int)
    X = data.drop(columns=["classification"])

    numeric_like = ["pcv", "wc", "rc"]
    for col in numeric_like:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    numeric = X.select_dtypes(include=["float64", "int64"]).columns.tolist()
    categorical = X.select_dtypes(include=["object"]).columns.tolist()

    for col in numeric:
        X[col] = X[col].fillna(X[col].median())
    for col in categorical:
        X[col] = X[col].fillna(X[col].mode()[0])

    X_encoded = pd.get_dummies(X, columns=categorical, drop_first=True)
    return df, X_encoded, y, X


df, X_encoded, y, X_raw = load_data()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y, test_size=0.2, random_state=0, stratify=y
)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)

acc_log = accuracy_score(y_test, y_pred_log)
prec_log = precision_score(y_test, y_pred_log)
rec_log = recall_score(y_test, y_pred_log)
f1_log = f1_score(y_test, y_pred_log)
report_log = classification_report(y_test, y_pred_log, digits=2)

# Naive Bayes
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
y_pred_nb = nb_model.predict(X_test)

acc_nb = accuracy_score(y_test, y_pred_nb)
prec_nb = precision_score(y_test, y_pred_nb)
rec_nb = recall_score(y_test, y_pred_nb)
f1_nb = f1_score(y_test, y_pred_nb)
report_nb = classification_report(y_test, y_pred_nb, digits=2)

# ROC values
y_prob_log = log_model.predict_proba(X_test)[:, 1]
y_prob_nb = nb_model.predict_proba(X_test.to_numpy())[:, 1]

fpr_log, tpr_log, _ = roc_curve(y_test, y_prob_log)
roc_auc_log = auc(fpr_log, tpr_log)

fpr_nb, tpr_nb, _ = roc_curve(y_test, y_prob_nb)
roc_auc_nb = auc(fpr_nb, tpr_nb)

# Confusion matrices
cm_log = confusion_matrix(y_test, y_pred_log)
cm_nb = confusion_matrix(y_test, y_pred_nb)

fig_conf_log, ax = plt.subplots(figsize=(3, 2.9))
sns.heatmap(cm_log, annot=True, fmt="d", cmap="Blues", ax=ax, cbar=False, annot_kws={"size": 10})
ax.set_xlabel("Predicted", fontsize=9)
ax.set_ylabel("Actual", fontsize=9)
ax.tick_params(axis="both", labelsize=9)
fig_conf_log.tight_layout(pad=0.4)

fig_conf_nb, ax = plt.subplots(figsize=(3, 2.9))
sns.heatmap(cm_nb, annot=True, fmt="d", cmap="Purples", ax=ax, cbar=False, annot_kws={"size": 10})
ax.set_xlabel("Predicted", fontsize=9)
ax.set_ylabel("Actual", fontsize=9)
ax.tick_params(axis="both", labelsize=9)
fig_conf_nb.tight_layout(pad=0.4)

# ROC figures
fig_roc_log, ax = plt.subplots(figsize=(3, 2.9))
ax.plot(fpr_log, tpr_log, color=BLUE, linewidth=2, label=f"AUC = {roc_auc_log:.2f}")
ax.plot([0, 1], [0, 1], "k--", linewidth=1)
ax.set_xlabel("False Positive Rate", fontsize=9)
ax.set_ylabel("True Positive Rate", fontsize=9)
ax.set_title("ROC Curve", fontsize=10)
ax.tick_params(axis="both", labelsize=9)
ax.legend(fontsize=8)
fig_roc_log.tight_layout(pad=0.4)

fig_roc_nb, ax = plt.subplots(figsize=(3, 2.9))
ax.plot(fpr_nb, tpr_nb, color=PURPLE, linewidth=2, label=f"AUC = {roc_auc_nb:.2f}")
ax.plot([0, 1], [0, 1], "k--", linewidth=1)
ax.set_xlabel("False Positive Rate", fontsize=9)
ax.set_ylabel("True Positive Rate", fontsize=9)
ax.set_title("ROC Curve", fontsize=10)
ax.tick_params(axis="both", labelsize=9)
ax.legend(fontsize=8)
fig_roc_nb.tight_layout(pad=0.4)

fig_roc_both, ax = plt.subplots(figsize=(3.0, 2.4))
ax.plot(fpr_log, tpr_log, color=BLUE, linewidth=2, label=f"Logistic (AUC = {roc_auc_log:.2f})")
ax.plot(fpr_nb, tpr_nb, color=ORANGE, linewidth=2, label=f"Naive Bayes (AUC = {roc_auc_nb:.2f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1)
ax.set_xlabel("False Positive Rate", fontsize=9)
ax.set_ylabel("True Positive Rate", fontsize=9)
ax.set_title("ROC Curve", fontsize=10)
ax.tick_params(axis="both", labelsize=9)
ax.legend(fontsize=8)
fig_roc_both.tight_layout(pad=0.4)

# Decision boundary (PCA) for Logistic Regression
pca_db = PCA(n_components=2)
X_train_pca = pca_db.fit_transform(X_train)
log_model_pca = LogisticRegression(max_iter=1000)
log_model_pca.fit(X_train_pca, y_train)

x_min, x_max = X_train_pca[:, 0].min() - 1, X_train_pca[:, 0].max() + 1
y_min, y_max = X_train_pca[:, 1].min() - 1, X_train_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
Z = log_model_pca.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig_boundary, ax = plt.subplots(figsize=(3.0, 2.4))
ax.contourf(xx, yy, Z, alpha=0.25, cmap="coolwarm")
ax.scatter(X_train_pca[:, 0], X_train_pca[:, 1], c=y_train, edgecolors="k", cmap="coolwarm", s=18)
ax.set_title("Decision Boundary - Logistic Regression (PCA)", fontsize=10)
ax.set_xlabel("PCA 1", fontsize=9)
ax.set_ylabel("PCA 2", fontsize=9)
ax.tick_params(axis="both", labelsize=9)
fig_boundary.tight_layout(pad=0.4)

# Best model selection (AUC first, then F1 if tied)
best_name = "Logistic Regression"
best_reason = f"higher AUC ({roc_auc_log:.2f})"
if (roc_auc_nb > roc_auc_log) or (roc_auc_nb == roc_auc_log and f1_nb > f1_log):
    best_name = "Naïve Bayes"
    best_reason = f"higher AUC ({roc_auc_nb:.2f})"
if roc_auc_nb == roc_auc_log:
    if f1_log >= f1_nb:
        best_name = "Logistic Regression"
        best_reason = f"equal AUC; higher/equal F1 ({f1_log:.2f})"
    else:
        best_name = "Naïve Bayes"
        best_reason = f"equal AUC; higher F1 ({f1_nb:.2f})"

# Summary table (LR vs NB)
summary_df = pd.DataFrame({
    "Model": ["Logistic Regression", "Naïve Bayes"],
    "Accuracy": [acc_log, acc_nb],
    "Precision": [prec_log, prec_nb],
    "Recall": [rec_log, rec_nb],
    "F1-score": [f1_log, f1_nb],
    "AUC": [roc_auc_log, roc_auc_nb]
}).round(4)

# Tabs
tab_data, tab_lr, tab_pred, tab_nb, tab_cmp, tab_km, tab_db = st.tabs([
    "Dataset Overview",
    "Logistic Regression",
    "Prediction",
    "Naïve Bayes",
    "ROC Curve",
    "Clustering (K-Means)",
    "Decision Boundary"
])

# Tab 1: Dataset Overview (NO df.info / missing values / class distribution)
with tab_data:
    st.header("Dataset Overview")

    st.markdown("""
    <div class='small-text'>
    Here we introduce the dataset used for CKD classification.
    We show the first rows, feature names, and dataset size (rows & columns).
    </div>
    """, unsafe_allow_html=True)

    st.subheader("First 5 Rows")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Features Name")
    st.code(df.columns.tolist(), language="python")

    st.subheader("Dataset Shape (rows, columns)")
    st.code(str(df.shape))

# Tab 2: Logistic Regression
with tab_lr:
    st.header("Logistic Regression")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc_log:.4f}")
    m2.metric("Precision", f"{prec_log:.4f}")
    m3.metric("Recall", f"{rec_log:.4f}")
    m4.metric("F1-score", f"{f1_log:.4f}")

    st.subheader("Confusion Matrix")
    st.pyplot(fig_conf_log, use_container_width=False)
    st.markdown(
        "<span class='small-text'><b>Confusion Matrix:</b> The diagonal cells are correct predictions. Off-diagonal cells show mistakes.</span>",
        unsafe_allow_html=True
    )

    st.subheader("Classification Report")
    st.code(report_log, language="text")
    st.markdown(
    "<span class='small-text'>"
    "<b>Interpretation:</b> "
    "The classification report shows that the model performs well for both classes. "
    "Class <b>1 (CKD)</b> has high precision and recall, which means most CKD cases are "
    "correctly identified with very few false alarms. "
    "The overall accuracy is high, indicating that the model makes reliable predictions "
    "on the test data."
    "</span>",
    unsafe_allow_html=True
)
    st.subheader("ROC Curve")
    st.pyplot(fig_roc_log, use_container_width=False)
    st.markdown(
    "<span class='small-text'>"
    "<b>ROC Interpretation:</b> "
    "The ROC curve shows the trade-off between the true positive rate and false positive rate. "
    "A curve closer to the top-left corner and a higher AUC value indicate that the model "
    "has strong ability to distinguish between CKD and Not CKD cases."
    "</span>",
    unsafe_allow_html=True
)

# Tab 3: Prediction
with tab_pred:
    st.header("Prediction (Interactive Demo: hemo vs sc)")

    st.markdown("""
    <span class='small-text'>
    Move the sliders to see how Hemoglobin (hemo) and Serum Creatinine (sc) affect the predicted CKD risk.
    </span>
    """, unsafe_allow_html=True)

    feat1, feat2 = "hemo", "sc"
    if feat1 in X_raw.columns and feat2 in X_raw.columns:
        X2 = X_raw[[feat1, feat2]].copy()
        X2[feat1] = pd.to_numeric(X2[feat1], errors="coerce")
        X2[feat2] = pd.to_numeric(X2[feat2], errors="coerce")
        X2 = X2.fillna(X2.median())

        demo_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ])
        demo_pipe.fit(X2, y)

        s1, s2 = st.columns(2)
        with s1:
            hemo_input = st.slider("Hemoglobin (hemo)", 5.0, 18.0, 12.0, 0.1)
        with s2:
            sc_input = st.slider("Serum Creatinine (sc)", 0.5, 10.0, 1.5, 0.1)

        sample = np.array([[hemo_input, sc_input]])
        prob_demo = demo_pipe.predict_proba(sample)[0, 1]
        pred_demo = demo_pipe.predict(sample)[0]

        if pred_demo == 1:
            st.error(f"Model Prediction: CKD | Risk Score: {prob_demo*100:.1f}%")
        else:
            st.success(f"Model Prediction: Not CKD | Risk Score: {prob_demo*100:.1f}%")
    else:
        st.info("Interactive demo disabled because 'hemo'/'sc' were not found.")

# Tab 4: Naive Bayes
with tab_nb:
    st.header("Naïve Bayes Classifier")

    n1, n2, n3, n4 = st.columns(4)
    n1.metric("Accuracy", f"{acc_nb:.4f}")
    n2.metric("Precision", f"{prec_nb:.4f}")
    n3.metric("Recall", f"{rec_nb:.4f}")
    n4.metric("F1-score", f"{f1_nb:.4f}")

    st.subheader("Confusion Matrix")
    st.pyplot(fig_conf_nb, use_container_width=False)
    st.markdown(
        "<span class='small-text'><b>Confusion Matrix:</b> The diagonal cells are correct predictions. Off-diagonal cells show mistakes.</span>",
        unsafe_allow_html=True
    )

    st.subheader("Classification Report")
    st.code(report_nb, language="text")
    st.markdown(
    "<span class='small-text'>"
    "<b>Interpretation:</b> "
    "The classification report shows that Naïve Bayes performs well in detecting CKD cases. "
    "The model has high precision for class <b>1 (CKD)</b>, meaning that when it predicts CKD, "
    "the prediction is usually correct. "
    "The recall value indicates that most CKD patients are successfully identified, "
    "with a small number of missed cases."
    "</span>",
    unsafe_allow_html=True
)

    st.subheader("ROC Curve")
    st.pyplot(fig_roc_nb, use_container_width=False)
    st.markdown(
    "<span class='small-text'>"
    "<b>ROC Interpretation:</b> "
    "The ROC curve shows how well Naïve Bayes separates CKD from Not CKD cases. "
    "Although its AUC is slightly lower than Logistic Regression, it still demonstrates "
    "good discriminative performance."
    "</span>",
    unsafe_allow_html=True
)


# Tab 5: ROC comparison + Summary + Best model rule
with tab_cmp:
    st.header("ROC Curve Comparison")
    st.pyplot(fig_roc_both, use_container_width=False)

    st.markdown(
        "<span class='small-text'>Higher AUC means better separation between CKD and Not CKD. Curves closer to the top-left are better.</span>",
        unsafe_allow_html=True
    )

    st.subheader("Summary (Logistic Regression vs Naïve Bayes)")
    st.markdown("<div class='big-table'>", unsafe_allow_html=True)
    st.dataframe(summary_df, hide_index=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("Best Model Rule")
    st.success(f"Best Model: {best_name} — because it has {best_reason}.")
    st.markdown(
        "<span class='small-text'>Rule: choose higher <b>AUC</b>, and use <b>F1-score</b> if AUC is tied.</span>",
        unsafe_allow_html=True
    )

# Tab 6: K-Means
with tab_km:
    st.header("K-Means Clustering (Unsupervised)")

    st.markdown(
        "<span class='small-text'>K-Means groups patients without using the CKD label, to see whether the data naturally forms two groups.</span>",
        unsafe_allow_html=True
    )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_encoded)

    kmeans = KMeans(n_clusters=2, random_state=0, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)

    sil_score = silhouette_score(X_scaled, cluster_labels)

    st.write(f"Silhouette Score: {sil_score:.3f}")
    st.markdown(
        "<span class='small-text'><b>Silhouette:</b> Higher is better. Around 0.2–0.3 usually indicates moderate clustering.</span>",
        unsafe_allow_html=True
    )

    st.subheader("Cluster vs True Label")
    cluster_compare = pd.crosstab(y, cluster_labels)
    st.markdown("<div class='big-table'>", unsafe_allow_html=True)
    st.dataframe(cluster_compare, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.subheader("K-Means Clusters (PCA 2D Projection)")
    pca_vis = PCA(n_components=2)
    X_pca = pca_vis.fit_transform(X_scaled)

    fig_km, ax = plt.subplots(figsize=(3.2, 2.6))
    scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap="viridis", s=22, alpha=0.85)
    cbar = fig_km.colorbar(scatter, ax=ax)
    cbar.ax.tick_params(labelsize=8)
    cbar.set_label("Cluster", fontsize=9)
    ax.set_xlabel("PCA 1", fontsize=9)
    ax.set_ylabel("PCA 2", fontsize=9)
    ax.set_title("K-Means Clusters (PCA 2D Projection)", fontsize=10)
    ax.tick_params(axis="both", labelsize=9)
    fig_km.tight_layout(pad=0.4)
    st.pyplot(fig_km, use_container_width=False)

# Tab 7: Decision Boundary
with tab_db:
    st.header("Decision Boundary (PCA) - Logistic Regression")
    st.pyplot(fig_boundary, use_container_width=False)

    st.markdown(
        "<span class='small-text'>This is a simplified 2D view (via PCA) of how Logistic Regression separates CKD vs Not CKD.</span>",
        unsafe_allow_html=True
    )
