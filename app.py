# ==========================================
# NeuroCluster – FINAL INTERACTIVE WEB APP
# ==========================================

import os, time, tempfile
import numpy as np
import pandas as pd
import nibabel as nib
import streamlit as st
import matplotlib.pyplot as plt

from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist

from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4

# ------------------------------------------
# PAGE CONFIG
# ------------------------------------------

st.set_page_config(page_title="NeuroCluster", layout="wide")

# ------------------------------------------
# DARK MODE TOGGLE + CSS
# ------------------------------------------

dark_mode = st.sidebar.toggle("🌙 Dark Mode")

bg = "#0e1117" if dark_mode else "#f5f7fb"
fg = "#ffffff" if dark_mode else "#0f4c5c"
card = "#1c1f26" if dark_mode else "#ffffff"

st.markdown(f"""
<style>
.main {{ background-color: {bg}; color: {fg}; }}
.metric {{
background-color: {card};
padding:20px;border-radius:12px;
box-shadow:0 4px 10px rgba(0,0,0,0.2);
text-align:center;
}}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------
# SIDEBAR – MULTI PAGE
# ------------------------------------------

st.sidebar.title("🧠 NeuroCluster")
page = st.sidebar.radio("Navigate", ["Dashboard", "MRI Viewer", "Report"])

use_demo = st.sidebar.checkbox("Use Example Data", value=True)

# ------------------------------------------
# FEATURE FUNCTIONS
# ------------------------------------------

def extract_features(volume):
    vox = volume[volume > 0]
    mean, std = np.mean(vox), np.std(vox)

    mid = volume[:, :, volume.shape[2]//2]
    mid = ((mid - mid.min()) / (mid.max() + 1e-8) * 255).astype(np.uint8)

    glcm = graycomatrix(mid, [1], [0], 256, symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0,0]
    energy = graycoprops(glcm, 'energy')[0,0]

    gray = np.sum((volume > 40) & (volume <= 120))
    white = np.sum(volume > 120)
    total = np.sum(volume > 0)

    return [mean, std, contrast, energy, gray/total, white/total]

columns = [
    "Mean Intensity ℹ️",
    "Std Deviation ℹ️",
    "Texture Contrast ℹ️",
    "Texture Energy ℹ️",
    "Gray Matter Ratio ℹ️",
    "White Matter Ratio ℹ️"
]

# ------------------------------------------
# LOAD DATA (UPLOAD / DEMO)
# ------------------------------------------

temp_dir = tempfile.mkdtemp()

if use_demo:
    if not os.path.exists("example_data"):
        st.error("Example data folder missing")
        st.stop()
    for f in os.listdir("example_data"):
        with open(os.path.join("example_data", f), "rb") as src:
            with open(os.path.join(temp_dir, f), "wb") as dst:
                dst.write(src.read())
else:
    uploads = st.file_uploader("Upload MRI (.img + .hdr)", type=["img","hdr"], accept_multiple_files=True)
    if not uploads:
        st.stop()
    for f in uploads:
        with open(os.path.join(temp_dir, f.name), "wb") as out:
            out.write(f.getbuffer())

img_files = [f for f in os.listdir(temp_dir) if f.endswith(".img")]
hdr_files = [f for f in os.listdir(temp_dir) if f.endswith(".hdr")]

valid = [f for f in img_files if f.replace(".img",".hdr") in hdr_files]
if len(valid) < 2:
    st.error("Need at least 2 valid MRI pairs")
    st.stop()

# ------------------------------------------
# ANIMATED LOADING
# ------------------------------------------

with st.spinner("🔄 Processing MRI scans..."):
    time.sleep(0.5)

features, names, volumes = [], [], []
progress = st.progress(0)

for i,f in enumerate(valid):
    vol = nib.load(os.path.join(temp_dir,f)).get_fdata()
    if vol.ndim == 4:
        vol = vol[:,:,:,0]

    features.append(extract_features(vol))
    names.append(f)
    volumes.append(vol)

    progress.progress(int((i+1)/len(valid)*100))
    time.sleep(0.1)

df = pd.DataFrame(features, columns=columns)
df["MRI"] = names

# ------------------------------------------
# CLUSTERING
# ------------------------------------------

X = StandardScaler().fit_transform(df[columns])
k = min(3, len(df))
labels = KMeans(n_clusters=k, random_state=42).fit_predict(X)
df["Cluster"] = labels

dist = cdist(X, KMeans(n_clusters=k).fit(X).cluster_centers_)
df["Anomaly"] = np.min(dist, axis=1)
df["Anomaly"] = (df["Anomaly"] - df["Anomaly"].min()) / (df["Anomaly"].max()+1e-8)

risk_map = {c:["Low Risk","Medium Risk","High Risk"][i] for i,c in enumerate(sorted(df.groupby("Cluster")["Texture Contrast ℹ️"].mean().index))}
df["Risk"] = df["Cluster"].map(risk_map)

# ------------------------------------------
# PAGE 1 – DASHBOARD
# ------------------------------------------

if page == "Dashboard":
    st.title("📊 Dashboard")

    sel = st.selectbox("Select MRI", df["MRI"])
    idx = df[df["MRI"]==sel].index[0]

    c1,c2,c3 = st.columns(3)
    c1.markdown(f"<div class='metric'><h3>Risk</h3><h2>{df.loc[idx,'Risk']}</h2></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric'><h3>Anomaly</h3><h2>{df.loc[idx,'Anomaly']:.2f}</h2></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric'><h3>Cluster</h3><h2>{df.loc[idx,'Cluster']}</h2></div>", unsafe_allow_html=True)

    if st.button("🧠 Explain this result"):
        st.info(
            f"This MRI belongs to **Cluster {df.loc[idx,'Cluster']}**, "
            f"characterized by similar texture and tissue patterns. "
            f"The **{df.loc[idx,'Risk']}** label is based on cluster-level contrast, "
            f"and the anomaly score shows how unusual this brain pattern is compared to others."
        )

    st.dataframe(df)

# ------------------------------------------
# PAGE 2 – MRI VIEWER
# ------------------------------------------

if page == "MRI Viewer":
    st.title("🧠 MRI Viewer")
    sel = st.selectbox("Select MRI", df["MRI"])
    vol = volumes[df[df["MRI"]==sel].index[0]]
    s = st.slider("Slice",0,vol.shape[2]-1,vol.shape[2]//2)

    fig,ax = plt.subplots()
    ax.imshow(vol[:,:,s], cmap="gray")
    ax.axis("off")
    st.pyplot(fig)

# ------------------------------------------
# PAGE 3 – REPORT
# ------------------------------------------

if page == "Report":
    st.title("📄 Reports")

    st.download_button(
        "⬇️ Download CSV",
        df.to_csv(index=False).encode(),
        "neurocluster_results.csv",
        "text/csv"
    )

    def make_pdf():
        doc = SimpleDocTemplate("report.pdf", pagesize=A4)
        styles = getSampleStyleSheet()
        elements = [Paragraph("NeuroCluster MRI Report", styles["Title"]), Spacer(1,12)]
        elements.append(Table([df.columns.tolist()] + df.values.tolist()))
        doc.build(elements)
        return "report.pdf"

    if st.button("📄 Generate PDF"):
        pdf = make_pdf()
        with open(pdf,"rb") as f:
            st.download_button("⬇️ Download PDF", f, "neurocluster_report.pdf")
