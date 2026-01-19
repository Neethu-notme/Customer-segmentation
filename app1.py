import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

# -------------------------------
# Streamlit Page Config
# -------------------------------
st.set_page_config(page_title="Customer Segmentation using KMeans", layout="wide")

st.title("📊 Customer Segmentation using KMeans")
st.write("Unsupervised clustering on Marketing Campaign data")

# -------------------------------
# Upload Dataset
# -------------------------------
uploaded_file = st.file_uploader("Upload Marketing Campaign Dataset (.csv)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("🔍 Dataset Preview")
    st.dataframe(df.head())

    # -------------------------------
    # Select numeric columns & drop Response
    # -------------------------------
    num_cols = df.select_dtypes(include=['int64', 'float64']) \
                 .drop(columns=['Response'], errors='ignore')

    # -------------------------------
    # Scaling
    # -------------------------------
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(num_cols)

    # -------------------------------
    # PCA (90% Variance)
    # -------------------------------
    pca = PCA(n_components=0.90)
    pca_data = pca.fit_transform(scaled_data)

    st.write(f"🔹 PCA reduced dimensions to **{pca.n_components_} components**")
    st.write(f"🔹 Total variance explained: **{round(pca.explained_variance_ratio_.sum(), 2)}**")

    # -------------------------------
    # Choose Number of Clusters
    # -------------------------------
    k = st.slider("Select Number of Clusters (K)", min_value=2, max_value=10, value=4)

    # -------------------------------
    # KMeans Model
    # -------------------------------
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(pca_data)

    df['Cluster'] = clusters

    # -------------------------------
    # Cluster Visualization (2D PCA)
    # -------------------------------
    st.subheader("📈 KMeans Clustering Visualization")

    fig, ax = plt.subplots(figsize=(7,6))
    scatter = ax.scatter(
        pca_data[:, 0],
        pca_data[:, 1],
        c=clusters,
        alpha=0.6
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Customer Segments (PCA + KMeans)")
    plt.colorbar(scatter, ax=ax, label="Cluster")

    st.pyplot(fig)

    # -------------------------------
    # Cluster Summary
    # -------------------------------
    st.subheader("📋 Cluster Summary")
    st.write(df.groupby("Cluster").mean())

    # -------------------------------
    # Download Clustered Data
    # -------------------------------
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        "⬇️ Download Clustered Dataset",
        csv,
        "kmeans_clustered_data.csv",
        "text/csv"
    )
