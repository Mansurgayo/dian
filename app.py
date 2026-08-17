import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from utils import (
    load_diabetes_data, train_diabetes_models, predict_diabetes,
    load_coffee_data, train_coffee_clustering, predict_coffee_zone
)

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="UAS Data Mining - Rizki Ardian (22146041)",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS untuk tampilan premium
st.markdown("""
    <style>
        .main-header {
            font-size: 2.2rem;
            font-weight: 700;
            color: #1E3A8A;
            text-align: center;
            margin-bottom: 0.5rem;
        }
        .sub-header {
            font-size: 1.1rem;
            color: #4B5563;
            text-align: center;
            margin-bottom: 2rem;
        }
        .card {
            background-color: #F3F4F6;
            border-radius: 10px;
            padding: 1.5rem;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
            margin-bottom: 1.5rem;
        }
        .metric-value {
            font-size: 1.8rem;
            font-weight: bold;
            color: #2563EB;
        }
        .stButton>button {
            width: 100%;
            background-color: #2563EB;
            color: white;
            font-weight: bold;
            border-radius: 8px;
            padding: 0.6rem;
        }
    </style>
""", unsafe_allow_html=True)

# Sidebar Navigasi
st.sidebar.image("https://img.icons8.com/color/96/000000/data-configuration.png", width=80)
st.sidebar.title("📌 Navigasi Proyek")
menu = st.sidebar.radio(
    "Pilih Menu Halaman:",
    ["🏠 Beranda & Informasi Proyek", "🩺 Klasifikasi Diabetes (Supervised)", "☕ Clustering Gerai Kopi (Unsupervised)"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("👤 Identitas Mahasiswa")
st.sidebar.markdown("**Nama:** Rizki Ardian")
st.sidebar.markdown("**NIM:** 22146041")
st.sidebar.markdown("**Mata Kuliah:** Data Mining (SIF304)")
st.sidebar.markdown("**Dosen:** Teuku Rizky Noviandy, S.Kom., M.Kom.")
st.sidebar.markdown("**T.A:** Genap 2025/2026")


# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if menu == "🏠 Beranda & Informasi Proyek":
    st.markdown("<div class='main-header'>Ujian Akhir Semester (UAS) Data Mining</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-header'>Implementasi Supervised & Unsupervised Learning Berbasis Streamlit Web Application</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📖 Deskripsi Proyek")
        st.write("""
        Aplikasi ini dibangun untuk memenuhi kriteria kelulusan Ujian Akhir Semester (UAS) mata kuliah **Data Mining**. 
        Sistem mengintegrasikan dua pendekatan utama data mining:
        
        1. **Supervised Learning (Klasifikasi Diabetes)**:
           - Memprediksi risiko diabetes berdasarkan 8 fitur klinis pasien.
           - Membandingkan performa 3 algoritma populer: **K-Nearest Neighbor (KNN)**, **Naïve Bayes**, dan **Decision Tree**.
           - Menampilkan metrik evaluasi (Akurasi, Precision, Recall, F1-Score) dan Confusion Matrix.
        
        2. **Unsupervised Learning (Clustering Gerai Kopi & Deteksi Zona Sepi)**:
           - Mengelompokkan 5.000 lokasi gerai kopi berdasarkan koordinat spasial ($x, y$), kepadatan penduduk, traffic flow, jumlah kompetitor, dan status komersial.
           - Menggunakan algoritma **K-Means Clustering**.
           - Mengidentifikasi **Zona Sepi (Potensi Rendah)** vs **Zona Ramai (Potensi Tinggi)** untuk membantu rekomendasi pembukaan gerai kopi baru.
        """)
        
    with col2:
        st.subheader("📋 Informasi Penyusun")
        st.info("""
        **Nama:** Rizki Ardian  
        **NIM:** 22146041  
        **Program Studi:** Sistem Informasi  
        **Mata Kuliah:** Data Mining (SIF304)  
        **Tahun Ajaran:** Genap 2025/2026  
        **Dosen Pengampu:**  
        Teuku Rizky Noviandy, S.Kom., M.Kom.
        """)

    st.markdown("---")
    st.subheader("📊 Statistik Ringkasan Dataset")
    col_a, col_b = st.columns(2)
    
    df_d = load_diabetes_data()
    df_c = load_coffee_data()
    
    with col_a:
        st.metric("Total Sampel Dataset Diabetes", f"{len(df_d)} Pasien", f"{df_d['Outcome'].sum()} Positif Diabetes")
        st.dataframe(df_d.head(4), use_container_width=True)
        
    with col_b:
        st.metric("Total Data Gerai Kopi", f"{len(df_c)} Lokasi", "5 Fitur Lingkungan + Spasial")
        st.dataframe(df_c.head(4), use_container_width=True)


# ==========================================
# HALAMAN 2: KLASIFIKASI DIABETES (SUPERVISED)
# ==========================================
elif menu == "🩺 Klasifikasi Diabetes (Supervised)":
    st.title("🩺 Prediksi Risiko Diabetes Berdasarkan Data Pasien")
    st.markdown("---")
    
    st.markdown("""
    **Deskripsi Proyek Klasifikasi:**
    Halaman ini bertujuan untuk membangun dan membandingkan tiga model klasifikasi (*K-Nearest Neighbors*, *Naïve Bayes*, dan *Decision Tree*) 
    dalam menentukan apakah seorang pasien berisiko mengidap penyakit Diabetes Mellitus berdasarkan data rekam medis.
    """)
    
    # Train Models
    results, scaler, X_test, y_test = train_diabetes_models()
    
    # 1. METRIK EVALUASI
    st.subheader("1. 📊 Tabel Perbandingan Metrik Evaluasi Model")
    
    metrics_data = []
    for name, res in results.items():
        m = res['metrics']
        metrics_data.append({
            'Algoritma': name,
            'Akurasi': f"{m['Akurasi']*100:.2f}%",
            'Precision': f"{m['Precision']*100:.2f}%",
            'Recall': f"{m['Recall']*100:.2f}%",
            'F1-Score': f"{m['F1-Score']*100:.2f}%"
        })
        
    df_metrics = pd.DataFrame(metrics_data)
    st.table(df_metrics)
    
    # Visualiasi Bar Chart Metrik
    df_chart = pd.DataFrame([
        {'Model': name, 'Metrik': k, 'Nilai': v}
        for name, res in results.items()
        for k, v in res['metrics'].items()
    ])
    fig_metrics = px.bar(
        df_chart, x='Model', y='Nilai', color='Metrik', barmode='group',
        text_auto='.2f', title="Perbandingan Metrik Evaluasi (Scale 0-1)"
    )
    st.plotly_chart(fig_metrics, use_container_width=True)
    
    # 2. VISUALISASI CONFUSION MATRIX
    st.subheader("2. 🧩 Visualisasi Confusion Matrix")
    cols_cm = st.columns(3)
    
    for idx, (name, res) in enumerate(results.items()):
        with cols_cm[idx]:
            st.markdown(f"##### Model: {name}")
            cm = res['confusion_matrix']
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                        xticklabels=['Normal', 'Diabetes'], yticklabels=['Normal', 'Diabetes'])
            ax.set_xlabel('Prediksi')
            ax.set_ylabel('Aktual')
            st.pyplot(fig)

    st.markdown("---")
    
    # 3. DEPLOY & INTERACTIVE PREDICTION
    st.subheader("3. 🧪 Form Prediksi Interaktif Pasien")
    st.write("Masukkan fitur kesehatan pasien di bawah ini untuk menguji prediksi secara langsung:")
    
    col_inp1, col_inp2, col_inp3 = st.columns(3)
    
    with col_inp1:
        pregnancies = st.number_input("Jumlah Kehamilan (Pregnancies)", min_value=0, max_value=20, value=1)
        glucose = st.number_input("Kadar Glukosa (Glucose)", min_value=0, max_value=300, value=120)
        blood_pressure = st.number_input("Tekanan Darah (Blood Pressure)", min_value=0, max_value=200, value=70)
        
    with col_inp2:
        skin_thickness = st.number_input("Ketebalan Kulit (Skin Thickness)", min_value=0, max_value=100, value=20)
        insulin = st.number_input("Kadar Insulin", min_value=0, max_value=900, value=80)
        bmi = st.number_input("Indeks Massa Tubuh (BMI)", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
        
    with col_inp3:
        dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5, step=0.01)
        age = st.number_input("Usia (Age)", min_value=1, max_value=120, value=30)
        selected_model = st.selectbox("Pilih Algoritma Klasifikasi:", ['KNN', 'Naïve Bayesian', 'Decision Tree'])
        
    if st.button("🚀 Prediksi Status Pasien"):
        feature_dict = {
            'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': blood_pressure,
            'SkinThickness': skin_thickness, 'Insulin': insulin, 'BMI': bmi,
            'DiabetesPedigreeFunction': dpf, 'Age': age
        }
        pred, prob = predict_diabetes(selected_model, results, scaler, feature_dict)
        
        st.markdown("#### Hasil Prediksi:")
        if pred == 1:
            st.error(f"⚠️ **PASIEN DIPREDIKSI POSITIF DIABETES** (Probabilitas: {prob[1]*100:.2f}%)")
            st.warning("Direkomendasikan untuk melakukan pemeriksaan medis lanjutan dan konsultasi dengan dokter spesialis.")
        else:
            st.success(f"✅ **PASIEN DIPREDIKSI NORMAL / BEBAS DIABETES** (Probabilitas Normal: {prob[0]*100:.2f}%)")
            st.info("Kondisi pasien tergolong stabil. Pertahankan gaya hidup sehat dan pola makan seimbang.")


# ==========================================
# HALAMAN 3: CLUSTERING GERAI KOPI (UNSUPERVISED)
# ==========================================
elif menu == "☕ Clustering Gerai Kopi (Unsupervised)":
    st.title("☕ Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi")
    st.markdown("---")
    
    st.markdown("""
    **Deskripsi Proyek Clustering:**
    Analisis klaster digunakan untuk mengelompokkan 5.000 lokasi gerai kopi berdasarkan koordinat spasial ($x, y$) serta variabel lingkungan 
    (kepadatan penduduk, traffic flow, jumlah kompetitor, dan status komersial). Algoritma **K-Means Clustering** mengidentifikasi zona potensi tinggi (ramai) 
    hingga zona potensi rendah (**Zona Sepi**) untuk strategi ekspansi usaha gerai kopi.
    """)
    
    # Slider Pilihan Jumlah Klaster K
    col_k, col_info = st.columns([1, 2])
    with col_k:
        k_val = st.slider("Pilih Jumlah Klaster (K-Means):", min_value=2, max_value=6, value=3)
        
    df_clustered, kmeans_model, c_scaler, zone_map, c_profile = train_coffee_clustering(n_clusters=k_val)
    
    with col_info:
        st.markdown("**Profil Rata-rata Variabel Lingkungan per Klaster:**")
        st.dataframe(c_profile.style.highlight_min(axis=0, color='#ffcccc').highlight_max(axis=0, color='#ccffcc'))
        
    # 1. VISUALISASI HASIL CLUSTERING
    st.subheader("1. 🗺️ Scatter Plot Persebaran Klaster & Deteksi Zona Sepi")
    
    fig_scatter = px.scatter(
        df_clustered, x='x', y='y', color='Zone_Status',
        hover_data=['population_density', 'traffic_flow', 'competitor_count', 'is_commercial'],
        title=f"Visualisasi Spasial Klaster Gerai Kopi (K={k_val})",
        labels={'x': 'Koordinat X (Longitude/Spasial)', 'y': 'Koordinat Y (Latitude/Spasial)', 'Zone_Status': 'Status Zona'},
        color_discrete_sequence=px.colors.qualitative.Set1
    )
    fig_scatter.update_traces(marker=dict(size=6, opacity=0.7))
    st.plotly_chart(fig_scatter, use_container_width=True)
    
    st.markdown("---")
    
    # 2. DEPLOY & INTERACTIVE LOCATION PREDICTOR
    st.subheader("2. 📍 Form Analisis Lokasi Gerai Kopi Baru")
    st.write("Masukkan estimasi data lokasi baru untuk menganalisis potensi klaster dan status zonanya:")
    
    c_col1, c_col2 = st.columns(2)
    
    with c_col1:
        new_x = st.number_input("Koordinat X (0 - 100):", min_value=0.0, max_value=100.0, value=50.0, step=0.5)
        new_y = st.number_input("Koordinat Y (0 - 100):", min_value=0.0, max_value=100.0, value=50.0, step=0.5)
        new_pop = st.number_input("Kepadatan Penduduk (Population Density):", min_value=0.0, max_value=10000.0, value=3000.0, step=100.0)
        
    with c_col2:
        new_traffic = st.number_input("Arus Lalu Lintas (Traffic Flow):", min_value=0.0, max_value=5000.0, value=1500.0, step=50.0)
        new_comp = st.number_input("Jumlah Kompetitor (Competitor Count):", min_value=0, max_value=20, value=2)
        new_comm = st.selectbox("Status Area Komersial:", [1, 0], format_func=lambda x: "Ya (Area Komersial)" if x==1 else "Tidak (Bukan Komersial)")
        
    if st.button("🔍 Analisis Potensi Lokasi"):
        cluster_pred, zone_pred = predict_coffee_zone(
            kmeans_model, c_scaler, zone_map, new_x, new_y, new_pop, new_traffic, new_comp, new_comm
        )
        
        st.markdown("#### Hasil Analisis Klaster:")
        st.info(f"📌 Lokasi baru tersebut masuk ke dalam **Klaster {cluster_pred}**")
        
        if "Sepi" in zone_pred:
            st.error(f"⚠️ **STATUS ZONA: {zone_pred}**")
            st.warning("Lokasi ini tergolong berisiko sepi karena kepadatan penduduk/traffic yang relatif rendah dibanding jumlah kompetitor. Tidak disarankan untuk pembukaan gerai baru tanpa strategi khusus.")
        elif "Ramai" in zone_pred:
            st.success(f"🌟 **STATUS ZONA: {zone_pred}**")
            st.info("Lokasi ini sangat strategis dengan potensi pasar pelanggan yang tinggi!")
        else:
            st.warning(f"⚖️ **STATUS ZONA: {zone_pred}**")
            st.info("Lokasi ini memiliki potensi sedang.")
