# Proyek Ujian Akhir Semester (UAS) - Data Mining (SIF304)

![Streamlit Web App](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn)

---

## 📌 Identitas Mahasiswa & Informasi Akademik
* **NAMA:** Rizki Ardian
* **NIM:** 22146041
* **Mata Kuliah:** Data Mining (SIF304)
* **Tahun Ajaran:** Genap 2025/2026
* **Dosen Pengampu:** Teuku Rizky Noviandy, S.Kom., M.Kom.
* **Tema Proyek:** Implementasi Supervised dan Unsupervised Learning

---

## 📖 Penjelasan Proyek

Aplikasi web ini dibangun menggunakan **Streamlit** untuk mengintegrasikan dua model data mining utama:

### 1. Model Klasifikasi Diabetes (Supervised Learning)
* **Tujuan:** Memprediksi status kesehatan pasien (Positif Diabetes vs Normal) berdasarkan 8 fitur rekam medis pasien (*Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age*).
* **Dataset:** Pima Indians Diabetes Database (768 data pasien).
* **Algoritma yang Digunakan:**
  1. **K-Nearest Neighbor (KNN)**
  2. **Naïve Bayesian (GaussianNB)**
  3. **Decision Tree Classifier**
* **Fitur Aplikasi:**
  * Tabel perbandingan metrik evaluasi (**Akurasi**, **Precision**, **Recall**, **F1-Score**).
  * Visualisasi **Confusion Matrix** interaktif untuk ketiga model.
  * Form input data pasien interaktif untuk menguji prediksi *real-time*.

### 2. Model Clustering Gerai Kopi & Deteksi Zona Sepi (Unsupervised Learning)
* **Tujuan:** Mengelompokkan 5.000 lokasi gerai kopi berbasis spasial dan lingkungan untuk mengidentifikasi **Zona Sepi (Potensi Rendah)** vs **Zona Ramai (Potensi Tinggi)** sebagai dasar pengambilan keputusan pembukaan gerai baru.
* **Dataset:** Dataset Spasial Gerai Kopi (5.000 lokasi dengan variabel $x, y$, kepadatan penduduk, traffic flow, jumlah kompetitor, dan status komersial).
* **Algoritma yang Digunakan:** **K-Means Clustering**.
* **Fitur Aplikasi:**
  * Interactive Scatter Plot persebaran klaster berbasis koordinat spasial ($x, y$).
  * Pilihan slider jumlah klaster $K$ dinamis ($K=2$ hingga $K=6$).
  * Form analisis potensi lokasi gerai kopi baru.

---

## 🔗 Link Aplikasi & Repositori

* **Link Streamlit Cloud:** [https://uas-datamining-rizkiardian-22146041.streamlit.app](https://uas-datamining-rizkiardian-22146041.streamlit.app)
* **Link Repositori GitHub:** [https://github.com/rizkiardian/uas-datamining-22146041](https://github.com/rizkiardian/uas-datamining-22146041)

---

## 🚀 Instruksi Menjalankan Aplikasi Secara Lokal

Follow langkah-langkah di bawah ini untuk menjalankan aplikasi secara lokal di komputer Anda:

### 1. Clone Repositori
```bash
git clone https://github.com/rizkiardian/uas-datamining-22146041.git
cd uas-datamining-22146041
```

### 2. Buat & Aktifkan Virtual Environment (Opsional tapi Direkomendasikan)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / MacOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependensi
```bash
pip install -r requirements.txt
```

### 4. Jalankan Aplikasi Streamlit
```bash
streamlit run app.py
```
Aplikasi otomatis terbuka di browser pada alamat `http://localhost:8501`.

---

## 📁 Struktur Direktori Proyek

```text
uas_data_mining/
│
├── data/
│   ├── diabetes.csv         # Dataset Pima Indians Diabetes
│   └── gerai_kopi.csv       # Dataset Spasial Gerai Kopi (5000 sampel)
│
├── app.py                   # Aplikasi Web Utama Streamlit
├── utils.py                 # Helper module: Preprocessing, Training, Evaluasi Model
├── requirements.txt         # Daftar Library/Dependensi Python
├── README.md                # Dokumentasi Repositori GitHub
└── Laporan_UAS_Data_Mining.pdf # Laporan Formal UAS Data Mining
```

---

## 📊 Hasil Ringkas Evaluasi Model Klasifikasi

| Algoritma | Akurasi | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **KNN (k=5)** | **73.38%** | **63.83%** | **55.56%** | **59.41%** |
| **Naïve Bayesian** | **71.43%** | **59.62%** | **57.41%** | **58.49%** |
| **Decision Tree** | **74.68%** | **64.71%** | **61.11%** | **62.86%** |

*Catatan: Model Decision Tree memperoleh performa F1-Score dan Akurasi tertinggi pada dataset Diabetes ini.*
