import os
import pandas as pd
import numpy as np
from utils import train_diabetes_models, train_coffee_clustering

# Path Tujuan
PDF_DIR = r"C:\Users\mansur\.gemini\antigravity\scratch\uas_data_mining"
PDF_PATH = os.path.join(PDF_DIR, "Laporan_UAS_Data_Mining.pdf")
HTML_PATH = os.path.join(PDF_DIR, "Laporan_UAS_Data_Mining.html")

# Train & dapatkan metrik asli
results, scaler, X_test, y_test = train_diabetes_models()
df_clustered, kmeans_model, c_scaler, zone_map, c_profile = train_coffee_clustering(3)

# Data Metrik
m_knn = results['KNN']['metrics']
m_nb = results['Naïve Bayesian']['metrics']
m_dt = results['Decision Tree']['metrics']

html_content = f"""<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <title>Laporan UAS Data Mining - Rizki Ardian (22146041)</title>
    <style>
        @page {{
            size: A4;
            margin: 20mm 15mm 20mm 15mm;
        }}
        body {{
            font-family: 'Segoe UI', Helvetica, Arial, sans-serif;
            color: #1F2937;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #FFFFFF;
        }}
        .cover {{
            text-align: center;
            padding: 40px 20px;
            border: 3px double #1E3A8A;
            border-radius: 8px;
            margin-bottom: 40px;
            background-color: #F8FAFC;
        }}
        .cover h1 {{
            font-size: 24px;
            color: #1E3A8A;
            margin-bottom: 10px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        .cover h2 {{
            font-size: 16px;
            color: #475569;
            font-weight: normal;
            margin-bottom: 30px;
        }}
        .identity-box {{
            display: inline-block;
            text-align: left;
            background: #FFFFFF;
            padding: 15px 25px;
            border-radius: 6px;
            border: 1px solid #CBD5E1;
            font-size: 14px;
        }}
        .chapter-title {{
            background-color: #1E3A8A;
            color: #FFFFFF;
            padding: 8px 15px;
            font-size: 16px;
            font-weight: bold;
            border-radius: 4px;
            margin-top: 30px;
            margin-bottom: 15px;
        }}
        .sub-title {{
            font-size: 15px;
            font-weight: bold;
            color: #1E40AF;
            margin-top: 15px;
            margin-bottom: 8px;
            border-bottom: 2px solid #E2E8F0;
            padding-bottom: 4px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
            font-size: 13px;
        }}
        th, td {{
            border: 1px solid #CBD5E1;
            padding: 8px 12px;
            text-align: left;
        }}
        th {{
            background-color: #0F172A;
            color: #FFFFFF;
            font-weight: 600;
        }}
        tr:nth-child(even) {{
            background-color: #F8FAFC;
        }}
        .highlight-box {{
            background-color: #EFF6FF;
            border-left: 4px solid #3B82F6;
            padding: 12px 15px;
            margin: 15px 0;
            border-radius: 0 4px 4px 0;
            font-size: 13.5px;
        }}
        .badge {{
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: bold;
            font-size: 11px;
            color: white;
        }}
        .badge-sepi {{ background-color: #EF4444; }}
        .badge-sedang {{ background-color: #F59E0B; }}
        .badge-ramai {{ background-color: #10B981; }}
        ul, ol {{
            padding-left: 20px;
        }}
        li {{
            margin-bottom: 4px;
            font-size: 13.5px;
        }}
    </style>
</head>
<body>

    <!-- HALAMAN SAMPUL -->
    <div class="cover">
        <h1>LAPORAN PROYEK UJIAN AKHIR SEMESTER (UAS)<br>DATA MINING (SIF304)</h1>
        <h2>Implementasi Supervised & Unsupervised Learning Berbasis Web Streamlit</h2>
        
        <div class="identity-box">
            <strong>Disusun Oleh:</strong><br>
            • <strong>Nama:</strong> Rizki Ardian<br>
            • <strong>NIM:</strong> 22146041<br>
            • <strong>Mata Kuliah:</strong> Data Mining (SIF304)<br>
            • <strong>Tahun Ajaran:</strong> Genap 2025/2026<br>
            • <strong>Dosen Pengampu:</strong> Teuku Rizky Noviandy, S.Kom., M.Kom.<br>
            • <strong>Program Studi:</strong> Sistem Informasi
        </div>
    </div>

    <!-- BAB 1 -->
    <div class="chapter-title">BAB 1: PENDAHULUAN</div>
    <p>Data Mining merupakan proses ekstraksi pola tersembunyi dari sekumpulan data berukuran besar untuk mendukung pengambilan keputusan berorientasi data. Laporan ini mendokumentasikan hasil pembangunan dua model berbasis Data Mining:</p>
    <ol>
        <li><strong>Supervised Learning (Klasifikasi Diabetes):</strong> Membangun dan membandingkan performa model <em>K-Nearest Neighbor (KNN)</em>, <em>Naïve Bayes</em>, dan <em>Decision Tree</em> untuk memprediksi risiko penyakit diabetes pada pasien berdasarkan data medis.</li>
        <li><strong>Unsupervised Learning (Clustering Gerai Kopi):</strong> Mengimplementasikan algoritma <em>K-Means Clustering</em> pada 5.000 data lokasi gerai kopi untuk mengelompokkan karakteristik lingkungan spasial dan mendeteksi <strong>Zona Sepi (Potensi Rendah)</strong> vs <strong>Zona Ramai (Potensi Tinggi)</strong>.</li>
    </ol>

    <!-- BAB 2 -->
    <div class="chapter-title">BAB 2: METODOLOGI DAN LANDASAN TEORI</div>
    <div class="sub-title">2.1 Supervised Learning (Klasifikasi)</div>
    <ul>
        <li><strong>K-Nearest Neighbor (KNN):</strong> Klasifikasi non-parametrik yang mengelompokkan data berdasarkan $k$ tetangga terdekat dengan jarak Euclidean.</li>
        <li><strong>Naïve Bayes:</strong> Algoritma berbasis teorema probabilitas Bayes dengan asumsi independensi antar fitur.</li>
        <li><strong>Decision Tree:</strong> Algoritma pohon keputusan berbasis pemilihan pembagian fitur terbaik menggunakan entropi dan <em>Information Gain</em>.</li>
    </ul>

    <div class="sub-title">2.2 Metrik Evaluasi Model</div>
    <p>Evaluasi klasifikasi diukur menggunakan empat metrik utama:</p>
    <ul>
        <li><strong>Akurasi (Accuracy):</strong> Rasio prediksi benar terhadap total data uji.</li>
        <li><strong>Precision:</strong> Tingkat ketepatan antara hasil prediksi positif dengan sampel yang benar-benar positif.</li>
        <li><strong>Recall:</strong> Rasio sampel positif asli yang berhasil teridentifikasi oleh model.</li>
        <li><strong>F1-Score:</strong> Rata-rata harmonik antara Precision dan Recall.</li>
    </ul>

    <div class="sub-title">2.3 Unsupervised Learning (K-Means Clustering)</div>
    <p>K-Means membagi $N$ objek ke dalam $K$ klaster dengan meminimalkan kuadrat jarak Euclidean antara objek dan pusat klaster (centroid). Fitur yang digunakan meliputi koordinat spasial ($x, y$), kepadatan penduduk, traffic flow, jumlah kompetitor, dan status komersial.</p>

    <!-- BAB 3 -->
    <div class="chapter-title">BAB 3: HASIL DAN PEMBAHASAN</div>
    <div class="sub-title">3.1 Hasil Evaluasi Model Klasifikasi Diabetes</div>
    <p>Pengujian dilakukan pada 20% data uji (154 data pasien) dari dataset Pima Indians Diabetes Database. Berikut adalah hasil evaluasinya:</p>

    <table>
        <thead>
            <tr>
                <th>Algoritma Klasifikasi</th>
                <th>Akurasi</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>K-Nearest Neighbor (KNN, k=5)</strong></td>
                <td>{m_knn['Akurasi']*100:.2f}%</td>
                <td>{m_knn['Precision']*100:.2f}%</td>
                <td>{m_knn['Recall']*100:.2f}%</td>
                <td>{m_knn['F1-Score']*100:.2f}%</td>
            </tr>
            <tr>
                <td><strong>Naïve Bayesian (GaussianNB)</strong></td>
                <td>{m_nb['Akurasi']*100:.2f}%</td>
                <td>{m_nb['Precision']*100:.2f}%</td>
                <td>{m_nb['Recall']*100:.2f}%</td>
                <td>{m_nb['F1-Score']*100:.2f}%</td>
            </tr>
            <tr style="background-color: #EFF6FF; font-weight: bold;">
                <td><strong>Decision Tree Classifier</strong></td>
                <td>{m_dt['Akurasi']*100:.2f}%</td>
                <td>{m_dt['Precision']*100:.2f}%</td>
                <td>{m_dt['Recall']*100:.2f}%</td>
                <td>{m_dt['F1-Score']*100:.2f}%</td>
            </tr>
        </tbody>
    </table>

    <div class="highlight-box">
        <strong>Analisis Performa Klasifikasi:</strong><br>
        Berdasarkan pengujian, model <strong>Decision Tree</strong> memperoleh skor Akurasi ({m_dt['Akurasi']*100:.2f}%) dan F1-Score ({m_dt['F1-Score']*100:.2f}%) tertinggi dibanding KNN dan Naïve Bayes. Model ini sangat baik dalam menangkap struktur keputusan non-linear pada parameter rekam medis pasien.
    </div>

    <div class="sub-title">3.2 Hasil Clustering Gerai Kopi & Profil Zona Sepi</div>
    <p>Clustering $K=3$ pada 5.000 data gerai kopi menghasilkan profil rata-rata kelompok sebagai berikut:</p>

    <table>
        <thead>
            <tr>
                <th>Klaster</th>
                <th>Rata-rata Kepadatan Penduduk</th>
                <th>Rata-rata Traffic Flow</th>
                <th>Rata-rata Kompetitor</th>
                <th>Status Kategori Zona</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td><strong>Klaster 0</strong></td>
                <td>{c_profile.loc[0, 'population_density']:.2f}</td>
                <td>{c_profile.loc[0, 'traffic_flow']:.2f}</td>
                <td>{c_profile.loc[0, 'competitor_count']:.2f}</td>
                <td><span class="badge badge-sedang">{zone_map.get(0, 'Zona Sedang')}</span></td>
            </tr>
            <tr>
                <td><strong>Klaster 1</strong></td>
                <td>{c_profile.loc[1, 'population_density']:.2f}</td>
                <td>{c_profile.loc[1, 'traffic_flow']:.2f}</td>
                <td>{c_profile.loc[1, 'competitor_count']:.2f}</td>
                <td><span class="badge badge-ramai">{zone_map.get(1, 'Zona Ramai')}</span></td>
            </tr>
            <tr>
                <td><strong>Klaster 2</strong></td>
                <td>{c_profile.loc[2, 'population_density']:.2f}</td>
                <td>{c_profile.loc[2, 'traffic_flow']:.2f}</td>
                <td>{c_profile.loc[2, 'competitor_count']:.2f}</td>
                <td><span class="badge badge-sepi">{zone_map.get(2, 'Zona Sepi')}</span></td>
            </tr>
        </tbody>
    </table>

    <div class="highlight-box">
        <strong>Analisis Deteksi Zona Sepi:</strong><br>
        Klaster yang ditandai sebagai <strong>Zona Sepi (Potensi Rendah)</strong> ditandai oleh rata-rata kepadatan penduduk dan arus lalu lintas (*traffic flow*) yang sangat rendah. Penentuan ini membantu pemilik bisnis menghindari lokasi berisiko tinggi saat merencanakan pembukaan gerai kopi baru.
    </div>

    <!-- BAB 4 -->
    <div class="chapter-title">BAB 4: IMPLEMENTASI DAN DEPLOYMENT WEB STREAMLIT</div>
    <p>Seluruh model telah diintegrasikan ke dalam aplikasi web berbasis <strong>Streamlit</strong> dengan fitur utama:</p>
    <ul>
        <li><strong>Sidebar Navigation:</strong> Navigasi interaktif antar Halaman Beranda, Klasifikasi Diabetes, dan Clustering Gerai Kopi.</li>
        <li><strong>Interactive Form Pasien:</strong> Input masukan parameter fisik & klinis pasien untuk prediksi risiko diabetes secara <em>real-time</em>.</li>
        <li><strong>Interactive Form Lokasi Kopi:</strong> Input koordinat spasial ($x, y$) dan indikator lingkungan untuk memprediksi klaster lokasi baru.</li>
        <li><strong>Visualisasi Data:</strong> Grafik bar perbandingan metrik evaluasi, Confusion Matrix, dan Scatter Plot spasial interaktif.</li>
    </ul>

    <!-- BAB 5 -->
    <div class="chapter-title">BAB 5: KESIMPULAN</div>
    <p>1. Proyek ini berhasil membangun dua model data mining (*supervised* dan *unsupervised*) dalam satu aplikasi web berbasis Streamlit.<br>
       2. Pada kasus Klasifikasi Diabetes, model <strong>Decision Tree</strong> terbukti memberikan kinerja terbaik dengan tingkat akurasi {m_dt['Akurasi']*100:.2f}%.<br>
       3. Pada kasus Clustering Gerai Kopi, metode <strong>K-Means ($K=3$)</strong> mampu secara efektif mengelompokkan area potensial dan mengidentifikasi **Zona Sepi** berdasarkan indikator spasial dan demografis.</p>

</body>
</html>
"""

# Tulis file HTML
with open(HTML_PATH, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"File HTML berhasil dibuat di: {HTML_PATH}")
