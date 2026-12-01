# Seoul Bike Sharing Demand — Exploratory Data Analysis

![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.2+-150458?logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-PCA-F7931E?logo=scikit-learn&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-UCI%20ML%20Repository-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

Analisis data eksploratif (*Exploratory Data Analysis*) dan visualisasi komprehensif terhadap pola permintaan penyewaan sepeda publik per jam di Seoul (*Seoul Bike Sharing Demand*) selama satu tahun penuh (1 Desember 2017 – 30 November 2018, 8.760 pengamatan per jam).

Proyek ini memetakan faktor waktu, kondisi cuaca, multikolinearitas fitur, struktur laten melalui **Principal Component Analysis (PCA)**, serta segmentasi hari menggunakan **Hierarchical Clustering (Ward linkage)** untuk menghasilkan *insight* operasional dan rekomendasi fitur bagi pemodelan prediksi permintaan.

---

## Ringkasan Temuan Utama

1. **Kualitas Data & Anomali Sensor**
   - Dataset mentah terdiri dari **8.760 baris × 14 kolom** tanpa *missing values* maupun duplikat.
   - Ditemukan **295 jam non-operasional** (`functioning_day = 'No'`, 3,37% data) di mana jumlah sewa selalu bernilai 0, serta **17 baris kesalahan sensor** kelembapan 0%.
   - Setelah mengeluarkan jam non-operasional dan mengimputasi kelembapan 0% dengan interpolasi linear, tersisa **8.465 jam operasional yang valid**.

2. **Pola Temporal (Komuter vs. Rekreasi)**
   - **Jam** merupakan penentu permintaan terkuat ($\eta^2 \approx 0{,}31$), dengan dua puncak utama harian pada pukul **08.00** (±1.050 sepeda/jam) dan **18.00** (±1.554 sepeda/jam), serta titik terendah pada pukul **04.00** (±137 sepeda/jam).
   - Pada **hari kerja**, permintaan pukul 08.00 mencapai rata-rata **±1.306 sepeda/jam** (pola komuter), sedangkan pada **akhir pekan** hanya **±421 sepeda/jam** dengan kurva siang yang lebih landai (pola rekreasi).

3. **Pengaruh Suhu & Efek Non-Linear Cuaca**
   - **Suhu udara** memiliki korelasi tertinggi dengan permintaan ($r = 0{,}563$, Spearman $\rho = 0{,}612$). Rata-rata permintaan musim panas (±1.034 sepeda/jam) jauh melampaui musim dingin (±226 sepeda/jam), dengan tren kenaikan yang melandai di atas 25–30 °C.
   - Meskipun **hujan** hanya terjadi pada sekitar 6% jam operasional, rata-rata permintaan turun drastis hingga **±78%** (dari ±766 menjadi ±167 sepeda/jam; $\rho = -0{,}306$).

4. **Reduksi Dimensi (PCA) & Segmentasi Cuaca Harian**
   - Ditemukan multikolinearitas kuat antara suhu udara dan suhu titik embun ($r = 0{,}91$) serta kelembapan dengan jarak pandang ($r = -0{,}55$).
   - **PC1 & PC2** menjelaskan **54,82%** total varians variabel cuaca (dibutuhkan 5 komponen untuk mencapai ≥ 80% varians), sehingga variabel hujan, salju, angin, dan jarak pandang tetap membawa informasi unik.
   - **Hierarchical Clustering** terhadap 353 hari menghasilkan 4 tipe cuaca harian (**K1–K4**) yang memisahkan rata-rata permintaan dari **±222** (K1, bersalju) hingga **±1.123 sepeda/jam** (K4, panas dan terik) secara lebih tajam dibandingkan pembagian musim kalender.

---

## Pratinjau Visualisasi

### 1. Pola Permintaan Per Jam & Tren Bulanan
![Pola Permintaan Per Jam dan Bulanan](assets/hourly_monthly_demand.png)

### 2. Korelasi Antar Variabel Numerik
![Correlation Heatmap](assets/correlation_heatmap.png)

### 3. Heatmap Interaksi (Jam × Musim & Jam × Hari)
![Heatmap Interaksi Jam, Musim, dan Hari](assets/interaction_heatmaps.png)

### 4. PCA Biplot (PC1 vs. PC2)
![PCA Biplot](assets/pca_biplot.png)

---

## Alur Analisis di Notebook

Seluruh analisis lengkap, kode yang dapat direproduksi, serta interpretasi tiap grafik tersedia di [`seoul_bike_sharing_eda.ipynb`](seoul_bike_sharing_eda.ipynb):

| Bagian | Topik | Fokus Utama |
|---|---|---|
| **1–2** | Pendahuluan & Deskripsi Dataset | Konteks bisnis, kamus data (14 kolom), dan pertanyaan analisis |
| **3** | Data Profiling & Validasi | Statistik deskriptif, cek *missing values*, duplikat, dan anomali nilai ekstrem |
| **4** | Data Cleaning & Feature Engineering | Konversi `date`, fitur turunan (`month`, `day_of_week`, `is_weekend`, `time_of_day`, `rain_status`), perbaikan sensor kelembapan 0%, dan penyaringan jam operasional |
| **5** | Univariate Visualization | Distribusi 10 variabel numerik, evaluasi transformasi target ($\sqrt{y}$ vs. $\log(1+y)$), dan distribusi kategori |
| **6** | Bivariate Visualization | Scatter plot + garis tren kuantil, boxplot berkelompok, profil hari kerja vs. akhir pekan, dan peringkat $\eta^2$ & korelasi |
| **7** | Multivariate Visualization | Correlation heatmap, pair plot berdasarkan musim, dan heatmap interaksi dua arah |
| **8** | Dimensionality Reduction | Standardisasi, PCA (scree plot, loadings, biplot 2D, visualisasi 3D), serta dendrogram *hierarchical clustering* |
| **9** | Insight & Rekomendasi | 7 *insight* kunci, jawaban atas pertanyaan analisis, dan rekomendasi fitur untuk tahap pemodelan |

---

## Rekomendasi Fitur untuk Pemodelan Lanjutan

- **Fitur Utama:** `hour` (encoding siklik $\sin/\cos$ atau kategorikal) beserta interaksinya dengan `is_weekend`, serta `temperature_c` (menangkap hubungan non-linear).
- **Penanganan Redundansi:** Pilih salah satu antara `temperature_c` dan `dew_point_c` ($r = 0{,}91$) pada model linear.
- **Variabel *Zero-Inflated*:** Pertahankan `rainfall_mm`, `snowfall_cm`, dan `solar_radiation`, serta tambahkan penanda biner (status hujan/salju) karena dampaknya bersifat non-linear.
- **Aturan Bisnis & Evaluasi:** Saring `functioning_day = 'No'` sebelum pemodelan (prediksi = 0), serta gunakan pembagian data berbasis waktu (*time-based split*) karena observasi bersifat *time series*.

---

## Struktur Proyek

```text
├── assets/
│   ├── correlation_heatmap.png
│   ├── hourly_monthly_demand.png
│   ├── interaction_heatmaps.png
│   └── pca_biplot.png
├── seoul_bike_sharing_eda.ipynb   # Notebook utama analisis EDA & visualisasi
├── requirements.txt               # Daftar dependensi Python
├── .gitignore
├── LICENSE
└── README.md
```

---

## Cara Menjalankan

1. **Clone repositori ini**
   ```bash
   git clone https://github.com/<username>/<repo-name>.git
   cd <repo-name>
   ```

2. **Buat virtual environment & instal dependensi**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. **Jalankan notebook**
   ```bash
   jupyter notebook seoul_bike_sharing_eda.ipynb
   ```
   > **Catatan:** Notebook akan mencari berkas `SeoulBikeData.csv` di direktori lokal terlebih dahulu. Jika tidak ditemukan, notebook otomatis mengunduhnya dari salinan repositori dataset atau arsip resmi UCI ML Repository.

---

## Sumber Data & Lisensi

- **Dataset:** *Seoul Bike Sharing Demand* — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/560/seoul+bike+sharing+demand) (DOI: [10.24432/C5F62R](https://doi.org/10.24432/C5F62R)), berlisensi [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Kode & Dokumentasi:** Berlisensi [MIT License](LICENSE).

---

**Penulis:** Roji Ihsan Azmi
