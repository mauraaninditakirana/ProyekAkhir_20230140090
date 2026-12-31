# Prediksi Kadar PM2.5 Harian dari Data Stasiun Pemantau Udara US EPA dengan Apache Spark

Proyek Akhir Analisis Big Data — Maura Anindita Kirana (20230140090),
Program Studi Teknologi Informasi, Universitas Muhammadiyah Yogyakarta.

## Deskripsi
Pipeline big data end-to-end (batch) untuk memperkirakan kadar PM2.5 harian di setiap
stasiun pemantau udara US EPA tahun 2025: unduh data → simpan di HDFS → preprocessing
dengan PySpark → pembuatan fitur → pemodelan dengan Spark MLlib → ekspor CSV untuk
dashboard Tableau.

Model memperkirakan PM2.5 suatu stasiun pada hari tertentu dari:
- **riwayat stasiun itu sendiri** (PM2.5 1–3 hari sebelumnya, rata-rata 7 dan 30 hari), dan
- **pengukuran stasiun-stasiun tetangga** pada hari yang sama dan sehari sebelumnya
  (5 stasiun terdekat dalam radius 150 km, dirata-rata dengan bobot jarak).

Nilai stasiun yang diperkirakan tidak pernah dipakai sebagai fitur.

**Masalah, solusi, dan bukti**
- **Masalah:** stasiun sering tidak memiliki data pada hari tertentu (alat rusak atau
  sedang dikalibrasi), sehingga PM2.5 di lokasi itu pada hari tersebut tidak diketahui.
- **Solusi:** memperkirakan nilainya dari riwayat stasiun itu sendiri dan dari stasiun
  tetangga pada hari yang sama, dengan model Random Forest di Spark MLlib.
- **Bukti:** simulasi pada data uji (November–Desember 2025). Nilai stasiun pada hari uji
  disembunyikan dari model, lalu perkiraannya dibandingkan dengan nilai sebenarnya.
- **Peran Random Forest:** dipakai pada tahap pemodelan sebagai penghasil perkiraan.
  Pada preprocessing data tidak diisi atau ditambal, hanya dibersihkan.
- **Batas:** model belum dipakai untuk mengisi hari kosong yang sungguhan, kekosongan
  beberapa hari berturut-turut belum diuji, dan ini perkiraan pada hari yang sama, bukan
  peramalan hari berikutnya.

Perkembangan model:
1. **Model awal** (lokasi + waktu, pembagian acak): R² 0,331, prediksi mendekati rata-rata.
2. **+ fitur riwayat**, pembagian berdasarkan waktu: R² 0,460.
3. **+ fitur stasiun tetangga (model akhir)**: R² 0,821.

## Sumber data
| Keterangan | Isi |
|---|---|
| Dataset | Daily Summary Data, PM2.5 FRM/FEM Mass (88101), tahun 2025 |
| Penyedia | US Environmental Protection Agency (EPA), AirData |
| Tautan unduhan | https://aqs.epa.gov/aqsweb/airdata/daily_88101_2025.zip |
| Halaman sumber | https://aqs.epa.gov/aqsweb/airdata/download_files.html |
| Ukuran | 8,2 MB (zip), 279 MB (CSV), 758.834 baris, 29 kolom |
| Lisensi | Domain publik. Menurut FAQ resmi EPA AirData, data boleh dipakai tanpa meminta izin: https://www.epa.gov/outdoor-air-quality-data/do-i-need-request-permission-use-monitoring-data-and-graphics-airdata |
| Tanggal unduh | 5 November 2026 (unduhan pertama untuk eksplorasi: 22 Oktober 2026) |
| Sitasi | U.S. Environmental Protection Agency, "Air Quality System Data Mart," https://www.epa.gov/outdoor-air-quality-data. Diakses 12 Desember 2026. |

Data mentah tidak disimpan di repositori karena ukurannya besar. Unduh dengan
`code/01_ingest_hdfs.sh` (lihat langkah menjalankan).

## Kebutuhan
- WSL2 Ubuntu (RAM WSL minimal ±8 GB)
- Java 8 (OpenJDK)
- Hadoop 3.4.1 (HDFS, mode pseudo-distributed di `localhost:9000`)
- Apache Spark 3.5.x
- Python 3 dengan virtual environment berisi `pyspark`, `numpy`, `pandas`
- `wget` dan `unzip` (untuk mengunduh dan mengekstrak data)
- Tableau Public (dashboard visualisasi)

```bash
python3 -m venv ~/venv-bigdata
source ~/venv-bigdata/bin/activate
pip install "pyspark==3.5.*" numpy pandas setuptools
```
setuptools wajib dipasang karena pyspark.ml di Python 3.12 membutuhkan distutils.

## Langkah menjalankan
Clone repositori ke folder home (`~/ProyekAkhir_20230140090`), karena skrip ingest
memakai path tersebut.

Setiap membuka terminal baru:
```bash
jps                                  # cek HDFS; jika NameNode tidak ada:
start-dfs.sh
source ~/venv-bigdata/bin/activate   # wajib: pyspark.ml butuh numpy dari venv
cd ~/ProyekAkhir_20230140090
```
Jika `start-dfs.sh` gagal (biasanya karena SSH tidak aktif di WSL), nyalakan secara manual:

```bash
hdfs --daemon start namenode
hdfs --daemon start datanode
```

Urutan pipeline:
```bash
# 1. Unduh data EPA dan simpan ke HDFS (/proyek_akhir/pm25/raw)
bash code/01_ingest_hdfs.sh

# 2. Eksplorasi awal data mentah
spark-submit --driver-memory 4g code/02_eksplorasi.py

# 3. Preprocessing → /proyek_akhir/pm25/clean (Parquet)
spark-submit --driver-memory 4g code/03_preprocessing.py

# 4. Model awal (Random Forest, fitur lokasi + waktu, split acak)
spark-submit --driver-memory 4g code/04_modeling.py

# 5. Fitur riwayat (lag) → /proyek_akhir/pm25/features/pm25_fitur.parquet
spark-submit --driver-memory 4g code/05_fitur_lag.py

# 6. Fitur stasiun tetangga → /proyek_akhir/pm25/features/pm25_fitur_spasial.parquet
spark-submit --driver-memory 4g code/06_fitur_spasial.py

# 7. Model akhir: 5 baseline vs RF, GBT, Regresi Linear (split waktu)
spark-submit --driver-memory 4g code/07_modeling_akhir.py

# 8. Analisis kesalahan per desil
spark-submit code/08_analisis_error.py data/dashboard/pm25_prediksi.csv
spark-submit code/08_analisis_error.py data/dashboard/pm25_prediksi_akhir.csv

# 9. CSV dashboard versi orang awam (kategori kualitas udara EPA)
python3 code/09_dashboard_awam.py
```
`code/cek_fitur_spasial.py` adalah eksplorasi kelayakan fitur stasiun tetangga
(opsional, dijalankan setelah langkah 5).

Catatan: memori Spark harus diberikan lewat `--driver-memory` pada `spark-submit`;
pengaturan `spark.driver.memory` di dalam kode tidak berlaku untuk mode ini.
HDFS harus aktif di `hdfs://localhost:9000`. Jika alamat HDFS berbeda, sesuaikan
variabel `BASE`/`RAW`/`IN` pada skrip. Hasil keluaran tiap langkah tersimpan di `docs/`.

**Visualisasi.** Buka CSV di `data/dashboard/` dengan Tableau Public:
- `pm25_prediksi.csv` — prediksi model awal pada data uji acak.
- `pm25_prediksi_akhir.csv` — prediksi model akhir pada data uji November–Desember,
  berisi kolom prediksi semua model (`pred_rf`, `pred_gbt`, `pred_linear`,
  `pred_rf_lag`) dan baseline (`pred_persistensi`, `pred_tetangga`).
- `perbandingan_model.csv` — metrik tiap model untuk grafik perbandingan.
- `pm25_dashboard_awam.csv` — satu baris per stasiun per hari uji, berisi kategori
  kualitas udara aktual dan prediksi (skala AQI US EPA) serta hasilnya
  (Tepat / Meleset 1 tingkat / Meleset 2 tingkat).
- `pm25_stasiun_awam.csv` — satu baris per stasiun, berisi persentase hari yang
  kategorinya tertebak tepat dan statusnya (Hampir selalu tepat / Sering tepat /
  Sering meleset). Dipakai untuk peta.
- `perbandingan_model_awam.csv` — perbandingan model dengan penilaian Baik / Kurang
  terhadap target R² 0,7, tanpa angka metrik di grafik.

Ketiga file terakhir dibuat oleh code/09_dashboard_awam.py dari pm25_prediksi_akhir.csv dan perbandingan_model.csv, yang keduanya merupakan keluaran langkah 7.

Kolom `selisih` dihitung sebagai `pm25_prediksi - pm25_aktual`
(positif = prediksi terlalu tinggi, negatif = terlalu rendah).

## Struktur folder
```
ProyekAkhir_20230140090/
├── code/
│   ├── 01_ingest_hdfs.sh        unduh data EPA dan unggah ke HDFS
│   ├── 02_eksplorasi.py         eksplorasi data mentah
│   ├── 03_preprocessing.py      pembersihan data
│   ├── 04_modeling.py           model awal (tanpa fitur riwayat/tetangga)
│   ├── 05_fitur_lag.py          fitur riwayat per stasiun dan negara bagian
│   ├── 06_fitur_spasial.py      fitur stasiun tetangga
│   ├── 07_modeling_akhir.py     model akhir dan perbandingan model
│   ├── 08_analisis_error.py     analisis kesalahan per desil
│   ├── 09_dashboard_awam.py     CSV dashboard untuk orang awam
│   └── cek_fitur_spasial.py     eksplorasi kelayakan fitur tetangga
├── data/
│   ├── raw/                     data mentah (tidak di-commit)
│   ├── sample/                  sampel 1.000 baris data bersih
│   └── dashboard/               CSV sumber dashboard Tableau
└── docs/                        log hasil eksplorasi, preprocessing, model, analisis
```

Struktur di HDFS:
```
/proyek_akhir/pm25/
├── raw/        CSV mentah
├── clean/      data bersih (Parquet)
├── features/   pm25_fitur.parquet, pm25_fitur_spasial.parquet
├── model/      rf_pm25 (model awal), pm25_terbaik (model akhir)
└── pred/       pm25_prediksi.parquet (awal), pm25_prediksi_akhir.parquet (akhir)
```

## Hasil model awal (pembagian acak 80:20, seed 42)
| Ukuran | Hasil |
|---|---:|
| Baris data latih | 268.736 |
| Baris data uji | 66.616 |
| RMSE model (µg/m³) | 4,716 |
| MAE model (µg/m³) | 2,828 |
| R² | 0,331 |
| RMSE baseline rata-rata (µg/m³) | 5,764 |

Model awal hanya memakai koordinat, negara bagian, bulan, dan hari dalam tahun,
sehingga prediksinya cenderung mendekati rata-rata: terlalu tinggi pada hari bersih
dan terlalu rendah pada hari dengan PM2.5 tinggi (lihat `docs/analisis_error_awal.txt`).
Pembagian acak juga membuat evaluasi lebih optimistis karena hari-hari berdekatan bisa
muncul di data latih dan uji.

## Hasil model akhir (data uji November–Desember 2025)
Data latih Januari–Oktober (278.054 baris), data uji November–Desember (56.255 baris).

| Model | RMSE | MAE | R² | Bias 10% tertinggi |
|---|---:|---:|---:|---:|
| Baseline rata-rata data latih | 4,922 | 3,653 | −0,001 | −10,662 |
| Baseline persistensi (= kemarin) | 4,072 | 2,840 | 0,315 | −3,797 |
| Baseline rata-rata 7 hari | 4,292 | 3,091 | 0,239 | −6,828 |
| Baseline tetangga hari ini | 2,882 | 1,805 | 0,657 | −2,434 |
| Baseline kemarin + perubahan tetangga | 2,575 | 1,616 | 0,726 | −1,028 |
| Random Forest (fitur riwayat saja) | 3,615 | 2,557 | 0,460 | −5,477 |
| Regresi Linear (riwayat + tetangga) | 2,206 | 1,389 | 0,799 | −2,259 |
| Gradient Boosted Trees (riwayat + tetangga) | 2,278 | 1,276 | 0,786 | −1,676 |
| **Random Forest (riwayat + tetangga)** | **2,080** | **1,280** | **0,821** | **−1,917** |

Satuan RMSE, MAE, dan bias: µg/m³. Rincian per desil ada di
`docs/analisis_error_akhir.txt`.

**Mengapa garis aktual dan prediksi pada dashboard tampak hampir sama?** Garis tren harian
adalah rata-rata seluruh stasiun per hari (61 hari, 1.025 stasiun), sehingga kesalahan yang
terlalu tinggi dan terlalu rendah saling meniadakan (korelasi 0,998). Pada tingkat stasiun
per hari hasilnya tidak sempurna: R² 0,821, median selisih 0,82 µg/m³, 57,7% baris dengan
selisih di bawah 1 µg/m³, dan selisih terbesar 65,5 µg/m³. Tidak ada kebocoran data: data
uji dipisah menurut waktu, nilai stasiun pada hari yang diperkirakan tidak dipakai sebagai
fitur, dan AQI tidak dipakai.

**Dashboard Tableau Public:** <https://public.tableau.com/app/profile/maura.anindita.kirana/viz/DashboardPM2_5-20230140090/Dashboard1#1>
