# Prediksi Kadar PM2.5 Harian dari Data Stasiun Pemantau Udara US EPA dengan Apache Spark

Proyek Akhir Analisis Big Data — Maura Anindita Kirana (20230140090),
Program Studi Teknologi Informasi, Universitas Muhammadiyah Yogyakarta.

## Deskripsi
Pipeline big data end-to-end (batch) untuk memprediksi kadar PM2.5 harian per stasiun
pemantau udara US EPA tahun 2025: unduh data → simpan di HDFS → preprocessing dengan
PySpark → pembuatan fitur riwayat (lag) → pemodelan dengan Spark MLlib → ekspor CSV
untuk dashboard Tableau.

Model awal (Random Forest dengan fitur lokasi dan waktu) cenderung menebak dekat
rata-rata. Model akhir menambahkan fitur riwayat pengukuran (PM2.5 hari-hari
sebelumnya per stasiun dan per negara bagian), memakai pembagian data berdasarkan waktu,
dan membandingkan Random Forest dengan Gradient Boosted Trees serta tiga baseline.

## Sumber data
| Keterangan | Isi |
|---|---|
| Dataset | Daily Summary Data, PM2.5 FRM/FEM Mass (88101), tahun 2025 |
| Penyedia | US Environmental Protection Agency (EPA), AirData |
| Tautan unduhan | https://aqs.epa.gov/aqsweb/airdata/daily_88101_2025.zip |
| Halaman sumber | https://aqs.epa.gov/aqsweb/airdata/download_files.html |
| Ukuran | 8,2 MB (zip), 279 MB (CSV), 758.834 baris, 29 kolom |
| Lisensi | Data publik pemerintah AS (domain publik) |

Data mentah tidak disimpan di repositori karena ukurannya besar. Unduh dengan
`code/01_ingest_hdfs.sh` (lihat langkah menjalankan).

## Kebutuhan
- WSL2 Ubuntu (RAM WSL minimal ±8 GB)
- Java 8 (OpenJDK)
- Hadoop 3.4.1 (HDFS, mode pseudo-distributed di `localhost:9000`)
- Apache Spark 3.5.x
- Python 3 dengan virtual environment berisi `pyspark`, `numpy`, `pandas`

```bash
python3 -m venv ~/venv-bigdata
source ~/venv-bigdata/bin/activate
pip install pyspark==3.5.* numpy pandas
```

## Langkah menjalankan
Setiap membuka terminal baru:
```bash
jps                                  # cek HDFS; jika NameNode tidak ada:
start-dfs.sh
source ~/venv-bigdata/bin/activate   # wajib: pyspark.ml butuh numpy dari venv
cd ~/ProyekAkhir_20230140090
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

# 5. Fitur riwayat (lag) → /proyek_akhir/pm25/features (Parquet)
spark-submit --driver-memory 4g code/05_fitur_lag.py

# 6. Model akhir: baseline vs Random Forest vs GBT (split waktu)
spark-submit --driver-memory 4g code/06_modeling_lag.py

# 7. Analisis kesalahan per desil
spark-submit code/07_analisis_error.py data/dashboard/pm25_prediksi.csv
spark-submit code/07_analisis_error.py data/dashboard/pm25_prediksi_lag.csv
```
Catatan: memori Spark harus diberikan lewat `--driver-memory` pada `spark-submit`;
pengaturan `spark.driver.memory` di dalam kode tidak berlaku untuk mode ini.
Hasil keluaran tiap langkah tersimpan di folder `docs/`.
HDFS harus aktif di `hdfs://localhost:9000`. Jika alamat HDFS berbeda, sesuaikan
variabel `BASE`/`RAW`/`IN` pada skrip.

**Visualisasi.** Buka CSV di `data/dashboard/` dengan Tableau Public:
- `pm25_prediksi.csv` — prediksi model awal pada data uji acak.
- `pm25_prediksi_lag.csv` — prediksi model akhir pada data uji November–Desember,
  berisi kolom prediksi Random Forest, GBT, dan persistensi.
- `perbandingan_model.csv` — metrik tiap model untuk grafik perbandingan.

Kolom `selisih` dihitung sebagai `pm25_prediksi - pm25_aktual`
(positif = prediksi terlalu tinggi, negatif = terlalu rendah).

## Struktur folder
```
ProyekAkhir_20230140090/
├── code/
│   ├── 01_ingest_hdfs.sh        unduh data EPA dan unggah ke HDFS
│   ├── 02_eksplorasi.py         eksplorasi data mentah
│   ├── 03_preprocessing.py      pembersihan data
│   ├── 04_modeling.py           model awal (tanpa fitur lag)
│   ├── 05_fitur_lag.py          pembuatan fitur riwayat
│   ├── 06_modeling_lag.py       model akhir dan perbandingan model
│   └── 07_analisis_error.py     analisis kesalahan per desil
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
├── features/   data + fitur lag (Parquet)
├── model/      rf_pm25 (model awal), lag_pm25_terbaik (model akhir)
└── pred/       hasil prediksi data uji (Parquet)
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
sehingga prediksinya cenderung mendekati rata-rata: terlalu tinggi pada hari
bersih dan terlalu rendah pada hari dengan PM2.5 tinggi (lihat
`docs/analisis_error_awal.txt`). Pembagian acak juga membuat evaluasi lebih
optimistis karena hari-hari berdekatan bisa muncul di data latih dan uji.
Hal ini diperbaiki pada model akhir di bawah.

## Hasil model akhir (data uji November–Desember 2026)
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Baseline rata-rata data latih | 4,922 | 3,653 | −0,001 |
| Baseline persistensi (= kemarin) | 4,072 | 2,840 | 0,315 |
| Baseline rata-rata 7 hari | 4,292 | 3,091 | 0,239 |
| **Random Forest** | **3,614** | **2,555** | **0,460** |
| Gradient Boosted Trees | 3,892 | 2,603 | 0,374 |

Satuan RMSE dan MAE: µg/m³. Data latih Januari–Oktober (278.054 baris),
data uji November–Desember (56.255 baris).
