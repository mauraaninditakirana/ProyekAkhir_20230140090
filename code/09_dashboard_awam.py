"""
09_dashboard_awam.py
Membuat tiga CSV untuk dashboard Tableau versi orang awam (tanpa RMSE/MAE/R2).

Masukan : data/dashboard/pm25_prediksi_akhir.csv, data/dashboard/perbandingan_model.csv
Keluaran: data/dashboard/pm25_dashboard_awam.csv  (satu baris per stasiun per hari uji)
          data/dashboard/pm25_stasiun_awam.csv    (satu baris per stasiun)
          data/dashboard/perbandingan_model_awam.csv

Kategori kualitas udara memakai batas AQI PM2.5 24 jam dari US EPA (2024), dalam ug/m3:
Baik 0,0-9,0 | Sedang 9,1-35,4 | Tidak sehat bagi kelompok sensitif 35,5-55,4 |
Tidak sehat 55,5-125,4 | Sangat tidak sehat 125,5-225,4 | Berbahaya >= 225,5.

Jalankan dari folder utama proyek:  python3 code/09_dashboard_awam.py
Hanya membutuhkan pandas dan numpy (tidak membutuhkan Spark/HDFS).
"""
import numpy as np
import pandas as pd

DIR = "data/dashboard/"
KATEGORI = ["Baik", "Sedang", "Tidak sehat bagi kelompok sensitif",
            "Tidak sehat", "Sangat tidak sehat", "Berbahaya"]
BATAS = [-np.inf, 9.0, 35.4, 55.4, 125.4, 225.4, np.inf]
URUTAN = {k: i for i, k in enumerate(KATEGORI)}
TARGET_R2 = 0.7


def kategori(nilai):
    return pd.cut(nilai.round(1), BATAS, labels=KATEGORI).astype(str)


def main():
    d = pd.read_csv(DIR + "pm25_prediksi_akhir.csv")
    d["kategori_aktual"] = kategori(d.pm25_aktual)
    d["kategori_prediksi"] = kategori(d.pm25_prediksi)
    geser = d.kategori_prediksi.map(URUTAN) - d.kategori_aktual.map(URUTAN)
    d["hasil"] = np.where(geser == 0, "Tepat",
                 np.where(geser.abs() == 1, "Meleset 1 tingkat", "Meleset 2 tingkat"))
    d["arah"] = np.where(geser == 0, "Tepat",
                np.where(geser < 0, "Terlalu rendah", "Terlalu tinggi"))
    d["kabupaten"] = d.county_name.str.strip()

    harian = d[["date", "state_name", "kabupaten", "latitude", "longitude",
                "pm25_aktual", "pm25_prediksi", "kategori_aktual",
                "kategori_prediksi", "hasil", "arah"]].rename(
        columns={"date": "tanggal", "state_name": "negara_bagian"})
    harian.to_csv(DIR + "pm25_dashboard_awam.csv", index=False)

    stasiun = (d.assign(tepat=(geser == 0))
                 .groupby(["latitude", "longitude", "state_name", "kabupaten"])
                 .agg(jumlah_hari=("tepat", "size"),
                      persen_tepat=("tepat", lambda x: round(x.mean() * 100, 1)))
                 .reset_index().rename(columns={"state_name": "negara_bagian"}))
    stasiun["status"] = np.where(stasiun.persen_tepat >= 90, "Hampir selalu tepat",
                        np.where(stasiun.persen_tepat >= 75, "Sering tepat", "Sering meleset"))
    stasiun.to_csv(DIR + "pm25_stasiun_awam.csv", index=False)

    m = pd.read_csv(DIR + "perbandingan_model.csv")
    m["penilaian"] = np.where(m.r2 >= TARGET_R2, "Baik (memenuhi target)",
                              "Kurang (belum memenuhi target)")
    m["jenis"] = np.where(m.model.str.startswith("Baseline"),
                          "Pembanding sederhana", "Model machine learning")
    m = m.sort_values("r2", ascending=False).reset_index(drop=True)
    m["peringkat"] = m.index + 1
    m["model"] = (m.model.str.replace("Baseline kemarin+perubahan",
                                      "Pembanding: kemarin + perubahan tetangga")
                          .str.replace("Baseline ", "Pembanding: "))
    m[["peringkat", "model", "jenis", "penilaian", "r2"]].to_csv(
        DIR + "perbandingan_model_awam.csv", index=False)

    print("Tepat: %.1f%% dari %d baris" % ((geser == 0).mean() * 100, len(d)))
    print("Stasiun:", stasiun.status.value_counts().to_dict())


if __name__ == "__main__":
    main()