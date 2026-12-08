# 06_modeling_lag.py
# Memprediksi PM2.5 harian dari riwayat pengukuran (fitur lag) dengan Spark MLlib.
# Data dibagi berdasarkan waktu: latih Januari-Oktober, uji November-Desember.
# Membandingkan 3 baseline, Random Forest, dan Gradient Boosted Trees.
import csv
import os
import time

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, RandomForestRegressor
from pyspark.sql import SparkSession, Window, functions as F

SEED = 42
BASE = "hdfs://localhost:9000/proyek_akhir/pm25"
IN = f"{BASE}/features/pm25_fitur.parquet"

FITUR = ["lag1", "lag2", "lag3", "roll7", "roll30", "nilai_terakhir", "jarak_hari",
         "state_lag1", "state_roll3", "site_mean", "latitude", "longitude",
         "hari_minggu", "state_idx"]

spark = (SparkSession.builder.master("local[4]").appName("modeling_lag_pm25")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "32")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(IN)

# 1. Bagi berdasarkan waktu (bukan acak)
train = df.filter(F.col("month") <= 10)
test = df.filter(F.col("month") >= 11)

# 2. Rata-rata per stasiun, dihitung HANYA dari data latih
stasiun = ["state_code", "county_code", "site_num"]
rata2_latih = train.agg(F.avg("pm25")).first()[0]
site = train.groupBy(*stasiun).agg(F.avg("pm25").alias("site_mean"))
train = train.join(site, stasiun, "left").fillna({"site_mean": rata2_latih}).cache()
test = test.join(site, stasiun, "left").fillna({"site_mean": rata2_latih}).cache()

print(f"Data latih (Jan-Okt): {train.count():,} baris")
print(f"Data uji   (Nov-Des): {test.count():,} baris")


# 3. Fungsi evaluasi: RMSE, MAE, R2
def evaluasi(pred, kolom):
    return [RegressionEvaluator(labelCol="pm25", predictionCol=kolom, metricName=m)
            .evaluate(pred) for m in ["rmse", "mae", "r2"]]


# Bias & MAE pada 10% pengamatan dengan PM2.5 aktual tertinggi
def cek_10persen_tertinggi(pred, kolom):
    d = pred.withColumn("desil", F.ntile(10).over(Window.orderBy("pm25")))
    r = (d.filter(F.col("desil") == 10)
          .agg(F.avg(F.col(kolom) - F.col("pm25")).alias("bias"),
               F.avg(F.abs(F.col(kolom) - F.col("pm25"))).alias("mae"))
          .first())
    return r["bias"], r["mae"]


hasil = []   # (nama model, rmse, mae, r2, bias 10% tertinggi)

# 4. Baseline
uji = (test.withColumn("b_rata2", F.lit(rata2_latih))
           .withColumn("b_persistensi", F.col("nilai_terakhir"))
           .withColumn("b_roll7", F.col("roll7"))).cache()
for nama, kolom in [("Baseline rata-rata latih", "b_rata2"),
                    ("Baseline persistensi", "b_persistensi"),
                    ("Baseline rata-rata 7 hari", "b_roll7")]:
    hasil.append((nama, *evaluasi(uji, kolom), cek_10persen_tertinggi(uji, kolom)[0]))


# 5. Model machine learning
def pipeline(model):
    return Pipeline(stages=[
        StringIndexer(inputCol="state_name", outputCol="state_idx", handleInvalid="keep"),
        VectorAssembler(inputCols=FITUR, outputCol="features"),
        model])


kandidat = [
    ("Random Forest", RandomForestRegressor(
        featuresCol="features", labelCol="pm25", numTrees=100, maxDepth=10,
        maxBins=64, subsamplingRate=0.8, seed=SEED)),
    ("GBT", GBTRegressor(
        featuresCol="features", labelCol="pm25", maxIter=100, maxDepth=6,
        stepSize=0.1, maxBins=64, seed=SEED)),
]

model_terlatih = {}
for nama, est in kandidat:
    print(f"\nMelatih {nama} ...")
    mulai = time.time()
    m = pipeline(est).fit(train)
    p = m.transform(uji).cache()
    hasil.append((nama, *evaluasi(p, "prediction"),
                  cek_10persen_tertinggi(p, "prediction")[0]))
    model_terlatih[nama] = (m, p)
    print(f"Selesai dalam {time.time() - mulai:.0f} detik")

    print(f"Pentingnya fitur ({nama}), 6 teratas:")
    penting = zip(FITUR, m.stages[-1].featureImportances.toArray())
    for f_, v in sorted(penting, key=lambda x: -x[1])[:6]:
        print(f"  {f_:15s} {v:.3f}")

# 6. Tabel perbandingan
print("\n== Perbandingan model pada data uji (Nov-Des 2025) ==")
print(f"{'Model':26s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s} {'Bias 10% tertinggi':>20s}")
for nama, rmse, mae, r2, bias in hasil:
    print(f"{nama:26s} {rmse:7.3f} {mae:7.3f} {r2:7.3f} {bias:20.3f}")

# 7. Pilih model terbaik (RMSE terkecil di antara model machine learning)
terbaik = min([h for h in hasil if h[0] in model_terlatih], key=lambda h: h[1])[0]
model_best, pred_best = model_terlatih[terbaik]
print(f"\nModel terbaik: {terbaik}")

# 8. Simpan model terbaik ke HDFS
MODEL_OUT = f"{BASE}/model/lag_pm25_terbaik"
model_best.write().overwrite().save(MODEL_OUT)
print("Model tersimpan di HDFS:", MODEL_OUT)

# 9. Gabungkan prediksi semua model dalam satu tabel
kunci = stasiun + ["date"]
rf_p = model_terlatih["Random Forest"][1].select(*kunci, F.col("prediction").alias("pred_rf"))
gbt_p = model_terlatih["GBT"][1].select(*kunci, F.col("prediction").alias("pred_gbt"))
hasil_pred = (pred_best
              .select(*kunci, "state_name", "county_name", "latitude", "longitude", "month",
                      F.col("pm25").alias("pm25_aktual"),
                      F.col("prediction").alias("pm25_prediksi"),
                      F.col("nilai_terakhir").alias("pred_persistensi"))
              .join(rf_p, kunci).join(gbt_p, kunci)
              .withColumn("selisih", F.col("pm25_prediksi") - F.col("pm25_aktual")))

PRED_OUT = f"{BASE}/pred/pm25_prediksi_lag.parquet"
hasil_pred.write.mode("overwrite").parquet(PRED_OUT)
print("Prediksi tersimpan di HDFS:", PRED_OUT)

# 10. Ekspor CSV untuk dashboard Tableau
os.makedirs("data/dashboard", exist_ok=True)
kolom_csv = ["date", "state_name", "county_name", "latitude", "longitude", "month",
             "pm25_aktual", "pm25_prediksi", "selisih",
             "pred_rf", "pred_gbt", "pred_persistensi"]
rows = hasil_pred.select(*kolom_csv).orderBy("date").collect()
with open("data/dashboard/pm25_prediksi_lag.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(kolom_csv)
    w.writerows([list(r) for r in rows])
print(f"Data dashboard: data/dashboard/pm25_prediksi_lag.csv ({len(rows):,} baris)")

with open("data/dashboard/perbandingan_model.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model", "rmse", "mae", "r2", "bias_10persen_tertinggi"])
    for h in hasil:
        w.writerow([h[0]] + [round(x, 4) for x in h[1:]])
print("Perbandingan model: data/dashboard/perbandingan_model.csv")

spark.stop()
