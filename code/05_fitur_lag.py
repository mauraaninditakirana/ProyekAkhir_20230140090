# 04_fitur_lag.py
# Membuat fitur riwayat (lag) PM2.5 per stasiun dan per negara bagian dari data
# bersih di HDFS, lalu menyimpannya kembali ke HDFS.
# Semua fitur hanya memakai data SEBELUM hari yang diprediksi (tanpa kebocoran).
from pyspark.sql import SparkSession, functions as F, Window

BASE = "hdfs://localhost:9000/proyek_akhir/pm25"
IN = f"{BASE}/clean/pm25_clean.parquet"
OUT = f"{BASE}/features/pm25_fitur.parquet"

spark = (SparkSession.builder.master("local[*]").appName("fitur_lag_pm25")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "32")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(IN)
print(f"Data bersih: {df.count():,} baris")

# Nomor hari: 0 = 1 Januari 2025, 364 = 31 Desember 2025
df = df.withColumn("hari_ke", F.datediff("date", F.lit("2025-01-01")))

# 1. Fitur riwayat per stasiun
stasiun = ["state_code", "county_code", "site_num"]
w = Window.partitionBy(*stasiun).orderBy("hari_ke")
df = (df
      .withColumn("lag1", F.avg("pm25").over(w.rangeBetween(-1, -1)))
      .withColumn("lag2", F.avg("pm25").over(w.rangeBetween(-2, -2)))
      .withColumn("lag3", F.avg("pm25").over(w.rangeBetween(-3, -3)))
      .withColumn("roll7", F.avg("pm25").over(w.rangeBetween(-7, -1)))
      .withColumn("roll30", F.avg("pm25").over(w.rangeBetween(-30, -1)))
      .withColumn("nilai_terakhir", F.lag("pm25").over(w))
      .withColumn("jarak_hari", F.col("hari_ke") - F.lag("hari_ke").over(w)))

# 2. Fitur riwayat per negara bagian (rata-rata semua stasiun di wilayah itu)
harian = df.groupBy("state_name", "hari_ke").agg(F.avg("pm25").alias("rata2_state"))
ws = Window.partitionBy("state_name").orderBy("hari_ke")
harian = harian.select(
    "state_name", "hari_ke",
    F.avg("rata2_state").over(ws.rangeBetween(-1, -1)).alias("state_lag1"),
    F.avg("rata2_state").over(ws.rangeBetween(-3, -1)).alias("state_roll3"))
df = df.join(harian, ["state_name", "hari_ke"], "left")

# 3. Buang baris tanpa riwayat sama sekali (hari pertama tiap stasiun)
df = df.filter(F.col("nilai_terakhir").isNotNull())

# 4. Isi nilai kosong dengan pengukuran terakhir yang tersedia
for c in ["lag1", "lag2", "lag3", "roll7", "roll30", "state_lag1", "state_roll3"]:
    df = df.withColumn(c, F.coalesce(F.col(c), F.col("nilai_terakhir")))

# 5. Hari dalam minggu (1 = Minggu ... 7 = Sabtu)
df = df.withColumn("hari_minggu", F.dayofweek("date"))

# Simpan ke HDFS
df.write.mode("overwrite").parquet(OUT)
print("Tersimpan di HDFS:", OUT)

# Pemeriksaan hasil (dibaca ulang dari HDFS)
hasil = spark.read.parquet(OUT)
fitur = ["lag1", "lag2", "lag3", "roll7", "roll30", "nilai_terakhir",
         "jarak_hari", "state_lag1", "state_roll3", "hari_minggu"]
print(f"Data fitur: {hasil.count():,} baris, {len(hasil.columns)} kolom")
print("\n== Jumlah nilai kosong per fitur (harus 0 semua) ==")
hasil.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in fitur]) \
     .show(vertical=True)

print("== Korelasi tiap fitur dengan PM2.5 hari ini ==")
for c in fitur:
    print(f"{c:15s} {hasil.stat.corr(c, 'pm25'):.3f}")

spark.stop()
