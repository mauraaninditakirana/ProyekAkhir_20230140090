# cek_fitur_spasial.py
# Cek kelayakan: seberapa baik PM2.5 suatu stasiun bisa ditebak dari stasiun LAIN
# di county / negara bagian yang sama pada hari yang sama (tanpa model ML).
from pyspark.sql import SparkSession, Window, functions as F

IN = "hdfs://localhost:9000/proyek_akhir/pm25/features/pm25_fitur.parquet"

spark = (SparkSession.builder.master("local[4]").appName("cek_spasial_pm25")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(IN)

# Rata-rata stasiun lain (stasiun itu sendiri dikeluarkan) pada hari yang sama
for level, kunci in [("state", ["state_name", "date"]),
                     ("county", ["state_name", "county_name", "date"])]:
    w = Window.partitionBy(*kunci)
    n = F.count("pm25").over(w)
    df = df.withColumn(f"{level}_lain",
                       F.when(n > 1, (F.sum("pm25").over(w) - F.col("pm25")) / (n - 1)))

# Jika tidak ada tetangga, mundur ke tingkat yang lebih luas, lalu ke nilai kemarin
df = (df.withColumn("tebak_state", F.coalesce("state_lain", "nilai_terakhir"))
        .withColumn("tebak_county", F.coalesce("county_lain", "state_lain", "nilai_terakhir")))

uji = df.filter(F.col("month") >= 11).cache()
total = uji.count()
rata2 = uji.agg(F.avg("pm25")).first()[0]
sst = uji.agg(F.sum((F.col("pm25") - rata2) ** 2)).first()[0]

print(f"Data uji: {total:,} baris")
print(f"Punya tetangga di county yang sama : {uji.filter(F.col('county_lain').isNotNull()).count() / total:.1%}")
print(f"Punya tetangga di negara bagian    : {uji.filter(F.col('state_lain').isNotNull()).count() / total:.1%}")

print("\n== R2 jika langsung menebak dengan ... (tanpa model ML) ==")
for nama, kolom in [("Nilai kemarin (persistensi)", "nilai_terakhir"),
                    ("Rata-rata stasiun lain se-negara bagian", "tebak_state"),
                    ("Rata-rata stasiun lain se-county", "tebak_county")]:
    sse = uji.agg(F.sum((F.col("pm25") - F.col(kolom)) ** 2)).first()[0]
    print(f"{nama:42s} R2 = {1 - sse / sst:.3f}")

spark.stop()
