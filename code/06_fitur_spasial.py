# 06_fitur_spasial.py
# Menambahkan fitur spasial: PM2.5 stasiun-stasiun LAIN di sekitar pada hari yang
# sama dan kemarin. Nilai stasiun itu sendiri tidak pernah dipakai (tanpa kebocoran).
from pyspark.sql import SparkSession, Window, functions as F

BASE = "hdfs://localhost:9000/proyek_akhir/pm25"
IN = f"{BASE}/features/pm25_fitur.parquet"
OUT = f"{BASE}/features/pm25_fitur_spasial.parquet"
K = 5            # jumlah tetangga terdekat
MAKS_KM = 150    # jarak maksimum tetangga (km)

spark = (SparkSession.builder.master("local[4]").appName("fitur_spasial_pm25")
         .config("spark.sql.shuffle.partitions", "32")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(IN)
df = df.withColumn("id_stasiun", F.concat_ws("-", "state_code", "county_code", "site_num"))

# 1. Daftar stasiun beserta koordinatnya
st = df.groupBy("id_stasiun").agg(F.first("latitude").alias("lat"),
                                  F.first("longitude").alias("lon"))

# 2. Jarak setiap pasangan stasiun dengan rumus haversine (km)
a, b = st.alias("a"), st.alias("b")
pasangan = (a.crossJoin(b)
            .filter(F.col("a.id_stasiun") != F.col("b.id_stasiun"))
            .select(F.col("a.id_stasiun").alias("id_stasiun"),
                    F.col("b.id_stasiun").alias("id_tetangga"),
                    F.col("a.lat").alias("lat1"), F.col("a.lon").alias("lon1"),
                    F.col("b.lat").alias("lat2"), F.col("b.lon").alias("lon2")))
dlat = F.radians(F.col("lat2") - F.col("lat1"))
dlon = F.radians(F.col("lon2") - F.col("lon1"))
h = (F.sin(dlat / 2) ** 2
     + F.cos(F.radians("lat1")) * F.cos(F.radians("lat2")) * F.sin(dlon / 2) ** 2)
pasangan = pasangan.withColumn("jarak_km", 2 * 6371 * F.asin(F.sqrt(h)))

# 3. Ambil K tetangga terdekat dalam radius MAKS_KM
w = Window.partitionBy("id_stasiun").orderBy("jarak_km")
tetangga = (pasangan.filter(F.col("jarak_km") <= MAKS_KM)
            .withColumn("urutan", F.row_number().over(w))
            .filter(F.col("urutan") <= K)
            .select("id_stasiun", "id_tetangga", "jarak_km")).cache()
print(f"Stasiun yang punya tetangga <= {MAKS_KM} km: "
      f"{tetangga.select('id_stasiun').distinct().count():,} dari {st.count():,}")

# 4. Nilai tetangga hari ini dan kemarin, dirata-rata dengan bobot 1/(jarak+1)
nilai = df.select(F.col("id_stasiun").alias("id_tetangga"), "date",
                  F.col("pm25").alias("pm25_tetangga"),
                  F.col("lag1").alias("lag1_tetangga"))
bobot = 1 / (F.col("jarak_km") + 1)
spasial = (df.select("id_stasiun", "date")
           .join(tetangga, "id_stasiun")
           .join(nilai, ["id_tetangga", "date"])      # hanya tetangga yang mengukur hari itu
           .groupBy("id_stasiun", "date")
           .agg((F.sum(bobot * F.col("pm25_tetangga")) / F.sum(bobot)).alias("tetangga_hari_ini"),
                (F.sum(bobot * F.col("lag1_tetangga")) / F.sum(bobot)).alias("tetangga_kemarin"),
                F.count("*").alias("jumlah_tetangga"),
                F.min("jarak_km").alias("jarak_tetangga_km")))
df = df.join(spasial, ["id_stasiun", "date"], "left")

# 5. Rata-rata stasiun lain se-county dan se-negara bagian pada hari yang sama
for level, kunci in [("state", ["state_name", "date"]),
                     ("county", ["state_name", "county_name", "date"])]:
    wl = Window.partitionBy(*kunci)
    n = F.count("pm25").over(wl)
    df = df.withColumn(f"{level}_lain",
                       F.when(n > 1, (F.sum("pm25").over(wl) - F.col("pm25")) / (n - 1)))

# 6. Isi nilai kosong secara bertahap: tetangga terdekat -> county -> negara bagian -> kemarin
df = (df.withColumn("tetangga_hari_ini",
                    F.coalesce("tetangga_hari_ini", "county_lain", "state_lain", "lag1"))
        .withColumn("tetangga_kemarin", F.coalesce("tetangga_kemarin", "state_lag1"))
        .withColumn("county_lain", F.coalesce("county_lain", "state_lain", "lag1"))
        .withColumn("state_lain", F.coalesce("state_lain", "lag1"))
        .fillna({"jumlah_tetangga": 0, "jarak_tetangga_km": MAKS_KM * 2})
        # perubahan tetangga dari kemarin ke hari ini, dan nilai kemarin + perubahan itu
        .withColumn("perubahan_tetangga", F.col("tetangga_hari_ini") - F.col("tetangga_kemarin"))
        .withColumn("lag1_plus_perubahan", F.col("lag1") + F.col("perubahan_tetangga")))

df.write.mode("overwrite").parquet(OUT)
print("Tersimpan di HDFS:", OUT)

# Pemeriksaan hasil
hasil = spark.read.parquet(OUT)
fitur_baru = ["tetangga_hari_ini", "tetangga_kemarin", "perubahan_tetangga",
              "lag1_plus_perubahan", "county_lain", "state_lain",
              "jumlah_tetangga", "jarak_tetangga_km"]
print(f"Data: {hasil.count():,} baris, {len(hasil.columns)} kolom")
print("\n== Nilai kosong (harus 0 semua) ==")
hasil.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in fitur_baru]) \
     .show(vertical=True)

uji = hasil.filter(F.col("month") >= 11).cache()
rata2 = uji.agg(F.avg("pm25")).first()[0]
sst = uji.agg(F.sum((F.col("pm25") - rata2) ** 2)).first()[0]
print(f"Baris uji dengan >=1 tetangga terdekat: "
      f"{uji.filter(F.col('jumlah_tetangga') > 0).count() / uji.count():.1%}")
print("\n== R2 data uji jika langsung menebak dengan ... (tanpa model ML) ==")
for c in ["lag1", "county_lain", "tetangga_hari_ini", "lag1_plus_perubahan"]:
    sse = uji.agg(F.sum((F.col("pm25") - F.col(c)) ** 2)).first()[0]
    print(f"{c:22s} R2 = {1 - sse / sst:.3f}")

spark.stop()
