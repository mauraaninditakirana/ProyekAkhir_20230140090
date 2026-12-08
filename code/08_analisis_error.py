# 07_analisis_error.py
# Memeriksa pola kesalahan model: dibagi 10 kelompok (desil) menurut PM2.5 aktual.
import sys
from pyspark.sql import SparkSession, functions as F, Window

CSV = sys.argv[1] if len(sys.argv) > 1 else "data/dashboard/pm25_prediksi.csv"
print("File yang dianalisis:", CSV)

spark = (SparkSession.builder.master("local[*]").appName("analisis_error_pm25")
         .config("spark.driver.memory", "4g").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(CSV, header=True, inferSchema=True)

# ntile(10): beri nomor kelompok 1-10 setelah diurutkan dari aktual terendah
df = df.withColumn("desil", F.ntile(10).over(Window.orderBy("pm25_aktual")))

print("== Rata-rata aktual vs prediksi per desil ==")
(df.groupBy("desil")
   .agg(F.round(F.avg("pm25_aktual"), 2).alias("rata2_aktual"),
        F.round(F.avg("pm25_prediksi"), 2).alias("rata2_prediksi"),
        F.round(F.avg("selisih"), 2).alias("bias"),
        F.round(F.avg(F.abs("selisih")), 2).alias("MAE"))
   .orderBy("desil").show())

print("== 10% tertinggi vs 90% lainnya ==")
(df.withColumn("kelompok", F.when(F.col("desil") == 10, "10% tertinggi")
                            .otherwise("90% lainnya"))
   .groupBy("kelompok")
   .agg(F.round(F.avg("selisih"), 2).alias("bias"),
        F.round(F.avg(F.abs("selisih")), 2).alias("MAE"))
   .show())

df.select(F.round(F.min("pm25_prediksi"), 2).alias("prediksi_min"),
          F.round(F.max("pm25_prediksi"), 2).alias("prediksi_max"),
          F.round(F.min("pm25_aktual"), 2).alias("aktual_min"),
          F.round(F.max("pm25_aktual"), 2).alias("aktual_max")).show()

spark.stop()
