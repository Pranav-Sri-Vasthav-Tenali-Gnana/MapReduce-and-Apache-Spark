from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    input_file_name,
    regexp_extract,
    concat_ws,
    collect_list,
    col,
    avg,
    length
)

spark = SparkSession.builder \
    .appName("Book Metadata Extraction") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

books_df = spark.read.text("/home/pranav_sri_vasthav/D184MB/*.txt")

books_df = books_df.withColumn("file_path", input_file_name())

books_df = books_df.withColumn(
    "file_name",
    regexp_extract("file_path", r"([^/]+$)", 1)
)

books_df = books_df.groupBy("file_name") \
    .agg(concat_ws("\n", collect_list("value")).alias("text"))

books_df = books_df.withColumn(
    "title",
    regexp_extract("text", r"(?m)^Title:\s*(.*)", 1)
)

books_df = books_df.withColumn(
    "release_date",
    regexp_extract("text", r"(?m)^Release Date:\s*(.*)", 1)
)

books_df = books_df.withColumn(
    "release_year",
    regexp_extract("release_date", r"(\d{4})", 1)
)

books_df = books_df.withColumn(
    "language",
    regexp_extract("text", r"(?m)^Language:\s*(.*)", 1)
)

books_df = books_df.withColumn(
    "encoding",
    regexp_extract("text", r"(?m)^Character set encoding:\s*(.*)", 1)
)

print("\nBooks Released Per Year:")
books_df.groupBy("release_year") \
    .count() \
    .orderBy("release_year") \
    .show()

print("\nMost Common Languages:")
books_df.groupBy("language") \
    .count() \
    .orderBy(col("count").desc()) \
    .show(5)

print("\nAverage Title Length:")
books_df.select(
    avg(length("title")).alias("avg_title_length")
).show()

spark.stop()
