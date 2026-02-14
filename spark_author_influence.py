from pyspark.sql import SparkSession
from pyspark.sql.functions import col, regexp_extract, trim

# ---------------------------------------------------
# 1️⃣ Create Spark Session
# ---------------------------------------------------
spark = SparkSession.builder \
    .appName("Author_Influence_Network") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

# ---------------------------------------------------
# 2️⃣ Load Gutenberg Dataset
# ---------------------------------------------------
# Change path if needed
books_path = "D184MB/*.txt"

books_df = spark.read.text(books_path) \
    .withColumnRenamed("value", "text") \
    .withColumn("file_name", col("text"))

# Instead of incorrect file_name above,
# better load properly with wholeTextFiles

rdd = spark.sparkContext.wholeTextFiles("D184MB/")
books_df = rdd.toDF(["file_name", "text"])

print("Total books loaded:", books_df.count())

# ---------------------------------------------------
# 3️⃣ Extract Author & Release Year
# ---------------------------------------------------

books_meta = books_df.select(
    col("file_name"),
    trim(regexp_extract(col("text"), r"Author:\s*(.*)", 1)).alias("author"),
    regexp_extract(col("text"), r"Release Date:.*?(\d{4})", 1).alias("release_year")
)

# Remove empty records
books_meta = books_meta \
    .filter(col("author") != "") \
    .filter(col("release_year") != "") \
    .withColumn("release_year", col("release_year").cast("int"))

print("Books with valid metadata:", books_meta.count())

# ---------------------------------------------------
# 4️⃣ Influence Network Construction
# ---------------------------------------------------

X = 5  # Time window in years

a = books_meta.alias("a")
b = books_meta.alias("b")

influence_edges = a.join(
    b,
    (col("a.author") != col("b.author")) &
    (col("b.release_year") > col("a.release_year")) &
    ((col("b.release_year") - col("a.release_year")) <= X)
).select(
    col("a.author").alias("author1"),
    col("b.author").alias("author2")
)

print("Total influence edges:", influence_edges.count())

# ---------------------------------------------------
# 5️⃣ Compute Out-Degree
# ---------------------------------------------------

out_degree = influence_edges.groupBy("author1") \
    .count() \
    .withColumnRenamed("count", "out_degree")

print("\nTop 5 Authors with Highest Out-Degree:")
out_degree.orderBy(col("out_degree").desc()) \
    .limit(5) \
    .show(truncate=False)

# ---------------------------------------------------
# 6️⃣ Compute In-Degree
# ---------------------------------------------------

in_degree = influence_edges.groupBy("author2") \
    .count() \
    .withColumnRenamed("count", "in_degree")

print("\nTop 5 Authors with Highest In-Degree:")
in_degree.orderBy(col("in_degree").desc()) \
    .limit(5) \
    .show(truncate=False)

# ---------------------------------------------------
# 7️⃣ Stop Spark
# ---------------------------------------------------

spark.stop()

