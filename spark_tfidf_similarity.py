from pyspark.sql import SparkSession
from pyspark.sql.functions import col, lower, regexp_replace
from pyspark.sql.types import DoubleType
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.sql.functions import udf
import math

# -----------------------------------
# 1. Start Spark
# -----------------------------------

spark = SparkSession.builder \
    .appName("TFIDF_Book_Similarity") \
    .getOrCreate()

sc = spark.sparkContext
sc.setLogLevel("ERROR")

# -----------------------------------
# 2. Load Books (IMPORTANT FIX)
# -----------------------------------
# Each file becomes ONE row

rdd = sc.wholeTextFiles("D184MB/*")
books_df = rdd.toDF(["file_name", "text"])

print("Total books loaded:", books_df.count())

# -----------------------------------
# 3. Clean Text
# -----------------------------------

cleaned_df = books_df.withColumn(
    "clean_text",
    lower(regexp_replace(col("text"), "[^a-zA-Z\\s]", " "))
)

# -----------------------------------
# 4. Tokenization
# -----------------------------------

tokenizer = RegexTokenizer(
    inputCol="clean_text",
    outputCol="words",
    pattern="\\s+"
)

wordsData = tokenizer.transform(cleaned_df)

# -----------------------------------
# 5. Remove Stopwords
# -----------------------------------

remover = StopWordsRemover(
    inputCol="words",
    outputCol="filtered"
)

filteredData = remover.transform(wordsData)

# -----------------------------------
# 6. TF
# -----------------------------------

hashingTF = HashingTF(
    inputCol="filtered",
    outputCol="rawFeatures",
    numFeatures=10000
)

featurizedData = hashingTF.transform(filteredData)

# -----------------------------------
# 7. IDF
# -----------------------------------

idf = IDF(
    inputCol="rawFeatures",
    outputCol="features"
)

idfModel = idf.fit(featurizedData)
tfidfData = idfModel.transform(featurizedData)

# -----------------------------------
# 8. Choose Target Book
# -----------------------------------

target_book_name = "10.txt"

target_row = tfidfData \
    .filter(col("file_name").contains(target_book_name)) \
    .select("features") \
    .first()

if target_row is None:
    raise ValueError("Target book not found.")

target_vector = target_row[0]
broadcast_target = sc.broadcast(target_vector)

# -----------------------------------
# 9. Manual Cosine Similarity (NO numpy)
# -----------------------------------

def cosine_similarity(v):
    t = broadcast_target.value

    dot = 0.0

    # Handle sparse vectors safely
    for idx, value in zip(v.indices, v.values):
        if idx in t.indices:
            t_index = list(t.indices).index(idx)
            dot += value * t.values[t_index]

    normA = math.sqrt(sum(x*x for x in v.values))
    normB = math.sqrt(sum(x*x for x in t.values))

    if normA == 0 or normB == 0:
        return 0.0

    return float(dot / (normA * normB))

cosine_udf = udf(cosine_similarity, DoubleType())

# -----------------------------------
# 10. Compute Similarity
# -----------------------------------

similar_books = tfidfData.withColumn(
    "similarity",
    cosine_udf(col("features"))
)

result = similar_books \
    .filter(~col("file_name").contains(target_book_name)) \
    .select("file_name", "similarity") \
    .orderBy(col("similarity").desc()) \
    .limit(5)

print("\nTop 5 Similar Books to", target_book_name)
result.show(truncate=False)

spark.stop()

