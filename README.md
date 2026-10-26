# MapReduce and Apache Spark: Text Analytics on Project Gutenberg Books

Batch text-processing jobs written two ways: a classic **Hadoop MapReduce** word count in Java, and three **Apache Spark (PySpark)** jobs that extract metadata, compute TF-IDF similarity and build an author-influence graph over a corpus of Project Gutenberg books (`D184MB/`, about 184 MB of plain-text books).

**Stack:** Java · Hadoop MapReduce · Python · PySpark (DataFrames, RDDs, Spark ML)

## What's in the repo

| File | What it does |
|---|---|
| `WordCount.java` | Hadoop MapReduce job: the mapper lower-cases each line, strips punctuation and emits `(word, 1)`; the reducer sums the counts per word. The driver records the total run time. |
| `spark_metadata.py` | Reads every book, extracts **title, release date/year, language and encoding** with regular expressions, then reports books released per year, the most common languages and the average title length. |
| `spark_tfidf_similarity.py` | Cleans and tokenizes each book, removes stop words, builds **TF-IDF** vectors (`HashingTF` with 10,000 features + `IDF`) and ranks all books by **cosine similarity** to a chosen target book. The target vector is broadcast to the workers. |
| `spark_author_influence.py` | Builds an **author influence network**: author A influences author B if B's book was released 1 to X years after A's (X = 5). Edges come from a self-join, and the job reports the top 5 authors by out-degree and in-degree. |

## Run it

```bash
# MapReduce (needs a Hadoop installation)
hadoop com.sun.tools.javac.Main WordCount.java && jar cf wc.jar WordCount*.class
hadoop jar wc.jar WordCount <input-dir> <output-dir>

# Spark (needs pyspark)
pip install pyspark
spark-submit spark_metadata.py
spark-submit spark_tfidf_similarity.py
spark-submit spark_author_influence.py
```

The scripts expect the book text files in a local `D184MB/` folder (Project Gutenberg books); edit the path at the top of each script if yours is elsewhere. The corpus itself is not included in this repo.

## What I took from it

- MapReduce makes the map / shuffle / reduce phases explicit, which is useful for understanding what Spark does underneath; the Spark jobs express the same kind of aggregation in far fewer lines.
- `wholeTextFiles` plus regex extraction is an easy way to turn semi-structured text into DataFrames for aggregation.
- Broadcasting a small target vector avoids shuffling the full TF-IDF matrix when ranking by cosine similarity.
- The influence graph uses a join that can grow quadratically with the number of books in a time window, so the window size `X` directly controls the cost of the job.
