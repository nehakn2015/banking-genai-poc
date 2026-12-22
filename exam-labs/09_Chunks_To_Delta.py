# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 9: Writing chunks to Delta in the right order
# MAGIC
# MAGIC **get it → clean it → cut it → label it → save it → index it**
# MAGIC
# MAGIC Lab 20 builds a vector index on the table you make here.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

# 1. Files land in a Unity Catalog volume
import os
folder = f"{VOLUME}/policies"
os.makedirs(folder, exist_ok=True)
for pid, title, text in POLICIES:
    with open(f"{folder}/{pid}.txt", "w") as f:
        f.write(f"CONFIDENTIAL\n{title}\n{text}\n")

# 2. Read   3. Clean   4. Chunk   5. Give each chunk an ID and keep its source
rows = []
for name in sorted(os.listdir(folder)):
    with open(f"{folder}/{name}") as f:
        raw = f.read()
    title, body = raw.replace("CONFIDENTIAL\n", "").strip().split("\n", 1)
    sentences = re.split(r"(?<=\.) ", body)
    for i in range(0, len(sentences), 2):
        rows.append((f"{name[:-4]}_{i // 2}", name, title, " ".join(sentences[i:i + 2])))
print(len(rows), "chunks. First one:", rows[0])

# COMMAND ----------

# 6. Save to Delta with a primary key   7. Turn on Change Data Feed
table = f"{DB}.policy_chunks"
spark.sql(f"""CREATE TABLE IF NOT EXISTS {table} (
  chunk_id STRING NOT NULL, source STRING, title STRING, chunk STRING,
  CONSTRAINT policy_chunks_pk PRIMARY KEY (chunk_id)
) TBLPROPERTIES (delta.enableChangeDataFeed = true)""")

spark.createDataFrame(rows, "chunk_id STRING, source STRING, title STRING, chunk STRING").createOrReplaceTempView("new_chunks")
spark.sql(f"""MERGE INTO {table} t USING new_chunks s ON t.chunk_id = s.chunk_id
  WHEN MATCHED AND t.chunk <> s.chunk THEN UPDATE SET *
  WHEN NOT MATCHED THEN INSERT *
  WHEN NOT MATCHED BY SOURCE THEN DELETE""")
display(spark.table(table))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Why Change Data Feed matters
# MAGIC Change one chunk, then ask Delta what changed. A Delta Sync index uses this record so that it only re-embeds the changed rows.

# COMMAND ----------

spark.sql(f"UPDATE {table} SET chunk = concat(chunk, ' Ask us for details.') WHERE chunk_id = 'P4_0'")
version = spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"]
display(spark.sql(f"SELECT chunk_id, _change_type, chunk FROM table_changes('{table}', {version})"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Run the cell that contains `MERGE` again. It puts the original text back and creates no duplicates.
# MAGIC
# MAGIC **For the exam:** extract → clean → chunk → Delta → index. The table has a three-part name, and an index needs a primary key.
