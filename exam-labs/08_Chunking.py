# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 8: Chunking strategies
# MAGIC
# MAGIC Predict first: if chunks get **smaller**, does the number of vectors go up or down? Then run the cells.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

manual = "\n\n".join(f"# {t}\n{x}" for _, t, x in POLICIES)

def fixed(text, size, overlap=0):
    step = size - overlap
    return [text[i:i + size] for i in range(0, len(text), step)]

def by_heading(text):
    return [p.strip() for p in re.split(r"(?m)^(?=# )", text) if p.strip()]

rows = [("fixed 200", fixed(manual, 200)), ("fixed 200, overlap 50", fixed(manual, 200, 50)),
        ("fixed 600", fixed(manual, 600)), ("by heading", by_heading(manual))]
for name, chunks in rows:
    print(f"{name:24} {len(chunks):3} chunks = {len(chunks):3} vectors")

# COMMAND ----------

print("FIXED 200, second chunk:\n", fixed(manual, 200)[1], "\n")
print("BY HEADING, second chunk:\n", by_heading(manual)[1])

# COMMAND ----------

# MAGIC %md
# MAGIC The fixed chunk starts and ends in the middle of a thought. The heading chunk is one complete rule.
# MAGIC
# MAGIC ## Parent-child: search small, answer with more

# COMMAND ----------

children = [(f"{pid}-{i}", pid, s) for pid, _, text in POLICIES for i, s in enumerate(re.split(r"(?<=\.) ", text))]
parents = {pid: text for pid, _, text in POLICIES}

best = search("How long can repayments be paused?", k=1, docs=children)[0]
print("Child found   :", best[3])
print("Parent for LLM:", parents[best[2]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Change the overlap from 50 to 100. What happens to the number of vectors?
# MAGIC
# MAGIC **For the exam:** fewer vectors → larger chunks **and** less overlap. Clear sections → split at headings.
