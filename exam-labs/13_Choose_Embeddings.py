# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 13: Choosing an embedding model
# MAGIC
# MAGIC Three numbers are easy to mix up:
# MAGIC - **Context length:** how much text it can read at once
# MAGIC - **Dimension:** how many numbers it returns
# MAGIC - **Quality:** how well it finds the right text on *your* questions

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

short, long = embed(["Late fee", "The late payment fee is $35 and applies when a payment is more than 7 days overdue. " * 20])
print("Dimension for 2 words   :", len(short))
print("Dimension for 340 words :", len(long), "  <- always the same")
print("Storage for 1 million vectors:", f"{len(short) * 4 * 1_000_000 / 1e9:.1f} GB (4 bytes per number)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## What happens past the context limit
# MAGIC GTE reads up to 8,192 tokens and BGE reads 512. Here we copy a 512-token limit by cutting the text ourselves, at roughly 4 characters per token.

# COMMAND ----------

filler = "Our branches are open on weekdays and staff are happy to help with general questions. " * 60
document = filler + "The late payment fee is $35."
cut = document[:512 * 4]

full_v, cut_v, q = embed([document, cut, "How much is the late payment fee?"])
print("Is the fee in the cut text?", "$35" in cut)
print("Similarity, whole text:", round(cosine(q, full_v), 3))
print("Similarity, cut text  :", round(cosine(q, cut_v), 3))
print("Similarity, small chunk:", round(cosine(q, embed(["The late payment fee is $35."])[0]), 3))

# COMMAND ----------

# MAGIC %md
# MAGIC The cut text has lost the fact completely. The whole text still has it, but filler hides it. The small chunk scores best. This is why context length and chunk size are chosen **together**.
# MAGIC
# MAGIC ## Never mix two embedding models

# COMMAND ----------

try:
    other = embed(["How much is the late payment fee?"], model="databricks-bge-large-en")[0]
    docs = embed([x for _, _, x in POLICIES])
    same = embed(["How much is the late payment fee?"])[0]
    print("Same model  :", [round(cosine(same, d), 2) for d in docs], "<- the second policy should win")
    print("Mixed models:", [round(cosine(other, d), 2) for d in docs], "<- meaningless numbers")
except Exception as e:
    print("BGE is not available here, so read the idea and move on:", str(e)[:100])

# COMMAND ----------

# MAGIC %md
# MAGIC Both models return 1,024 numbers, so no error appears. The results are just wrong, which is what makes this mistake dangerous.
# MAGIC
# MAGIC ## Try it
# MAGIC Change `512 * 4` to `8192 * 4`. Is the fee still cut off?
# MAGIC
# MAGIC **For the exam:** the context length must cover your chunk. Among models that do, take the smallest if cost and speed matter most. New embedding model → embed everything again.
