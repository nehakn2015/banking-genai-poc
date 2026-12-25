# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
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

# WHY ARE THE DIMENSIONS THE SAME?
# ----------------------------------
# An embedding model always outputs a FIXED-SIZE vector (here 1,024 numbers)
# regardless of whether the input is 2 words or 340 words.
#
# How it works:
#  1. The model tokenizes the input into token embeddings.
#  2. It processes all tokens through transformer layers.
#  3. At the end, it **pools** (e.g. averages) all token representations
#     into a single vector of the model's fixed dimension (1,024).
#
# Think of it like a summary: whether you summarize a sentence or a
# whole page, the summary is always the same length.
#
# This fixed dimension is a design choice of the model architecture,
# NOT a property of the input length.

# COMMAND ----------

# MAGIC %md
# MAGIC ## What happens past the context limit
# MAGIC GTE reads up to 8,192 tokens and BGE reads 512. Here we copy a 512-token limit by cutting the text ourselves, at roughly 4 characters per token.

# COMMAND ----------

# === WHAT THIS CELL DEMONSTRATES ===
# When a document is longer than a model's context window, the text gets
# truncated (cut off).  Important facts at the END of the document are lost.
# This shows why chunk size and context length must be chosen together.

# --- Step 1: Build a long document where the key fact is at the VERY END ---
filler = "Our branches are open on weekdays and staff are happy to help with general questions. " * 60
document = filler + "The late payment fee is $35."   # <-- the useful fact is buried at the end

# --- Step 2: Simulate a 512-token context limit (≈ 4 chars per token) ---
# A model like BGE can only read ~512 tokens.  We mimic that by keeping
# only the first 512×4 = 2048 characters of the document.
cut = document[:512 * 4]

# --- Step 3: Embed the full doc, the cut doc, and the question ---
full_v, cut_v, q = embed([document, cut, "How much is the late payment fee?"])

# --- Step 4: Compare results ---
# Does the cut text even contain the fee?
print("Is the fee in the cut text?", "$35" in cut)          # Expected: False — it was cut off!

# How similar is the question to each version?
print("Similarity, whole text:", round(cosine(q, full_v), 3))  # Moderate — fact is there but buried in filler
print("Similarity, cut text  :", round(cosine(q, cut_v), 3))  # Low — the fact was truncated away entirely

# What if we embed ONLY the relevant sentence (a small, focused chunk)?
print("Similarity, small chunk:", round(cosine(q, embed(["The late payment fee is $35."])[0]), 3))  # Highest!

# === TAKEAWAY ===
# The small chunk scores BEST because it contains only the relevant fact
# with no filler.  The cut text scores WORST because the fact was lost.
# This is why you pick chunk size and context length TOGETHER:
#   • Chunks too big  → filler dilutes the embedding
#   • Context too small → important text gets truncated

# COMMAND ----------

# MAGIC %md
# MAGIC The cut text has lost the fact completely. The whole text still has it, but filler hides it. The small chunk scores best. This is why context length and chunk size are chosen **together**.
# MAGIC
# MAGIC ## Never mix two embedding models

# COMMAND ----------

try:
    other = embed(["How much is the late payment fee?"], model="databricks-qwen3-embedding-0-6b")[0]
    docs = embed([x for _, _, x in POLICIES])
    same = embed(["How much is the late payment fee?"])[0]
    print("Same model  :", [round(cosine(same, d), 2) for d in docs], "<- the second policy should win")
    print("Mixed models:", [round(cosine(other, d), 2) for d in docs], "<- meaningless numbers")
except Exception as e:
    print("The second model is not available here, so read the idea and move on:", str(e)[:100])

# COMMAND ----------

# MAGIC %md
# MAGIC Both models return 1,024 numbers, so no error appears. The results are just wrong, which is what makes this mistake dangerous.
# MAGIC
# MAGIC ## Try it
# MAGIC Change `512 * 4` to `8192 * 4`. Is the fee still cut off?
# MAGIC
# MAGIC **For the exam:** the context length must cover your chunk. Among models that do, take the smallest if cost and speed matter most. New embedding model → embed everything again.
