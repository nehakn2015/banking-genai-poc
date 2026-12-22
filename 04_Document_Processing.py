# Databricks notebook source
# MAGIC %md
# MAGIC # Document Processing
# MAGIC
# MAGIC Read banking documents (policies, statements, disclosures) and prepare their text for the RAG pipeline.

# COMMAND ----------

# DBTITLE 1,Why documents and RAG
# MAGIC %md
# MAGIC ## Why documents?
# MAGIC
# MAGIC Banking knowledge lives in policies, statements and disclosures — private text an LLM has never seen, and asking a user to paste policies into a prompt doesn't scale. **RAG (Retrieval-Augmented Generation)** fixes this:
# MAGIC
# MAGIC 1. **Split** documents into chunks
# MAGIC 2. **Embed** the chunks as vectors (notebook 05)
# MAGIC 3. **Index** them with Vector Search (notebook 05)
# MAGIC 4. At question time: **retrieve** the most relevant chunks and hand them to the LLM as context
# MAGIC
# MAGIC In this notebook we create sample banking policy documents and prepare them for indexing.

# COMMAND ----------

# DBTITLE 1,Create sample policy documents
from pyspark.sql.types import StructType, StructField, StringType

banking_docs = [
    ("DOC001", "Mortgage Repayment Hardship Policy",
     "If you cannot make your home loan repayments, contact us within 14 days of missing a payment. "
     "Hardship assistance options include a temporary repayment pause of up to 3 months, extending the loan "
     "term to reduce monthly repayments, or switching to interest-only repayments for up to 12 months. "
     "Applications require a statement of your financial position. We respond to hardship applications "
     "within 5 business days."),
    ("DOC002", "Personal Loan Fees and Charges",
     "Personal loan establishment fee: $150. Monthly account keeping fee: $10. There is no early repayment "
     "fee - you can pay out your personal loan early at no extra cost. Late payment fee: $35, applied when a "
     "payment is more than 7 days overdue. Redraw of extra repayments: $25 per redraw."),
    ("DOC003", "Home Loan Interest Rate Types",
     "Fixed rate home loans lock your rate for 1, 2, 3 or 5 years; repayments stay the same but extra "
     "repayments are capped at $10,000 per year during the fixed period. Variable rate loans move with the "
     "market and allow unlimited extra repayments. Split loans combine both - part fixed, part variable."),
    ("DOC004", "Complaint Resolution Process",
     "We aim to acknowledge complaints within 1 business day and resolve them within 15 business days. "
     "If a complaint remains unresolved, it is escalated to our Internal Dispute Resolution team. "
     "External dispute resolution is available free of charge if you are not satisfied with the outcome."),
    ("DOC005", "Fraud and Security",
     "Report suspicious transactions as soon as possible, ideally within 24 hours. We will reimburse "
     "unauthorized transactions where you have not contributed to the loss, provided you notify us promptly "
     "and cooperate with the investigation. Never share your PIN or one-time passcodes - our staff will "
     "never ask for them."),
    ("DOC006", "First Home Buyer Package",
     "Eligible first home buyers receive a waived establishment fee on new home loans, a free property "
     "valuation, and access to a government guarantee scheme with a 5% deposit. Applicants must be "
     "citizens or permanent residents and must live in the property as their principal place of residence."),
]

docs_df = spark.createDataFrame(banking_docs, StructType([
    StructField("doc_id", StringType(), False),
    StructField("title", StringType(), True),
    StructField("content", StringType(), True),
]))

display(docs_df)

# COMMAND ----------

# DBTITLE 1,Save documents to Delta
docs_df.write.format("delta").mode("overwrite").saveAsTable("workspace.banking_genai.banking_documents")

print("Saved", docs_df.count(), "documents to workspace.banking_genai.banking_documents")

# COMMAND ----------

# DBTITLE 1,Prepare the table for Vector Search
# MAGIC %md
# MAGIC ## Prepare the table for Vector Search
# MAGIC
# MAGIC A Delta-sync Vector Search index (notebook 05) needs the source table to have:
# MAGIC
# MAGIC * A **primary key** constraint — declares the unique key of each row
# MAGIC * **Change Data Feed (CDF)** enabled — lets the index stay in sync as the table changes
# MAGIC
# MAGIC We add both now so the table is index-ready.

# COMMAND ----------

# DBTITLE 1,Add primary key and CDF
# MAGIC %sql
# MAGIC ALTER TABLE workspace.banking_genai.banking_documents
# MAGIC ADD CONSTRAINT banking_documents_pk PRIMARY KEY (doc_id);
# MAGIC
# MAGIC ALTER TABLE workspace.banking_genai.banking_documents
# MAGIC SET TBLPROPERTIES (delta.enableChangeDataFeed = true);

# COMMAND ----------

# DBTITLE 1,Chunking concept
# MAGIC %md
# MAGIC ## Chunking
# MAGIC
# MAGIC Embedding models and retrieval work best with focused passages, not whole documents. `ai_prep_search()` is a built-in AI function that splits text into semantic chunks. For each chunk it returns:
# MAGIC
# MAGIC * `chunk_to_retrieve` — the raw text to show the LLM
# MAGIC * `chunk_to_embed` — text enriched with context, for better embeddings
# MAGIC
# MAGIC The result is a VARIANT that we flatten into one row per chunk.

# COMMAND ----------

# DBTITLE 1,Chunk documents with ai_prep_search
# ai_prep_search() needs a workspace model-access approval this workspace
# doesn't have yet, so we chunk with a simple Python splitter that produces
# the same schema. Swap back to ai_prep_search when access is enabled.


def chunk_text(text, max_chars=900):
    """Split text into sentence-boundary chunks under max_chars."""
    sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if s.strip()]
    chunks, current = [], ""
    for s in sentences:
        if current and len(current) + len(s) + 1 > max_chars:
            chunks.append(current)
            current = s
        else:
            current = f"{current}. {s}" if current else s
    if current:
        chunks.append(current)
    return chunks


rows = []
for r in spark.table("workspace.banking_genai.banking_documents").collect():
    for pos, chunk in enumerate(chunk_text(r["content"])):
        rows.append((
            f"{r['doc_id']}_{pos}", r["doc_id"], r["title"], pos,
            chunk,
            f"{r['title']}: {chunk}",  # chunk_to_embed adds context, like ai_prep_search does
        ))

chunks_df = spark.createDataFrame(
    rows,
    "chunk_id STRING, doc_id STRING, title STRING, chunk_position INT, "
    "chunk_to_retrieve STRING, chunk_to_embed STRING",
)
chunks_df.write.format("delta").mode("overwrite").saveAsTable("workspace.banking_genai.doc_chunks")

display(spark.sql(
    "SELECT chunk_id, title, chunk_position, chunk_to_retrieve FROM workspace.banking_genai.doc_chunks"
))

# COMMAND ----------

# DBTITLE 1,Prepare chunks table
# MAGIC %sql
# MAGIC -- UC requires PK columns to be NOT NULL (same fix as notebook 03)
# MAGIC ALTER TABLE workspace.banking_genai.doc_chunks
# MAGIC ALTER COLUMN chunk_id SET NOT NULL;
# MAGIC
# MAGIC ALTER TABLE workspace.banking_genai.doc_chunks
# MAGIC ADD CONSTRAINT doc_chunks_pk PRIMARY KEY (chunk_id);
# MAGIC
# MAGIC ALTER TABLE workspace.banking_genai.doc_chunks
# MAGIC SET TBLPROPERTIES (delta.enableChangeDataFeed = true);
# MAGIC
# MAGIC SELECT count(*) AS total_chunks FROM workspace.banking_genai.doc_chunks

# COMMAND ----------

# DBTITLE 1,Recap
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * Created six banking policy documents and stored them as a governed Delta table
# MAGIC * Added primary keys and Change Data Feed so the table is Vector Search-ready
# MAGIC * Chunked documents into `doc_chunks` (Python chunker; swap back to `ai_prep_search()` when model access is enabled)
# MAGIC
# MAGIC Next: [05_Structured_Extraction] extracts facts from the **real** loan documents into silver/gold tables, then [06_Embeddings_RAG] turns chunks into vectors and builds retrieval.