# Databricks notebook source
# MAGIC %md
# MAGIC # Embeddings & RAG
# MAGIC
# MAGIC Build a RAG application: embed banking documents, index them with Vector Search, and answer questions with retrieved context.

# COMMAND ----------

# DBTITLE 1,What are embeddings
# MAGIC %md
# MAGIC ## What are embeddings?
# MAGIC
# MAGIC An **embedding model** turns text into a long list of numbers (a vector) so that texts with **similar meaning end up close together** in vector space. "Repayment help" and "hardship assistance" share few words but land near each other - that's the trick keyword search can't do.
# MAGIC
# MAGIC Two kinds of models play different roles in GenAI:
# MAGIC
# MAGIC * **Embedding models** (e.g. `databricks-gte-large-en`) - for search and retrieval
# MAGIC * **Chat / instruction models** - for generating answers
# MAGIC
# MAGIC Let's feel this out with the built-in `ai_similarity()` function.

# COMMAND ----------

# DBTITLE 1,Try ai_similarity
# MAGIC %sql
# MAGIC SELECT
# MAGIC   ai_similarity(
# MAGIC     'I cannot make my mortgage repayments - what help is available?',
# MAGIC     'If you cannot make your home loan repayments, contact us within 14 days. Hardship options include a repayment pause of up to 3 months.'
# MAGIC   ) AS related_score,
# MAGIC   ai_similarity(
# MAGIC     'I cannot make my mortgage repayments - what help is available?',
# MAGIC     'Personal loan establishment fee: $150. Monthly account keeping fee: $10.'
# MAGIC   ) AS unrelated_score

# COMMAND ----------

# DBTITLE 1,Vector Search concepts
# MAGIC %md
# MAGIC ## Vector Search: endpoints and indexes
# MAGIC
# MAGIC Think of it as **infrastructure vs data** — an endpoint is a running *service*; an index is the *data* it serves.
# MAGIC
# MAGIC **Why an endpoint at all?** Vector similarity search is not something Spark SQL can do. Finding "the chunks most semantically similar to this question" needs a specialized nearest-neighbor engine that compares a query vector against stored vectors — fast. That engine must run somewhere: the endpoint is that somewhere. It is an always-on, provisioned service (like Model Serving, but for retrieval) that hosts indexes and answers similarity queries over an API.
# MAGIC
# MAGIC **Why create the endpoint first?** An index *lives on* an endpoint — you create it with an `endpoint` parameter, and every retrieval call later goes endpoint -> index -> results:
# MAGIC
# MAGIC ```
# MAGIC banking-vs-endpoint          <- the engine (create first; provisions in minutes)
# MAGIC      \__ doc_chunks_index    <- the data (created on top; loads the embeddings)
# MAGIC               \__ similarity queries from rag_answer()
# MAGIC ```
# MAGIC
# MAGIC Analogy: the endpoint is the database *server*; the index is a table inside it. You cannot create the table before the server exists. One endpoint can host many indexes — you size (and pay for) the **endpoint** in search units, not per index.
# MAGIC
# MAGIC **Two kinds of index** (exam favorite):
# MAGIC
# MAGIC * **Delta Sync index** — built on top of a Delta table; Databricks computes embeddings for us (*managed embeddings*) and re-syncs the index whenever the table changes, via Change Data Feed. Requires a **primary key** — exactly why notebook 04 set one.
# MAGIC * **Direct Access index** — you push the vectors yourself (external pipelines, custom embeddings, Delta Sharing).
# MAGIC
# MAGIC Our choice: a Delta Sync index on `doc_chunks` with managed embeddings from `databricks-gte-large-en`.
# MAGIC
# MAGIC **Free Edition note:** one AI Search endpoint with one search unit — enough for this project.
# MAGIC
# MAGIC > **Exam takeaway:** endpoint = serving infrastructure; index = the vector collection. The endpoint/index split and Delta Sync vs Direct Access are favorite exam questions.

# COMMAND ----------

# DBTITLE 1,Model call vs plain math
# MAGIC %md
# MAGIC ### Model call vs plain math
# MAGIC
# MAGIC A Vector Search endpoint is a *cousin* of a Model Serving endpoint — same shape: always-on provisioned compute, serves API requests, you size and pay for it. But a different job:
# MAGIC
# MAGIC * A **serving endpoint runs a model** (an LLM, a custom MLflow model)
# MAGIC * A **Vector Search endpoint runs a nearest-neighbor index** — it does NOT run a model per query
# MAGIC
# MAGIC Comparing two vectors is not a model call — it is arithmetic:
# MAGIC
# MAGIC $$\text{cosine similarity} = \frac{\vec{a} \cdot \vec{b}}{|\vec{a}|\,|\vec{b}|}$$
# MAGIC
# MAGIC Dot product divided by the magnitudes — microseconds, no neural network. Similar meaning → vectors point the same way → score near 1. That is why the `ai_similarity()` cell above scored **0.77** for the hardship question but only **0.40** for the fee table.
# MAGIC
# MAGIC The **embedding model** (`databricks-gte-large-en`) runs at exactly two moments:
# MAGIC
# MAGIC 1. **Index build / sync time** — chunk text → stored vector (this is what *managed embeddings* means)
# MAGIC 2. **Query time** — the question text → query vector, so it can be compared against stored ones
# MAGIC
# MAGIC ```
# MAGIC "can't make repayments?"            (text)
# MAGIC       |  embedding model              <- THE model call
# MAGIC       v
# MAGIC [0.12, -0.85, 0.03, ...]            (query vector)
# MAGIC       |  cosine similarity vs stored vectors   <- just math
# MAGIC       v
# MAGIC top-3 matching chunks
# MAGIC ```
# MAGIC
# MAGIC > **Exam takeaway:** know which step is a model inference and which is an index lookup — RAG cost and latency live almost entirely in the embedding + generation steps, not the similarity comparison.

# COMMAND ----------

# DBTITLE 1,Create a Vector Search endpoint
from databricks.sdk import WorkspaceClient
from databricks.sdk.service import vectorsearch

w = WorkspaceClient()
ENDPOINT_NAME = "banking-vs-endpoint"

existing_endpoints = [e.name for e in w.vector_search_endpoints.list_endpoints()]

if ENDPOINT_NAME not in existing_endpoints:
    w.vector_search_endpoints.create_endpoint(
        name=ENDPOINT_NAME,
        endpoint_type=vectorsearch.EndpointType.STANDARD,
    )
    print("Endpoint creation started (takes a few minutes)")
else:
    print("Endpoint already exists")

# COMMAND ----------

# DBTITLE 1,Wait for the endpoint to come online
import time

for _ in range(30):
    status = w.vector_search_endpoints.get_endpoint(ENDPOINT_NAME).endpoint_status
    if status is not None and status.state == "ONLINE":
        print("Endpoint is ONLINE - ready to host indexes")
        break
    print("Provisioning... waiting 10 seconds")
    time.sleep(10)
else:
    print("Still provisioning - just re-run this cell in a minute")

# COMMAND ----------

# DBTITLE 1,Create the index
# MAGIC %md
# MAGIC ## Create a Delta Sync index with managed embeddings
# MAGIC
# MAGIC We point the index at `doc_chunks` and tell it to embed the `chunk_to_embed` column with `databricks-gte-large-en`. The `TRIGGERED` pipeline type means the index syncs when we ask it to (there's also continuous sync).

# COMMAND ----------

# DBTITLE 1,Create doc_chunks index
INDEX_NAME = "workspace.banking_genai.doc_chunks_index"

existing_indexes = [i.name for i in w.vector_search_indexes.list_indexes(endpoint_name=ENDPOINT_NAME)]

if INDEX_NAME not in existing_indexes:
    w.vector_search_indexes.create_index(
        name=INDEX_NAME,
        endpoint_name=ENDPOINT_NAME,
        primary_key="chunk_id",
        index_type=vectorsearch.VectorIndexType.DELTA_SYNC,
        delta_sync_index_spec=vectorsearch.DeltaSyncVectorIndexSpecRequest(
            source_table="workspace.banking_genai.doc_chunks",
            embedding_source_columns=[
                vectorsearch.EmbeddingSourceColumn(
                    name="chunk_to_embed",
                    embedding_model_endpoint_name="databricks-gte-large-en",
                )
            ],
            pipeline_type=vectorsearch.PipelineType.TRIGGERED,
        ),
    )
    print("Index creation started")
else:
    print("Index already exists")

# COMMAND ----------

# DBTITLE 1,Wait for the index and sync
for _ in range(30):
    vs_index = w.vector_search_indexes.get_index(index_name=INDEX_NAME)
    if vs_index.status is not None and vs_index.status.ready:
        print("Index is READY")
        break
    print("Building index (embedding all chunks)... waiting 15 seconds")
    time.sleep(15)
else:
    print("Still building - re-run this cell in a minute")

# Trigger a sync so the index picks up the latest table contents
# (the initial build pipeline can still be settling even when the index is ready)
for _ in range(20):
    try:
        w.vector_search_indexes.sync_index(index_name=INDEX_NAME)
        print("Sync triggered")
        break
    except Exception as e:
        if "not ready to sync" in str(e):
            print("Initial pipeline still running... waiting 15 seconds")
            time.sleep(15)
        else:
            raise

# COMMAND ----------

# DBTITLE 1,Where to find your endpoint and index
# MAGIC %md
# MAGIC ### Where to find your endpoint and index — URL reference
# MAGIC
# MAGIC "Endpoint" is the *name of the resource* (`banking-vs-endpoint`), not a web address — the SDK talks to it by name. But three URLs are useful:
# MAGIC
# MAGIC **Browse the endpoint UI** — sidebar → **Compute** → **AI Search tab** → `banking-vs-endpoint` (status, its indexes, and a Metrics tab: requests/sec, latency, error rate)
# MAGIC
# MAGIC **Browse the index** in Catalog Explorer:
# MAGIC
# MAGIC ```
# MAGIC https://dbc-e315b7b1-82cd.cloud.databricks.com/explore/data/workspace/banking_genai/doc_chunks_index
# MAGIC ```
# MAGIC
# MAGIC **The API root** (what the SDK calls under the hood):
# MAGIC
# MAGIC ```
# MAGIC https://dbc-e315b7b1-82cd.cloud.databricks.com/api/2.0/vector-search/endpoints/banking-vs-endpoint
# MAGIC ```
# MAGIC
# MAGIC GET the endpoint URL to read its status; POST to `.../query-index` to run a similarity query against the index.
# MAGIC
# MAGIC > **Exam nugget:** SDK, CLI and REST all address an endpoint by *name* (`endpoint_name`) — same pattern as Model Serving. But serving endpoints live at `/serving-endpoints/<name>` while Vector Search lives at `/api/2.0/vector-search/endpoints/<name>`: different services, different API roots.

# COMMAND ----------

# DBTITLE 1,Why do we need embeddings?
# MAGIC %md
# MAGIC ### Why do we need embeddings at all?
# MAGIC
# MAGIC Because of the gap demonstrated by the query cell above: **the LLM doesn't know your bank's policies**, and **SQL can't find the right chunk**.
# MAGIC
# MAGIC The chain of need, at a glance:
# MAGIC
# MAGIC ```
# MAGIC the question: "what help is available if I can't make repayments?"
# MAGIC    |
# MAGIC    v
# MAGIC LLM alone?           NO  it never saw YOUR policies -> it would hallucinate
# MAGIC    |        (grounding needed, so: retrieve the right chunk)
# MAGIC    v
# MAGIC keyword / SQL match? NO  "help" appears nowhere in "hardship assistance options"
# MAGIC    |        (so: match by MEANING, not by words)
# MAGIC    v
# MAGIC embeddings           YES text -> vectors, then similarity math finds the chunk
# MAGIC    |        (0.710 hardship policy, ranked #1)
# MAGIC    v
# MAGIC retrieved context + question -> LLM -> grounded answer
# MAGIC ```
# MAGIC
# MAGIC **1. The LLM can't answer the question alone.** The chat model has never seen *your* hardship policy, fee table, or this couple's payslips. Ask it cold and it either refuses or invents an answer - a hallucination.
# MAGIC
# MAGIC **2. So RAG must fetch the right chunk and put it in the prompt.** That is the "R" - without retrieval, generation is ungrounded.
# MAGIC
# MAGIC **3. But *finding* the right chunk is the hard part.** The question was *"what **help** is available if I **can't make** repayments?"* The winning chunk says *"hardship **assistance options**... repayment **pause**."* Almost zero shared vocabulary - a keyword match (`WHERE text LIKE '%help%'`) misses it entirely.
# MAGIC
# MAGIC **4. Embeddings bridge that vocabulary gap.** They convert each chunk and the question into coordinates in *meaning space*, where "can't make repayments" lands near "hardship assistance" - and plain arithmetic finds it:
# MAGIC
# MAGIC ```
# MAGIC Hardship Policy    0.710   <- the right chunk, ranked #1
# MAGIC Interest Rates     0.497
# MAGIC First Home Buyer   0.490
# MAGIC ```
# MAGIC
# MAGIC **The alternative:** dump all policy text into every prompt. Works at 6 chunks - but at 600 it blows the context window, costs a fortune per query, and buries the answer in noise. Embeddings enable **selective** retrieval: pay the model only for what is relevant.
# MAGIC
# MAGIC > **Exam takeaway:** embedding is not the goal - grounded answers are the goal. Embedding is the mechanism that makes retrieval *semantic* instead of *lexical*.

# COMMAND ----------

# DBTITLE 1,Query the index
results = w.vector_search_indexes.query_index(
    index_name=INDEX_NAME,
    columns=["chunk_id", "title", "chunk_to_retrieve"],
    query_text="What help is available if I can't make my mortgage repayments?",
    num_results=3,
)

for row in results.result.data_array:
    print(f"Title: {row[1]} | similarity score: {row[-1]:.3f}")
    print(row[2][:200])
    print("---")

# COMMAND ----------

# DBTITLE 1,The RAG pattern
# MAGIC %md
# MAGIC ## The RAG pattern
# MAGIC
# MAGIC Retrieval alone just finds chunks. RAG = **Retrieved context + Prompt + Generation**:
# MAGIC
# MAGIC 1. Embed the user question and retrieve the top chunks
# MAGIC 2. Build a prompt: *answer only from this context* + the chunks + the question
# MAGIC 3. Ask a chat model for the answer
# MAGIC
# MAGIC **Pick a model first:** run `databricks ai-gateway list-model-services --parent schemas/system.ai --view BASIC` in a terminal to see which models your workspace can call, then set `MODEL` below. The default here is a small open model; swap it if it's not available to you.

# COMMAND ----------

# DBTITLE 1,The relay: two models and a referee
# MAGIC %md
# MAGIC ### The relay: two models and a referee
# MAGIC
# MAGIC The endpoint created in this notebook (`banking-vs-endpoint`) is a **Vector Search endpoint** — it hosts `doc_chunks_index` and does similarity lookups. It never runs an LLM. The chat model (`system.ai.gpt-oss-20b`, reached through `ai_query`) is served by Databricks-provided **Model Serving** — we never created (or paid to host) a serving endpoint for it. We would only create a Model Serving endpoint to host *our own* model behind an API.
# MAGIC
# MAGIC RAG is a relay where each runner passes to the next:
# MAGIC
# MAGIC ```
# MAGIC 1. Question:          "what help if I can't make repayments?"
# MAGIC         |
# MAGIC 2. Embedding model:   question -> query vector            (model call)
# MAGIC         |
# MAGIC 3. Vector endpoint:   query vector vs 6 chunk vectors -> top-3 chunks   (just math)
# MAGIC         |
# MAGIC 4. LLM (gpt-oss-20b): question + the chunk TEXTS in the prompt -> answer   (model call)
# MAGIC ```
# MAGIC
# MAGIC Two key ideas:
# MAGIC
# MAGIC * **The LLM never sees vectors.** Step 3 returns actual text chunks, which get pasted into the prompt as context. Embeddings are only the *retrieval mechanism*.
# MAGIC * **Two different models do the work**: the embedding model (text -> vector) and the LLM (context + question -> answer). The Vector Search endpoint is the referee in between — not a model runner.
# MAGIC
# MAGIC So: embeddings find *what* to tell the LLM, the LLM decides *how* to say it.
# MAGIC
# MAGIC > **Exam takeaway:** know which component is which — a Vector Search endpoint serves an index, a Model Serving endpoint serves a model, and in a RAG pipeline the LLM consumes retrieved *text*, not vectors.

# COMMAND ----------

# DBTITLE 1,Define the ask_model helper
MODEL = "system.ai.gpt-oss-20b"  # replace with a model from your workspace's listing if this one isn't available


def ask_model(prompt):
    """Call a foundation model through the ai_query SQL function."""
    escaped = prompt.replace("'", "''")
    return spark.sql(f"SELECT ai_query('{MODEL}', '{escaped}') AS answer").first()["answer"]


print(ask_model("Say hello in one short sentence."))

# COMMAND ----------

# DBTITLE 1,Full RAG answer function
def rag_answer(question, num_chunks=4):
    """Retrieve relevant policy chunks, then generate a grounded answer."""
    results = w.vector_search_indexes.query_index(
        index_name=INDEX_NAME,
        columns=["title", "chunk_to_retrieve"],
        query_text=question,
        num_results=num_chunks,
    )
    context = "\n\n".join(f"{row[0]}: {row[1]}" for row in results.result.data_array)

    prompt = (
        "You are a helpful banking assistant. Answer the customer's question using ONLY "
        "the policy context below. If the answer is not in the context, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    return ask_model(prompt)

# COMMAND ----------

# DBTITLE 1,Try RAG on real questions
questions = [
    "What help is available if I can't make my home loan repayments?",
    "How much is the late payment fee on a personal loan?",
    "Can I pay off my personal loan early?",
]

for q in questions:
    print("Q:", q)
    print("A:", rag_answer(q))
    print("=" * 60)

# COMMAND ----------

# DBTITLE 1,Recap
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * Embeddings turn meaning into numbers - `ai_similarity()` showed related text scoring higher
# MAGIC * Built a Vector Search endpoint and a Delta Sync index over our chunked documents
# MAGIC * Implemented the full RAG loop: retrieve → prompt → generate
# MAGIC
# MAGIC Notice how the model answers from *our* policies, and says "I don't know" otherwise. Next: [06_Banking_Functions] - give an agent real database tools.
