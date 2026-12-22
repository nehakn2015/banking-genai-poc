# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 20: Vector search
# MAGIC
# MAGIC **Run Lab 9 first.** It makes the `policy_chunks` table.
# MAGIC
# MAGIC The **endpoint** is the engine and the **index** holds the vectors. Free Edition allows one endpoint, so this lab uses the one you already have (such as `banking-vs-endpoint`) and adds a new index to it. It only creates an endpoint if you have none.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

from databricks.sdk.service import vectorsearch as vs

endpoints = list(w.vector_search_endpoints.list_endpoints())
if endpoints:
    ENDPOINT = endpoints[0].name
    print("Using your endpoint:", ENDPOINT)
else:
    ENDPOINT = "exam-labs-endpoint"
    w.vector_search_endpoints.create_endpoint(name=ENDPOINT, endpoint_type=vs.EndpointType.STANDARD)
    print("Creating", ENDPOINT)

def state():
    s = w.vector_search_endpoints.get_endpoint(ENDPOINT).endpoint_status
    return str(getattr(s.state, "value", s.state)) if s else "UNKNOWN"

for _ in range(60):
    if state() == "ONLINE":
        break
    time.sleep(15)
print("Endpoint is", state())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Create a Delta Sync index with managed embeddings
# MAGIC Each setting below is a possible exam question.

# COMMAND ----------

INDEX = f"{DB}.policy_chunks_index"
if INDEX not in [i.name for i in w.vector_search_indexes.list_indexes(endpoint_name=ENDPOINT)]:
    w.vector_search_indexes.create_index(
        name=INDEX, endpoint_name=ENDPOINT,
        primary_key="chunk_id",                              # an index needs a primary key
        index_type=vs.VectorIndexType.DELTA_SYNC,            # follows a Delta table
        delta_sync_index_spec=vs.DeltaSyncVectorIndexSpecRequest(
            source_table=f"{DB}.policy_chunks",
            embedding_source_columns=[vs.EmbeddingSourceColumn(name="chunk", embedding_model_endpoint_name=EMBED_MODEL)],  # Databricks makes the vectors
            pipeline_type=vs.PipelineType.TRIGGERED))        # syncs only when asked, which is cheaper

def wait_ready():
    for _ in range(60):
        s = w.vector_search_indexes.get_index(index_name=INDEX).status
        if s and s.ready:
            return print("Index ready. Rows indexed:", s.indexed_row_count)
        time.sleep(15)
    print("Still building. Run this cell again in a few minutes.")
wait_ready()

# COMMAND ----------

def query(text, query_type="ANN", k=3, **extra):
    r = w.vector_search_indexes.query_index(index_name=INDEX, columns=["chunk_id", "title", "chunk"],
                                            query_text=text, query_type=query_type, num_results=k, **extra)
    for row in r.result.data_array or []:
        print(f"  {float(row[-1]):.4f}  {row[0]:6} {row[1]}: {row[2][:70]}")

print("By meaning (ANN):");           query("I lost my job and can't pay")
print("Meaning + exact words (HYBRID):"); query("$35 fee", "HYBRID")
print("With a filter:");              query("I lost my job and can't pay", filters_json=json.dumps({"title": "Card security"}))

# COMMAND ----------

# MAGIC %md
# MAGIC Compare the scores **within** one search only. ANN and hybrid scores use different scales.
# MAGIC
# MAGIC ## See what “triggered” means
# MAGIC Add a new policy, and search before and after the sync.

# COMMAND ----------

spark.sql(f"""MERGE INTO {DB}.policy_chunks t USING (SELECT 'P7_0' AS chunk_id, 'P7.txt' AS source, 'Travel notice' AS title,
  'Tell us before you travel overseas so that your card is not blocked.' AS chunk) s
  ON t.chunk_id = s.chunk_id WHEN NOT MATCHED THEN INSERT *""")
print("Before the sync:"); query("I am going on holiday abroad", k=1)

for _ in range(20):
    try:
        w.vector_search_indexes.sync_index(index_name=INDEX); print("Sync started"); break
    except Exception as e:
        if "not ready" not in str(e).lower():
            raise
        time.sleep(15)

# COMMAND ----------

# Wait a minute or two, then run this cell. Repeat it until the travel notice appears.
query("I am going on holiday abroad", k=1)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Choices to know (not all possible on Free Edition)
# MAGIC | Need | Choose |
# MAGIC |---|---|
# MAGIC | Least work | Delta Sync, managed embeddings |
# MAGIC | You already make your own vectors | Delta Sync, self-managed embeddings |
# MAGIC | Write vectors straight from an app | Direct Vector Access (not on Free Edition) |
# MAGIC | Lowest latency | Standard endpoint, no reranking |
# MAGIC | Over a billion vectors, lower cost | Storage-optimized endpoint |
# MAGIC | Changes once a day | Triggered sync |
# MAGIC | Must be nearly up to date | Continuous sync |
# MAGIC
# MAGIC ## Try it
# MAGIC Search for “AX-4471” with ANN and HYBRID after adding a chunk that contains that code.
# MAGIC
# MAGIC **For the exam:** endpoint first, then index. Exact codes or names → hybrid. The index doesn't follow the table until a sync runs.
