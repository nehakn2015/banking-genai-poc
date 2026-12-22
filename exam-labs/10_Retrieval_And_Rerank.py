# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 10: Measuring retrieval, and reranking
# MAGIC
# MAGIC Test the search **before** the answer. You need questions with a known right document.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

tests = [("I lost my job and can't pay my mortgage", {"P1"}),
         ("What will it cost me if I pay late?", {"P2"}),
         ("Can I clear my debt ahead of time?", {"P3"}),
         ("Someone called and asked for my passcode", {"P4"}),
         ("I earn 80,000 and have a small deposit. Can I buy a home?", {"P5", "P6"})]

def score(k):
    recall = precision = mrr = 0
    for q, right in tests:
        ids = [h[1] for h in search(q, k)]
        found = [i for i in ids if i in right]
        recall += len(found) / len(right)
        precision += len(found) / k
        mrr += next((1 / (n + 1) for n, i in enumerate(ids) if i in right), 0)
    n = len(tests)
    return f"k={k}: recall {recall / n:.2f} | precision {precision / n:.2f} | MRR {mrr / n:.2f}"

for k in (1, 2, 4):
    print(score(k))

# COMMAND ----------

# MAGIC %md
# MAGIC As `k` grows, recall can only stay the same or rise, and precision usually falls. That trade-off is an exam favourite.
# MAGIC
# MAGIC ## Reranking: a slower second look
# MAGIC Here the LLM acts as the reranker. Databricks has a built-in one for real use.

# COMMAND ----------

def rerank(question, hits):
    listing = "\n".join(f"{h[1]}: {h[2]}. {h[3]}" for h in hits)
    order = ask_struct(f"Order these document IDs from most to least useful for the question.\n{listing}\nQuestion: {question}", "ids:ARRAY<STRING>").get("ids") or []
    rank = {i: n for n, i in enumerate(order)}
    return sorted(hits, key=lambda h: rank.get(h[1], 99))

q = "I earn 80,000 and have a small deposit. Can I buy a home?"
start = time.time(); hits = search(q, 5); t1 = time.time() - start
start = time.time(); better = rerank(q, hits); t2 = time.time() - start
print("Search order  :", [h[1] for h in hits], f"{t1:.1f}s")
print("Reranked order:", [h[1] for h in better], f"+{t2:.1f}s extra")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Rerank only the top 1. It cannot help, because a reranker can't find a document that was never retrieved.
# MAGIC
# MAGIC **For the exam:** recall = found ÷ all relevant. Precision = relevant ÷ returned. Right document ranked too low → rerank. Latency critical → don't.
