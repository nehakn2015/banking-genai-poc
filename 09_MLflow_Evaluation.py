# Databricks notebook source
# MAGIC %md
# MAGIC # MLflow Evaluation
# MAGIC
# MAGIC Evaluate the AI agent's responses with MLflow (correctness, groundedness, latency) and log results for comparison.

# COMMAND ----------

# DBTITLE 1,Why evaluate
# MAGIC %md
# MAGIC ## Why evaluate?
# MAGIC
# MAGIC Change the prompt, the model, or the chunks - and your GenAI app behaves differently. Without evaluation you can only guess. Evaluation is **regression testing for GenAI**:
# MAGIC
# MAGIC 1. A fixed dataset of questions with **expected answers** (ground truth)
# MAGIC 2. Run the system on every question
# MAGIC 3. Score the answers, consistently, every time
# MAGIC 4. Track results in **MLflow** so runs are comparable
# MAGIC
# MAGIC Here we score with `ai_similarity()` between the generated and expected answer, plus latency. Real teams also use LLM-as-a-judge (see the recap).

# COMMAND ----------

# DBTITLE 1,Reuse the RAG pipeline
# MAGIC %run ./06_Embeddings_RAG
# MAGIC
# MAGIC print("rag_answer is ready for evaluation")

# COMMAND ----------

# DBTITLE 1,Build the evaluation dataset
# MAGIC %md
# MAGIC ## The evaluation dataset
# MAGIC
# MAGIC A small eval set with answers taken directly from our policy documents. In a real project you'd build this from customer questions and approved answers, and keep it growing.

# COMMAND ----------

# DBTITLE 1,Create eval dataset
eval_data = [
    {
        "question": "What help is available if I can't make my home loan repayments?",
        "ground_truth": "Contact us within 14 days of missing a payment. Options include a repayment pause of up to 3 months, extending the loan term, or interest-only repayments for up to 12 months. We respond within 5 business days.",
    },
    {
        "question": "How much is the late payment fee on a personal loan?",
        "ground_truth": "The late payment fee is $35, applied when a payment is more than 7 days overdue.",
    },
    {
        "question": "Can I pay off my personal loan early?",
        "ground_truth": "Yes - there is no early repayment fee, so you can pay out your personal loan early at no extra cost.",
    },
    {
        "question": "What are the risks of sharing my PIN?",
        "ground_truth": "Never share your PIN or one-time passcodes - our staff will never ask for them.",
    },
]

print(len(eval_data), "evaluation questions ready")

# COMMAND ----------

# DBTITLE 1,Run the evaluation
# MAGIC %md
# MAGIC ## Run the evaluation
# MAGIC
# MAGIC For each question we: generate an answer with `rag_answer`, measure **latency**, and score **semantic similarity** to the ground truth with `ai_similarity()`. One note from practice: AI functions are sampled, so scores vary slightly between runs - always store results, and compare runs rather than single calls.

# COMMAND ----------

# DBTITLE 1,Evaluate all questions
import time


def escape(s):
    return s.replace("'", "''")


results = []
for item in eval_data:
    start = time.perf_counter()
    answer = rag_answer(item["question"])
    latency = time.perf_counter() - start

    similarity = spark.sql(
        f"SELECT ai_similarity('{escape(answer)}', '{escape(item['ground_truth'])}') AS s"
    ).first()["s"]

    results.append({
        "question": item["question"],
        "answer": answer,
        "ground_truth": item["ground_truth"],
        "similarity": round(similarity, 3),
        "latency_sec": round(latency, 2),
    })

display(results)

# COMMAND ----------

# DBTITLE 1,Track the run in MLflow
# MAGIC %md
# MAGIC ## Track the run in MLflow
# MAGIC
# MAGIC Logging to MLflow turns a one-off test into a comparable experiment: every run records the model, the retrieval settings, and the resulting metrics. Next time you change the prompt or the model, run this notebook again and compare runs side by side.

# COMMAND ----------

# DBTITLE 1,Log parameters and metrics
import mlflow

avg_similarity = sum(r["similarity"] for r in results) / len(results)
avg_latency = sum(r["latency_sec"] for r in results) / len(results)

mlflow.set_experiment("/Users/w2nehakanodia@gmail.com/banking_genai_evaluation")

with mlflow.start_run(run_name="rag-eval-baseline"):
    mlflow.log_param("model", MODEL)
    mlflow.log_param("retrieval_index", INDEX_NAME)
    mlflow.log_param("num_chunks", 4)
    mlflow.log_metric("avg_similarity", avg_similarity)
    mlflow.log_metric("avg_latency_sec", avg_latency)
    mlflow.log_dict(results, "per_question_results.json")

print(f"avg_similarity: {avg_similarity:.3f} | avg_latency: {avg_latency:.2f}s")
print("Run logged - open the MLflow experiment to compare future runs")

# COMMAND ----------

# DBTITLE 1,Recap and next steps
# MAGIC %md
# MAGIC ## Recap
# MAGIC
# MAGIC * Built an evaluation set with ground-truth answers
# MAGIC * Scored every RAG answer (semantic similarity + latency)
# MAGIC * Logged parameters and metrics to MLflow so changes become measurable, not vibes
# MAGIC
# MAGIC **Next steps on your GenAI journey:**
# MAGIC
# MAGIC * **LLM-as-a-judge**: let a strong model grade correctness/groundedness - see `mlflow.genai` evaluation in Databricks
# MAGIC * **MLflow tracing**: see every retrieval and model call inside one answer
# MAGIC * **Agent evaluation**: test the notebook 08 agent end to end, not just RAG
# MAGIC
# MAGIC You've completed the series: Delta → documents → embeddings → RAG → tools → agent → evaluation. Well done!