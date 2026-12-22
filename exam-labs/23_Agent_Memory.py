# Databricks notebook source
# MAGIC %md
# MAGIC # Lab 23: Memory for agents
# MAGIC
# MAGIC A model remembers **nothing** between calls. You will prove it, then add memory yourself.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

print(ask("My name is Asha and I have a car loan. Reply with just: OK"))
print(ask("What is my name?"))          # a new call, so it can't know

# COMMAND ----------

# MAGIC %md
# MAGIC ## Short-term memory: send the history again each time

# COMMAND ----------

def chat(history, message):
    history = history + [("user", message)]
    transcript = "\n".join(f"{role}: {text}" for role, text in history)
    reply = ask(f"Continue this chat as the assistant. One short sentence.\n{transcript}\nassistant:")
    return history + [("assistant", reply)]

h = chat([], "My name is Asha and I have a car loan.")
h = chat(h, "What is my name, and what do I have?")
for turn in h: print(turn)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Make it survive a restart
# MAGIC `h` is a Python variable, so it disappears when the notebook restarts. Save each turn under a session ID.
# MAGIC
# MAGIC We use a Delta table here because it needs no setup. **For a real chat app, the exam answer is Lakebase**, a managed Postgres database, because it reads and writes single rows quickly.

# COMMAND ----------

spark.sql(f"CREATE TABLE IF NOT EXISTS {DB}.chat_memory (session_id STRING, turn INT, role STRING, text STRING)")

def load(session):
    rows = spark.sql(f"SELECT role, text FROM {DB}.chat_memory WHERE session_id = :s ORDER BY turn", args={"s": session}).collect()
    return [(r["role"], r["text"]) for r in rows]

def chat_saved(session, message):
    old = load(session)
    new = chat(old, message)
    rows = [(session, i, *t) for i, t in enumerate(new) if i >= len(old)]
    spark.createDataFrame(rows, "session_id STRING, turn INT, role STRING, text STRING").write.mode("append").saveAsTable(f"{DB}.chat_memory")
    return new[-1][1]

print(chat_saved("asha-1", "I want to pause my car loan for 2 months."))
del h                                    # pretend the server restarted
print(chat_saved("asha-1", "What did I ask you for?"))
print("Another session:", chat_saved("ben-1", "What did I ask you for?"))

# COMMAND ----------

# MAGIC %md
# MAGIC Each session only sees its own history. Mixing them up would show one customer another customer's chat.
# MAGIC
# MAGIC ## When the history gets too long
# MAGIC Every old message costs tokens again on every turn. Keep recent turns in full and summarise the rest.

# COMMAND ----------

long_chat = [("user", f"Question {i}: tell me about fee number {i}") if i % 2 else ("assistant", f"Fee number {i - 1} is ${i}.") for i in range(1, 21)]
def compact(history, keep=4):
    old, recent = history[:-keep], history[-keep:]
    return [("summary", ask(f"Summarise this chat in 2 sentences. Keep names and amounts:\n{old}"))] + recent

small = compact(long_chat)
print("Characters before:", len(str(long_chat)), "| after:", len(str(small)))
print(small[0])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: try Lakebase
# MAGIC Free Edition includes one Lakebase project. Create it from the app menu, open its SQL editor and run:
# MAGIC ```sql
# MAGIC CREATE TABLE chat_memory (session_id TEXT, turn INT, role TEXT, text TEXT, PRIMARY KEY (session_id, turn));
# MAGIC INSERT INTO chat_memory VALUES ('asha-1', 0, 'user', 'Hello');
# MAGIC SELECT * FROM chat_memory WHERE session_id = 'asha-1';
# MAGIC ```
# MAGIC The idea is the same. Only the database is different.
# MAGIC
# MAGIC **For the exam:** resume a chat after a restart → Lakebase. Analyse a year of chats → Delta. Too long for the context window → summarise older turns.
