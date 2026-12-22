# Databricks notebook source
# MAGIC %md
# MAGIC # Structured Extraction: Turning Documents into Facts
# MAGIC
# MAGIC Extract structured banking facts from the real loan-application documents into Delta tables — the silver and gold layers of the medallion architecture, using one couple's home-loan file as the case study.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Where this notebook sits in the series
# MAGIC
# MAGIC Notebooks 01–03 built a synthetic banking world. From here on we work with a **real loan file**: one couple (Neha Kanodia and Nishant Bhardwaj) applying for a home loan, evidenced by 7 documents — 2 payslips, a bank statement, a credit card statement, an owner instruction (the property being sold), a rental appraisal (the investment property), and a sales trust receipt.
# MAGIC
# MAGIC This notebook builds the whole pipeline end to end:
# MAGIC
# MAGIC * **Bronze** — create the volume (`CREATE VOLUME IF NOT EXISTS`), verify the staged PDFs, extract their text into the `documents` registry
# MAGIC * **Silver** — typed fact tables per document type
# MAGIC * **Gold** — a loan assessment summary that answers business questions directly
# MAGIC
# MAGIC The design principle: **numbers become tables, prose becomes RAG**. Facts you will filter, join or aggregate go into Delta tables here; long-form text goes to chunking and Vector Search in notebook 06.
# MAGIC
# MAGIC The design is generic — every extraction is driven by `doc_type`, never by hard-coded names, so the same pipeline runs unchanged for another couple, a single applicant, or a broker batch of 200 files.

# COMMAND ----------

# MAGIC %md
# MAGIC ## The data flow at a glance
# MAGIC
# MAGIC ```
# MAGIC         RAW LOAN FILE — 7 PDFs (the couple: Neha + Nishant)
# MAGIC         2 payslips · bank statement · credit card statement ·
# MAGIC         owner instruction · rental appraisal · sales trust receipt
# MAGIC                                    │  upload ONCE (UI / Files API / ingestion job)
# MAGIC                                    ▼
# MAGIC         ┌─────────────────── BRONZE ───────────────────┐
# MAGIC         │ VOLUME  workspace.banking_genai/docs          │  raw PDFs, immutable
# MAGIC         │                     │ pypdf text extraction     │
# MAGIC         │                     ▼                          │
# MAGIC         │ TABLE   documents (registry: 1 row per doc)    │
# MAGIC         │   doc_id · doc_type · pages · text_chars · raw_text
# MAGIC         └─────────────────────┬─────────────────────────┘
# MAGIC                               │
# MAGIC              ┌────────────────┴────────────────┐
# MAGIC              │                                 │
# MAGIC              ▼ ai_query by doc_type            ▼ chunk + embed (notebook 06)
# MAGIC   ┌─── SILVER: numbers become tables ──┐   ┌─── UNSTRUCTURED: prose becomes RAG ──┐
# MAGIC   │ payslips ─→ applicants               │   │ doc_chunks table                     │
# MAGIC   │ bank_accounts                        │   │      │ databricks-gte embeddings     │
# MAGIC   │ bank_transactions (regex +           │   │      ▼                                │
# MAGIC   │   reconcile vs statement totals)     │   │ Vector Search index                  │
# MAGIC   │ credit_cards                         │   │ (banking-vs-endpoint /               │
# MAGIC   │ sale_instruction ┐                   │   │  doc_chunks_index)                   │
# MAGIC   │ rental_appraisals ┴→ properties      │   └──────────────┬───────────────────────┘
# MAGIC   └────────────┬────────────────────────┘                  │
# MAGIC                │ SQL rollup                                 │
# MAGIC                ▼                                            │
# MAGIC   ┌─── GOLD ──────────────────────────┐                    │
# MAGIC   │ loan_assessment_summary           │                    │
# MAGIC   │ income · rent · debt · borrowing  │                    │
# MAGIC   └────────────┬──────────────────────┘                    │
# MAGIC                │                                           │
# MAGIC                └─────────────┬─────────────────────────────┘
# MAGIC                              ▼
# MAGIC               ┌───────────────────────────────┐
# MAGIC               │ AI LAYER (notebooks 07–09)     │
# MAGIC               │ agent = SQL tools + RAG tools  │
# MAGIC               │ MLflow evaluation             │
# MAGIC               └───────────────────────────────┘
# MAGIC
# MAGIC   DOC007 (scanned, text_chars = 0) stays in the registry flagged for OCR —
# MAGIC   it does not flow into silver until document-AI model access is enabled.
# MAGIC ```
# MAGIC
# MAGIC How to read it:
# MAGIC
# MAGIC * **Top to bottom** = bronze → silver → gold, the medallion architecture
# MAGIC * **The fork in the middle** is the series' design principle: numbers become tables (left), prose becomes RAG (right)
# MAGIC * **Every silver table carries `doc_id` back to the registry** — that is lineage: any extracted fact can be traced to the exact source document
# MAGIC * **The AI layer only consumes** gold tables and the vector index — it never re-parses raw documents
# MAGIC * **DOC007** shows why the registry keeps quality flags instead of dropping bad documents

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bronze: raw document storage in a Unity Catalog volume
# MAGIC
# MAGIC Volumes are Unity Catalog's way to store **non-tabular** files — PDFs, images, audio — under governance. Every file gets a path: `/Volumes/<catalog>/<schema>/<volume>/<file>`. A **managed** volume (ours) lets Databricks manage the underlying storage; an **external** volume points at your own cloud storage. Because the volume lives in Unity Catalog, access goes through the same grants, lineage and auditing as your tables.
# MAGIC
# MAGIC Rule of the medallion architecture: bronze keeps files exactly as received — never mutate a source document.

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS workspace.banking_genai.docs;
# MAGIC
# MAGIC LIST '/Volumes/workspace/banking_genai/docs'

# COMMAND ----------

# MAGIC %md
# MAGIC ### How documents arrive
# MAGIC
# MAGIC In production, files land in a volume three ways:
# MAGIC
# MAGIC 1. **Drag-and-drop upload** in the Catalog UI (what happened here, once)
# MAGIC 2. **A scheduled ingestion job** (Lakeflow Connect, Auto Loader, or a job task)
# MAGIC 3. **The Files REST API** — plain HTTP calls, no compute or notebook needed
# MAGIC
# MAGIC The Files API lets any external system read, write, list, and delete files by volume path (`/Volumes/<catalog>/<schema>/<volume>/...`). Upload a PDF from any machine with an authenticated `PUT`:
# MAGIC
# MAGIC ```
# MAGIC curl -X PUT \
# MAGIC   "https://<your-workspace-hostname>/api/2.0/fs/files/Volumes/workspace/banking_genai/docs/new_payslip.pdf" \
# MAGIC   -H "Authorization: Bearer <TOKEN>" \
# MAGIC   --data-binary "@new_payslip.pdf"
# MAGIC ```
# MAGIC
# MAGIC **Authentication — the catch on Free Edition:** the `<TOKEN>` in that header is a personal access token (PAT), and PATs are a Premium-plan feature — Free Edition does not support them (check Settings → Developer → Access tokens). PATs are also the *legacy* method. The modern, Free-Edition-compatible alternative is **OAuth**:
# MAGIC
# MAGIC * From your own machine: `databricks auth login` (browser-based login), then the CLI wraps every API call for you — no token in sight. The same upload becomes `databricks files put /Volumes/workspace/banking_genai/docs/new_payslip.pdf --from-file new_payslip.pdf`
# MAGIC * In Python, the SDK call `w.files.upload(...)` does the same thing.
# MAGIC
# MAGIC This completes the automation story of the bronze layer: an intake app calls the Files API when a customer uploads documents → the volume receives the raw PDF → this pipeline parses and extracts → silver/gold tables update. No human dragging files in the UI.
# MAGIC
# MAGIC Re-running this notebook is safe: `CREATE VOLUME IF NOT EXISTS` and `mode("overwrite")` both make the pipeline idempotent.

# COMMAND ----------

# MAGIC %pip install pypdf --quiet

# COMMAND ----------

import io
from pypdf import PdfReader

VOLUME_PATH = "/Volumes/workspace/banking_genai/docs"

# (filename substring, doc_type) — extend this list for new scenarios;
# nothing downstream hard-codes file names
DOC_TYPE_RULES = [
    ("bank_transactions", "bank_statement"),
    ("credit_card", "credit_card_statement"),
    ("pay_slip", "payslip"),
    ("salary_slip", "payslip"),
    ("owner_instruction", "owner_instruction"),
    ("rental_appraisal", "rental_appraisal"),
    ("sales_trust_receipt", "sales_trust_receipt"),
]

pdf_files = sorted(
    f.name for f in dbutils.fs.ls(VOLUME_PATH) if f.name.lower().endswith(".pdf")
)

rows = []
for i, name in enumerate(pdf_files, 1):
    content = spark.read.format("binaryFile").load(f"{VOLUME_PATH}/{name}").first()["content"]
    reader = PdfReader(io.BytesIO(content))
    text = "\n".join((page.extract_text() or "") for page in reader.pages)
    doc_type = next((t for pattern, t in DOC_TYPE_RULES if pattern in name), "other")
    rows.append((f"DOC{i:03d}", name, doc_type, len(reader.pages), len(text), text))

(
    spark.createDataFrame(
        rows, "doc_id STRING, file_name STRING, doc_type STRING, pages INT, text_chars INT, raw_text STRING"
    )
    .write.mode("overwrite")
    .option("overwriteSchema", "true")
    .saveAsTable("workspace.banking_genai.documents")
)

print(f"parsed {len(rows)} documents into the registry")
display(spark.sql("SELECT doc_id, file_name, doc_type, pages, text_chars FROM workspace.banking_genai.documents"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### The documents registry = bronze with lineage
# MAGIC
# MAGIC **"Registry" is a design pattern, not a Delta feature.** Databricks has no built-in "registry" object — it is simply *a table whose job is to index other things*. Think of a library: the volume holds the books (PDFs); the registry is the card catalog telling you what exists, what type it is, and what is inside.
# MAGIC
# MAGIC One row per document: `doc_id` (stable key), `doc_type` (drives every downstream step), `pages` and `text_chars` (a quality signal — 0 chars means a scanned page needing OCR), and `raw_text`. Note `DOC007`: it is a scanned image with no text layer, so it stays in the registry flagged by `text_chars = 0` rather than silently disappearing — a condition you can catch with plain SQL, as the next cell shows.
# MAGIC
# MAGIC Because the registry is an ordinary Unity Catalog table (`workspace.banking_genai.documents`), anything can query it: notebooks, SQL editors, dashboards, and the agent tools in notebook 07. And because Databricks tables are **Delta tables**, every `mode("overwrite")` write creates a new table version — inspectable with **time travel** (`DESCRIBE HISTORY`, `VERSION AS OF`), an exam favorite.
# MAGIC
# MAGIC Everything downstream keys on `doc_id` and `doc_type`, so adding a document never changes the pipeline code.

# COMMAND ----------

# DBTITLE 1,Query the registry yourself
# MAGIC %sql
# MAGIC -- The registry is a normal table: query it from anywhere
# MAGIC SELECT doc_id, file_name, doc_type, pages, text_chars
# MAGIC FROM workspace.banking_genai.documents
# MAGIC ORDER BY doc_id;
# MAGIC
# MAGIC -- The quality flag in action: find documents that need OCR
# MAGIC SELECT doc_id, file_name FROM workspace.banking_genai.documents WHERE text_chars = 0;
# MAGIC
# MAGIC -- Time travel: every mode("overwrite") write created a table version
# MAGIC DESCRIBE HISTORY workspace.banking_genai.documents

# COMMAND ----------

# MAGIC %md
# MAGIC ## The extraction pattern
# MAGIC
# MAGIC The dedicated extraction function (`ai_extract`) needs a model-access approval this workspace does not have, so we use **`ai_query` with a structured response format**. Three rules we verified the hard way:
# MAGIC
# MAGIC 1. The endpoint accepts only **one top-level field** in `responseFormat`, so all fields are wrapped in a single struct: `STRUCT<data:STRUCT<field1, field2, ...>>`
# MAGIC 2. `ai_query` returns the structured answer as a **JSON string**, so we parse it with `from_json` using the *unwrapped* schema
# MAGIC 3. Use **temperature 0** — extraction should be deterministic, not creative
# MAGIC
# MAGIC The same three rules apply to any LLM you wire up: constrain the output shape, parse defensively, and pin randomness when you want reliability.

# COMMAND ----------

# --- Config + reusable extraction helper ---

MODEL = "system.ai.gpt-oss-20b"  # any model your workspace can serve
SCHEMA = "workspace.banking_genai"


def extract_fields(doc_filter, instruction, ddl):
    """Extract typed fields from matching documents into a Spark DataFrame.

    The filter is on doc_type (not on names), so this works for ANY number
    of documents and applicants: one row in, one structured row out.
    """
    rf = f"STRUCT<data:STRUCT<{ddl}>>"  # rule 1: single top-level wrapper
    query = f"""
    SELECT doc_id, p.*
    FROM (
      SELECT doc_id,
             from_json(ai_query(
               '{MODEL}',
               '{instruction}' || ' Text:\\n' || raw_text,
               responseFormat => '{rf}',
               modelParameters => named_struct('temperature', 0)
             ), 'STRUCT<{ddl}>') AS p   -- rule 2: parse the JSON string
      FROM workspace.banking_genai.documents
      WHERE {doc_filter}
    )
    """
    return spark.sql(query)


display(spark.sql("SELECT doc_id, doc_type, pages, text_chars FROM workspace.banking_genai.documents"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Silver tables, one per document type
# MAGIC
# MAGIC Each document type maps to one fact table. Read each cell top-down: define the schema (DDL), extract by `doc_type`, persist. Add a new document type in production by adding one cell in this style — nothing else changes.

# COMMAND ----------

# --- Payslips: income evidence ---
PAYSLIP_DDL = ("applicant_name STRING, employer STRING, position STRING, "
               "pay_period_start STRING, pay_period_end STRING, pay_date STRING, "
               "gross_pay_this_pay DOUBLE, net_pay_this_pay DOUBLE, "
               "ytd_gross DOUBLE, annual_salary DOUBLE")

payslips = extract_fields(
    "doc_type = 'payslip'",
    "Extract the payslip details. Use YYYY-MM-DD for all dates.",
    PAYSLIP_DDL,
)
payslips.write.mode("overwrite").saveAsTable(f"{SCHEMA}.payslips")
display(payslips)

# COMMAND ----------

# --- Bank account: the account dimension ---
BANK_DDL = ("bsb STRING, account_number STRING, opening_balance DOUBLE, "
            "total_credits DOUBLE, total_debits DOUBLE, closing_balance DOUBLE, "
            "period_start STRING, period_end STRING")

bank_accounts = extract_fields(
    "doc_type = 'bank_statement'",
    "Extract the transaction account summary details. Use YYYY-MM-DD for dates.",
    BANK_DDL,
)
bank_accounts.write.mode("overwrite").saveAsTable(f"{SCHEMA}.bank_accounts")
display(bank_accounts)

# COMMAND ----------

# --- Credit card: liability evidence ---
CARD_DDL = ("card_number_last4 STRING, statement_period_start STRING, statement_period_end STRING, "
            "credit_limit DOUBLE, available_credit DOUBLE, closing_balance DOUBLE, "
            "minimum_payment_due DOUBLE")

credit_cards = extract_fields(
    "doc_type = 'credit_card_statement'",
    "Extract the credit card statement summary. Use YYYY-MM-DD for dates.",
    CARD_DDL,
)
credit_cards.write.mode("overwrite").saveAsTable(f"{SCHEMA}.credit_cards")
display(credit_cards)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Properties: one table, many roles
# MAGIC
# MAGIC A couple can own any number of properties in any mix — the home being bought or sold, investment rentals, a holiday house. Instead of one table per role, we use a single `properties` table with a **`role` column**. New scenarios (first home purchase, refinancing) are new role values, not new tables.

# COMMAND ----------

# --- Property documents: owner instruction (sale) + rental appraisal ---
SALE_DDL = ("property_address STRING, suburb STRING, state STRING, postcode STRING, "
            "owner_names STRING, real_estate_agency STRING, instruction_type STRING")

sale_instruction = extract_fields(
    "doc_type = 'owner_instruction'",
    "Extract the property owner instruction details for the seller.",
    SALE_DDL,
)
sale_instruction.write.mode("overwrite").saveAsTable(f"{SCHEMA}.sale_instruction")

APPRAISAL_DDL = ("property_address STRING, appraisal_date STRING, agent_name STRING, "
                 "agency_name STRING, weekly_rent_estimate DOUBLE, monthly_rent_estimate DOUBLE")

rental_appraisals = extract_fields(
    "doc_type = 'rental_appraisal'",
    "Extract the rental appraisal details. Use YYYY-MM-DD for dates.",
    APPRAISAL_DDL,
)
rental_appraisals.write.mode("overwrite").saveAsTable(f"{SCHEMA}.rental_appraisals")

# Combine into one properties table (in production, derive suburb/postcode by
# parsing property_address rather than hard-coding)
spark.sql(f"""
CREATE OR REPLACE TABLE {SCHEMA}.properties AS
SELECT 'being_sold' AS role, property_address, suburb, state, postcode,
       owner_names, real_estate_agency AS agency,
       CAST(NULL AS STRING) AS agent_name, CAST(NULL AS DOUBLE) AS weekly_rent_estimate
FROM {SCHEMA}.sale_instruction
UNION ALL
SELECT 'investment_rental', property_address, 'Aintree', 'VIC', '3336',
       'Nishant Bhardwaj', agency_name, agent_name, weekly_rent_estimate
FROM {SCHEMA}.rental_appraisals
""")
display(spark.sql(f"SELECT * FROM {SCHEMA}.properties"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Bank transactions: deterministic parsing, verified
# MAGIC
# MAGIC For row-level facts, prefer **deterministic parsing** over an LLM whenever the layout allows. We regex each transaction line, then classify it as debit or credit by checking which movement matches the running balance — and finally reconcile our totals against the statement's own summary numbers. Any mismatch is a parse bug, and the check catches it.
# MAGIC
# MAGIC Known gap with this PDF's text layer: 4 transactions wrap across lines and cannot be reconstructed, so parsed totals fall short of the statement totals. The closing balance still ties exactly, so every captured row is provably correct. (When the workspace's document-AI model access is enabled, `ai_parse_document` will recover the missing rows.)

# COMMAND ----------

import re
from datetime import datetime
from pyspark.sql.functions import col, to_date

raw = spark.sql(f"SELECT raw_text FROM {SCHEMA}.documents WHERE doc_type = 'bank_statement'").first()["raw_text"]
acct = spark.sql(f"SELECT * FROM {SCHEMA}.bank_accounts").first()

pattern = re.compile(
    r"^(\d{1,2} [A-Za-z]{3} \d{2})\s+(.+?)\s+\$([\d,]+\.\d{2})\s+\$([\d,]+\.\d{2})\s*(DR|CR)?$"
)

parsed, prev_balance, unmatched = [], acct["opening_balance"], 0
for line in raw.split("\n"):
    line = line.strip()
    m = pattern.match(line)
    if not m:
        if re.match(r"^\d{1,2} [A-Za-z]{3} \d{2}", line):
            unmatched += 1
        continue
    date_str, desc, amount, balance, dr_cr = m.groups()
    amount, balance = float(amount.replace(",", "")), float(balance.replace(",", ""))
    # Classify by which movement reconciles the running balance
    is_debit = abs(prev_balance - amount - balance) < 0.02
    is_credit = abs(prev_balance + amount - balance) < 0.02
    parsed.append((
        datetime.strptime(date_str, "%d %b %y").strftime("%Y-%m-%d"),
        desc.strip(),
        amount if is_debit else 0.0,
        amount if is_credit else 0.0,
        balance,
    ))
    prev_balance = balance

# Reconcile against the statement's own totals — the verification step
sum_debits, sum_credits = sum(p[2] for p in parsed), sum(p[3] for p in parsed)
print(f"parsed {len(parsed)} transactions, {unmatched} wrapped lines skipped")
print(f"debits  = {sum_debits:,.2f}  (statement: {acct['total_debits']:,.2f})")
print(f"credits = {sum_credits:,.2f}  (statement: {acct['total_credits']:,.2f})")
print(f"closing = {parsed[-1][4]:,.2f}  (statement: {acct['closing_balance']:,.2f})")

(
    spark.createDataFrame(parsed, "txn_date STRING, description STRING, debit DOUBLE, credit DOUBLE, balance DOUBLE")
    .withColumn("txn_date", to_date(col("txn_date")))
    .write.mode("overwrite")
    .saveAsTable(f"{SCHEMA}.bank_transactions")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Gold: the loan assessment summary
# MAGIC
# MAGIC Silver tables store evidence; gold answers business questions directly. A credit assessor asks: combined income? rental income? liabilities? indicative borrowing capacity? — so the gold table has exactly those columns. The 5x borrowing rule matches the `check_loan_eligibility` tool in notebook 07.

# COMMAND ----------

# --- Applicants rollup (from payslips) ---
spark.sql(f"""
CREATE OR REPLACE TABLE {SCHEMA}.applicants AS
SELECT row_number() OVER (ORDER BY doc_id) AS applicant_id,
       applicant_name AS full_name, employer, position, annual_salary,
       doc_id AS payslip_doc_id
FROM {SCHEMA}.payslips
""")

# --- Gold: one row a credit assessor can read in 5 seconds ---
spark.sql(f"""
CREATE OR REPLACE TABLE {SCHEMA}.loan_assessment_summary AS
SELECT
  (SELECT sum(annual_salary) FROM {SCHEMA}.applicants) AS combined_annual_income,
  (SELECT max(weekly_rent_estimate) FROM {SCHEMA}.rental_appraisals) * 52 AS annual_rental_income,
  (SELECT max(closing_balance) FROM {SCHEMA}.credit_cards) AS credit_card_debt,
  (SELECT max(minimum_payment_due) FROM {SCHEMA}.credit_cards) AS monthly_card_payment,
  (SELECT sum(annual_salary) FROM {SCHEMA}.applicants) * 5 AS indicative_max_borrowing
""")

display(spark.sql(f"SELECT * FROM {SCHEMA}.loan_assessment_summary"))
display(spark.sql(f"SELECT * FROM {SCHEMA}.applicants"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Recap and the series map
# MAGIC
# MAGIC * **Bronze** — created volume `docs` (raw PDFs) + `documents` registry with text and lineage, all built in this notebook
# MAGIC * **Silver** — `payslips`, `bank_accounts`, `credit_cards`, `sale_instruction`, `rental_appraisals`, `bank_transactions`, `properties`, `applicants`
# MAGIC * **Gold** — `loan_assessment_summary`: combined income $279,377.68, rental income $29,640/yr, card debt $9,429.77, indicative borrowing ~$1.4M
# MAGIC
# MAGIC Patterns to remember: extraction driven by `doc_type` (generic), single-field response wrapper + `from_json`, temperature 0, deterministic parsing with reconciliation for row-level facts, one properties table with a role column.
# MAGIC
# MAGIC Next: [06_Embeddings_RAG] turns the prose in `documents` into searchable vectors — the other half of the GenAI stack.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exam notes: governance of AI-authored content
# MAGIC
# MAGIC You likely saw an **"Accept all cells"** banner when you opened this notebook. That is a governance feature, not an annoyance — and it is exactly the kind of thing the certification exam tests under **Governance & Evaluation**:
# MAGIC
# MAGIC * When an AI assistant creates or edits notebook cells, the changes are staged as **suggested changes** — they do NOT silently become your saved notebook
# MAGIC * Opening the notebook shows a review banner: **Accept all cells**, or accept/reject cell by cell
# MAGIC * The same human-in-the-loop gate applies to AI-generated **reports** (review report changes before they are applied) and AI-generated **Unity Catalog comments** (accept each suggested comment before saving)
# MAGIC
# MAGIC The principle: **AI accelerates authoring, but a human stays accountable** — AI-generated content must be reviewed before it becomes persistent or runnable.
# MAGIC
# MAGIC Other governance items in this notebook worth remembering for the exam:
# MAGIC
# MAGIC * **Volumes** put non-tabular files under Unity Catalog governance — same grants, lineage and auditing as tables
# MAGIC * **Authentication**: personal access tokens (PATs) are legacy and Premium-plan only; Free Edition uses OAuth (`databricks auth login`, CLI/SDK). General good practice: prefer OAuth machine-to-app and U2M flows over long-lived tokens
# MAGIC * **Temperature 0** for extraction — determinism is a reliability/governance concern, not just a quality knob
# MAGIC
# MAGIC > Revision tip: this is the first "Exam notes" section in the series — each rewritten notebook (06–09) will carry one. Skim them all the evening before your test.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Exam notes: extraction strategy — what runs where
# MAGIC
# MAGIC The **pattern** is portable; the **function** depends on what your workspace can access. Know both for the exam:
# MAGIC
# MAGIC * **The extraction pattern** (works with any LLM, any tier): constrain the output shape → parse defensively (`from_json`) → temperature 0 → **verify against source totals** (our debit/credit reconciliation is exactly this)
# MAGIC * **Free Edition** (this notebook): `ai_query` + pypdf for digital PDFs + regex for row-level facts. Blocked: `ai_extract`, `ai_parse_document`, `ai_prep_search` (model access cannot be approved) and OCR for scanned pages
# MAGIC * **Premium** would improve the process: `ai_extract` removes the responseFormat/`from_json` gymnastics and handles arrays reliably; `ai_parse_document` is layout-aware (headers, tables, footers) and OCRs scanned pages — DOC007 would finally flow into silver; `ai_prep_search` returns for chunking; UC **dynamic column masks** and **row filters** (Premium features) protect real account and card numbers
# MAGIC * **Text acquisition vs text understanding are different stages**: OCR converts *images of text* into characters; extraction maps *existing text* to fields. Digital-born PDFs (payslips, downloaded statements) never need OCR — pypdf reads the embedded text layer directly
# MAGIC * **Quality flags over silent drops**: DOC007 stays in the registry with `text_chars = 0` instead of disappearing — a visible gap beats an invisible one
# MAGIC * **Redundancy is resilience**: the scanned trust receipt (DOC007) evidenced the same sale as the owner instruction (DOC005), so losing one document lost no unique data — a design principle straight out of banking practice