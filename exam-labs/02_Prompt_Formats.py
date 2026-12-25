# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 2: Prompts that return an exact format
# MAGIC
# MAGIC You will ask for the same facts in three ways, then test whether a program could read each reply.

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

payslip = "Payslip. Harbour Foods Pty Ltd. Employee: Asha Rao. Gross 4,538.46 for the fortnight. Net 3,420.10."

def is_json(text):
    try:
        json.loads(text); return True
    except Exception:
        return False

vague = ask(f"Get the details from this payslip: {payslip}")
strict = ask(f"""Return only JSON with these keys: employer, gross_pay, tax_file_number.
gross_pay is a number. Use null if a value is missing. No other words.
Example: {{"employer": "Acme", "gross_pay": 1000.0, "tax_file_number": null}}
Payslip: {payslip}""")
schema = ask_struct(f"Extract the payslip fields. Use null if missing. {payslip}", "employer:STRING, gross_pay:DOUBLE, tax_file_number:STRING")

for name, out in [("1. Vague", vague), ("2. Strict, with an example (one-shot)", strict)]:
    print(name, "| can a program read it?", is_json(out)); print(out, "\n")
print("3. Schema enforced (structured output):", schema)

# COMMAND ----------

# MAGIC %md
# MAGIC ## What to notice
# MAGIC - Version 1 reads well for a person but breaks a program.
# MAGIC - Version 2 is usually right, but nothing **forces** it to be.
# MAGIC - Version 3 returns real fields with types. Look at how `ask_struct` in `00_Setup` uses `responseFormat`.
# MAGIC
# MAGIC ## Try it
# MAGIC Remove "Use null if a value is missing" from version 2. Does the model invent a tax file number?
# MAGIC
# MAGIC **For the exam:** “another system must read it” means structured output. Examples in the prompt are called few-shot.
