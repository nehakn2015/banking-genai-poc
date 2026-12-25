# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Lab 6: Getting text out of files
# MAGIC
# MAGIC You will make a digital PDF and a scanned PDF with the same words, then see why one of them looks empty to `pypdf`.

# COMMAND ----------

# MAGIC %pip install -q pypdf reportlab beautifulsoup4 pillow

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_Setup

# COMMAND ----------

import io
from pypdf import PdfReader
from reportlab.pdfgen import canvas
from PIL import Image, ImageDraw, ImageFont
from bs4 import BeautifulSoup

line = "Late payment fee: $35 after 7 days"

buf = io.BytesIO(); c = canvas.Canvas(buf); c.drawString(72, 720, line); c.save()
digital_pdf = buf.getvalue()

img = Image.new("RGB", (1000, 300), "white")
ImageDraw.Draw(img).text((40, 120), line, fill="black", font=ImageFont.load_default(size=40))
buf = io.BytesIO(); img.save(buf, format="PDF")
scanned_pdf = buf.getvalue()

for name, data in [("digital.pdf", digital_pdf), ("scanned.pdf", scanned_pdf)]:
    with open(f"{VOLUME}/{name}", "wb") as f:
        f.write(data)
    text = PdfReader(io.BytesIO(data)).pages[0].extract_text().strip()
    print(name, "| characters found:", len(text), "|", repr(text))

# COMMAND ----------

# MAGIC %md
# MAGIC The scan holds a **picture** of text, so `pypdf` finds nothing. It needs OCR. On Databricks, `ai_parse_document` does that.

# COMMAND ----------

display(spark.sql(f"""
  SELECT path, ai_parse_document(content) AS parsed
  FROM read_files('{VOLUME}/scanned.pdf', format => 'binaryFile')
"""))

# COMMAND ----------

html = "<html><nav>Home | Login</nav><article><h1>Fees</h1><p>The late fee is $35.</p></article></html>"
print("Everything  :", BeautifulSoup(html, "html.parser").get_text(" "))
print("Article only:", BeautifulSoup(html, "html.parser").article.get_text(" "))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Try it
# MAGIC Open the `parsed` result above and find the text inside it.
# MAGIC
# MAGIC **For the exam:** image or scan → `pytesseract` or `ai_parse_document`. HTML → BeautifulSoup. Simple digital PDF → `pypdf`.
