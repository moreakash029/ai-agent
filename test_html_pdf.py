import markdown
from fpdf import FPDF

md_text = """
# Test
This is a table:

| Header 1 | Header 2 |
| -------- | -------- |
| Cell 1   | Cell 2   |
| Cell 3   | Cell 4   |
"""
html = markdown.markdown(md_text, extensions=['tables'])

pdf = FPDF()
pdf.add_page()
pdf.set_font("Courier", size=10)
pdf.write_html(html)
pdf.output("test_table.pdf")
