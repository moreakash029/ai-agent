# Compliance Verification AI Agent - Proof of Concept (PoC)

## 1. Overview
This Proof of Concept (PoC) aims to automate the compliance verification of financial documents (such as Annual Reports and Consolidated Condensed Financials) against specific regulatory guidelines like SEBI Master Circulars and the MCA Companies Act 2013 (specifically Schedule III Division II).

The system will leverage a **Retrieval-Augmented Generation (RAG)** architecture using Python, LLMs (Large Language Models), and Vector Databases to extract financial data, retrieve the relevant compliance rules, and evaluate whether the provided documents comply with the regulations.

---

## 2. Technology Stack & Python Libraries

To build this PoC, we will use the following Python ecosystem tools:

* **Language/Framework**: Python 3.10+
* **LLM Orchestration**: `langchain` or `llama-index` (for chaining prompts, managing memory, and RAG pipelines)
* **Document Parsing (Financials)**: 
  * `pdfplumber` or `PyMuPDF` (`fitz`) - For text extraction.
  * `camelot-py` or `tabula-py` - For extracting tabular financial data from PDFs.
  * `unstructured` - For parsing complex document layouts.
* **Web Scraping (Regulations)**: `beautifulsoup4`, `requests`, or `selenium` (for fetching SEBI/MCA web pages if not provided as PDFs).
* **Vector Database**: `chromadb` or `faiss-cpu` (for storing and querying text embeddings).
* **Embeddings**: `sentence-transformers` (open-source) or OpenAI Embeddings (`text-embedding-3-small`).
* **LLM Engine**: OpenAI (GPT-4o / GPT-4o-mini), Anthropic (Claude 3.5 Sonnet), or Google (Gemini 1.5 Pro) for reasoning and verification.

---

## 3. High-Level Architecture

The PoC will follow a 4-step architecture:

1. **Knowledge Base Creation (The Regulations)**
   * Scrape and parse the SEBI Master Circulars (e.g., REITs) and MCA Schedule III Division II.
   * Chunk the regulatory text into specific rules/clauses.
   * Generate embeddings and store them in a Vector Database (e.g., ChromaDB).

2. **Document Ingestion (The Financials)**
   * Parse the uploaded Annual Report and Consolidated Financials.
   * Extract both plain text (management discussions, notes) and tabular data (balance sheets, profit/loss statements).
   * Store these in a separate local index or pass them as context.

3. **Compliance Engine (The Agent)**
   * The Agent is fed a list of "Compliance Checks" (derived from the Regulations).
   * For each check, the Agent retrieves the relevant financial data from the ingested documents.
   * The LLM compares the extracted financial data against the specific regulatory rule.

4. **Reporting**
   * The system outputs a structured report (JSON/CSV or Markdown) detailing:
     * **Regulation Clause**
     * **Observation from Document**
     * **Status** (Compliant / Non-Compliant / Not Applicable)
     * **Evidence** (Page number / Snippet)

---

## 4. Step-by-Step Implementation Guide

### Step 1: Set Up the Environment
```bash
pip install langchain langchain-openai chromadb pdfplumber unstructured beautifulsoup4 pydantic
```

### Step 2: Ingest Regulatory Data (SEBI & MCA)
Since the regulations are web links, we need to scrape them or assume they are converted to text files.
```python
import requests
from bs4 import BeautifulSoup
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Example scraping for MCA Schedule III
def fetch_regulation_text(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')
    return soup.get_text(separator='\n', strip=True)

# Note: For complex sites like MCA/SEBI, you might need to download the actual PDFs or use Selenium.
mca_text = fetch_regulation_text("https://www.mca.gov.in/...") 

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
reg_chunks = text_splitter.split_text(mca_text)
```

### Step 3: Setup the Vector Database
Store the regulations so the AI can retrieve specific rules (e.g., "What are the disclosure requirements for REITs?").
```python
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_texts(texts=reg_chunks, embedding=embeddings, collection_name="regulations")
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
```

### Step 4: Parse Financial Documents
Extract text and tables from the Annual Report.
```python
import pdfplumber

def extract_financial_text(pdf_path):
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text += page.extract_text() + "\n"
    return text

annual_report_text = extract_financial_text("Annual_Report.pdf")
```

### Step 5: LLM Verification Engine
Create a structured prompt asking the LLM to verify compliance. We use `pydantic` to force a structured JSON output.

```python
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

# Define expected output structure
class ComplianceResult(BaseModel):
    clause: str = Field(description="The regulatory clause being checked")
    is_compliant: bool = Field(description="True if compliant, False if not")
    evidence: str = Field(description="Text from the financial document supporting the decision")
    reasoning: str = Field(description="Explanation of why it is or isn't compliant")

llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(ComplianceResult)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert financial compliance auditor. Verify if the financial document complies with the given regulation."),
    ("human", "Regulation Rule:\n{regulation}\n\nFinancial Document Excerpt:\n{financial_doc}")
])

chain = prompt | llm

# Example Execution
# 1. We know we want to check Schedule III Division II compliance regarding "Trade Receivables".
rule_query = "What are the disclosure requirements for Trade Receivables under Schedule III Division II?"
relevant_rules = retriever.invoke(rule_query)
rule_text = "\n".join([doc.page_content for doc in relevant_rules])

# 2. Run the chain
result = chain.invoke({
    "regulation": rule_text,
    "financial_doc": annual_report_text # In practice, chunk this or use map-reduce for large docs
})

print(result)
```

---

## 5. Next Steps for PoC Development
To make this PoC functional, we will need to:
1. **Acquire the Data**: Download the sample Annual Report and Financials to local directory.
2. **Refine Parsers**: Financial tables are notoriously hard to parse. We might need `camelot` specifically for the tabular data.
3. **Define Specific Test Cases**: "Focus on Schedule III Division II" -> We need to isolate 3 to 5 specific, measurable rules from this schedule to test against the financials (e.g., *Are tangible and intangible assets listed separately?*).
4. **Build a simple UI (Optional)**: Wrap this Python script in a `Streamlit` app so users can upload PDFs and click "Verify Compliance".
