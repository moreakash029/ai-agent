import os # Used to work with files and directories. //
from fpdf import FPDF # To genrate pdf files
from langchain_text_splitters import RecursiveCharacterTextSplitter # Used to split text into smaller chunks. //
from langchain_chroma import Chroma # Used to store and retrieve text embeddings. //
from langchain_huggingface import HuggingFaceEmbeddings # Used to create text embeddings. //
from langchain_ollama import ChatOllama # Used to chat with the LLM. //
from langchain_core.prompts import ChatPromptTemplate # Used to create prompts. //
import pdfplumber

# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
# Set up Local LLM and Embeddings using Ollama
OLLAMA_MODEL = "llama3.1"

SEBI_CIRCULAR_PDF = "circulars/1752236189221.pdf"
ANNUAL_REPORT_PDF = "circulars/Mindspace-Business-Parks-REIT-Annual-Report-2025-26.pdf"

# Initialize Models
# print(f"Initializing HuggingFace Embeddings and Ollama model '{OLLAMA_MODEL}'...")
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def extract_pdf_text(pdf_path, max_pages=None):
    """Extracts text from a PDF document."""
    if not os.path.exists(pdf_path):
        print(f"Error: PDF file not found at {pdf_path}")
        return ""
        
    # print(f"Extracting text from {pdf_path} (max pages: {max_pages if max_pages else 'All'})...")
    text = ""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            pages_to_extract = pdf.pages[:max_pages] if max_pages else pdf.pages
            for i, page in enumerate(pages_to_extract):
                extracted = page.extract_text()
                if extracted:
                    text += extracted + "\n"
        # print(f"Extracted {len(text)} characters.")
        return text
    except Exception as e:
        print(f"Error parsing PDF {pdf_path}: {e}")
        return ""

def create_vector_store(text, collection_name, persist_dir):
    """Splits text and stores it in a Chroma Vector Database."""
    if not text:
        return None
        
    # print(f"Chunking text for {collection_name}...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_text(text)
    
    # print(f"Storing {len(chunks)} chunks in local Vector DB ({collection_name})... This might take a moment with local embeddings.")
    vectorstore = Chroma.from_texts(
        texts=chunks, 
        embedding=embeddings, 
        collection_name=collection_name,
        persist_directory=persist_dir
    )
    return vectorstore

def save_report_to_pdf(report_content, filename="Comprehensive_Compliance_Report.pdf"):
    """Saves the given report text to a plain text PDF file."""
    print(f"Saving report to {filename}...")
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=10)
    
    # Sanitize text to remove unicode characters (like smart quotes) not supported by default PDF fonts
    report_content = report_content.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    text_encoded = report_content.encode('latin-1', 'replace').decode('latin-1')
    
    pdf.multi_cell(0, 8, txt=text_encoded)
    pdf.output(filename)
    print(f"Successfully exported to {filename}")

# ---------------------------------------------------------
# Main Execution Flow
# ---------------------------------------------------------
if __name__ == "__main__":
    # print("--- COMPLIANCE AI AGENT (LOCAL OLLAMA POC) ---\n")
    
    # 1. Read the SEBI Circular (The Rules)
    # print("Step 1: Reading SEBI Circular...")
    sebi_text = extract_pdf_text(SEBI_CIRCULAR_PDF)
    sebi_vstore = create_vector_store(sebi_text, "sebi_rules", "./chroma_db_sebi")
    
    # 2. Read the Annual Report (The Subject)
    # We limit to first 30 pages for the PoC to save time processing locally
    # print("\nStep 2: Reading Annual Report...")
    report_text = extract_pdf_text(ANNUAL_REPORT_PDF)
    report_vstore = create_vector_store(report_text, "annual_report", "./chroma_db_report")
    
    # 3. Cross-Verify 
    # print("\nStep 3: Cross-Verifying...")
    
    # First, let's ask our SEBI DB what the key rules are regarding disclosures
    if sebi_vstore and report_vstore:
        sebi_retriever = sebi_vstore.as_retriever(search_kwargs={"k": 2})
        report_retriever = report_vstore.as_retriever(search_kwargs={"k": 3})
        
        # Dynamically generate rule topics from the SEBI circular
        # print("Dynamically generating rule topics from SEBI circular...")
        topic_prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are a regulatory analyst. Read the circular excerpt and identify the 3 to 4 core compliance or reporting requirements. "
             "Return STRICTLY a list of questions, one on each line. "
             "Example:\nWhat are the disclosure requirements?\nWhat are the valuation guidelines?"
             "Do not include any introductory text or numbers."
            ),
            ("human", "SEBI Circular Excerpt:\n{text}\n\nIdentify the core compliance questions:")
        ])
        
        # We pass the first 6000 characters to get the essence of the circular without exceeding context limits
        topic_chain = topic_prompt | llm
        topic_result = topic_chain.invoke({"text": sebi_text[:6000]})
        
        # Clean and parse the LLM output
        raw_topics = topic_result.content.split('\n')
        if len(raw_topics) == 1 and ',' in raw_topics[0]:
            # Fallback if model uses comma separation
            raw_topics = raw_topics[0].split(',')
            
        rule_topics = [t.strip().strip('"\'*-1234567890. ') for t in raw_topics if len(t.strip()) > 15]
        
        # Fallback in case the LLM fails to generate a proper list
        if not rule_topics:
            print("Failed to parse topics, falling back to defaults.")
            rule_topics = [
                "What are the disclosure requirements for Unitholders or Net Asset Value (NAV)?",
                "What are the compliance requirements for Related Party Transactions?",
                "What are the reporting requirements for Borrowings and Debt?"
            ]
            
        print(f"Generated {len(rule_topics)} topics to check:")
        for rt in rule_topics:
            print(f"- {rt}")
        
        full_report_output = "--- COMPREHENSIVE COMPLIANCE VERIFICATION REPORT ---\n\n"
        
        # Define the Prompt once
        prompt = ChatPromptTemplate.from_messages([
            ("system", 
             "You are an expert financial compliance auditor. Your task is to explain compliance discrepancies in simple, easy-to-understand language. "
             "Compare the provided Annual Report Excerpt against the SEBI Regulation Rule. "
             "Always structure your final response to include a table with these exact columns:\n"
             "| SEBI Rule | Annual Report Content | Compliance Status | Discrepancy Details |\n"
             "|---|---|---|---|\n\n"
             "Before the table, provide a brief, clear summary of whether the document is compliant or not and why."
            ),
            ("human", "SEBI Regulation Rule:\n{regulation}\n\nAnnual Report Excerpt:\n{financial_doc}\n\nAnalyze the compliance and provide the required summary and table.")
        ])
        chain = prompt | llm
        
        for rule_topic in rule_topics:
            # print(f"\n=======================================================")
            # print(f"Checking Rule: '{rule_topic}'")
            # print(f"=======================================================")
            
            # Get the actual rule text from SEBI circular
            relevant_rules_docs = sebi_retriever.invoke(rule_topic)
            rule_text = "\n".join([doc.page_content for doc in relevant_rules_docs])
            
            # Now get the relevant section from the Annual Report
            relevant_report_docs = report_retriever.invoke(rule_topic)
            financial_doc = "\n".join([doc.page_content for doc in relevant_report_docs])
            
            # print("Running Local LLM Analysis...")
            result = chain.invoke({
                "regulation": rule_text,
                "financial_doc": financial_doc
            })
            
            # print("\nResult:")
            # print(result.content)
            
            # Append to the full PDF report
            full_report_output += f"RULE CHECKED: {rule_topic}\n"
            full_report_output += f"RESULT:\n{result.content}\n"
            full_report_output += "-" * 50 + "\n\n"
        
        # Export to PDF at the very end
        save_report_to_pdf(full_report_output, filename="Comprehensive_Compliance_Report.pdf")
        
        # Also export to Markdown so the user can easily read tables in their IDE
        with open("Comprehensive_Compliance_Report.md", "w") as f:
            f.write(full_report_output)
        print("Successfully exported to Comprehensive_Compliance_Report.md")
