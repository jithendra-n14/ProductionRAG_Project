from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==========================
# Load All PDFs
# ==========================

pdf_folder = Path("data/pdfs")
pdf_files = list(pdf_folder.glob("*.pdf"))

print(f"\nPDFs Found: {len(pdf_files)}\n")

all_documents = []

for pdf_file in pdf_files:
    print(f"Loading: {pdf_file.name}")

    loader = PyPDFLoader(str(pdf_file))
    documents = loader.load()

    all_documents.extend(documents)

print(f"\nTotal Pages Loaded: {len(all_documents)}")


# ==========================
# Chunk Documents
# ==========================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(all_documents)

print(f"Chunks Created: {len(chunks)}")


# ==========================
# Embeddings
# ==========================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

vector = embeddings.embed_query(
    chunks[0].page_content
)

print(f"\nVector Dimension: {len(vector)}")
print("First 10 values:")
print(vector[:10])


# ==========================
# Create Chroma Vector Store
# ==========================

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)

print("\nVector Store Created Successfully!")
print(f"Stored {len(chunks)} chunks.")


# ==========================
# Debug Information
# ==========================

print("\nFirst Chunk Metadata:")
print(chunks[0].metadata)

print("\nFirst Chunk Preview:")
print(chunks[0].page_content[:300])