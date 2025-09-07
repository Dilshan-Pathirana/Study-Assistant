# src/ingest.py
from utils import load_pdfs, load_pptx, load_websites
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from sentence_transformers import SentenceTransformer
import yaml, os

# -------------------------------
# 1️⃣ Load config
# -------------------------------
with open("models/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# -------------------------------
# 2️⃣ Embedding model
# -------------------------------
embed_model = SentenceTransformer(config["embedding_model"])

# -------------------------------
# 3️⃣ Load documents
# -------------------------------
docs = []
docs.extend(load_pdfs("data/"))
for f in os.listdir("data/"):
    if f.endswith(".pptx"):
        docs.extend(load_pptx(os.path.join("data/", f)))
docs.extend(load_websites("data/websites.txt"))

# -------------------------------from utils import load_pdfs, load_pptx, load_websites
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain.embeddings import SentenceTransformerEmbeddings
import yaml, os

# Load config
with open("models/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Use LangChain wrapper for SentenceTransformer
embed_model = SentenceTransformerEmbeddings(model_name=config["embedding_model"])

# Load documents
docs = []
docs.extend(load_pdfs("data/"))
for f in os.listdir("data/"):
    if f.endswith(".pptx"):
        docs.extend(load_pptx(os.path.join("data/", f)))
docs.extend(load_websites("data/websites.txt"))

# Split documents
splitter = RecursiveCharacterTextSplitter(
    chunk_size=config["chunk_size"],
    chunk_overlap=config["chunk_overlap"]
)
chunks = splitter.split_documents(docs)

# Build FAISS index
db = FAISS.from_documents(chunks, embed_model)
db.save_local("index/faiss_index")

print(f"✅ RAG index built with {len(chunks)} chunks.")

# 4️⃣ Split documents into chunks
# -------------------------------
splitter = RecursiveCharacterTextSplitter(
    chunk_size=config["chunk_size"],
    chunk_overlap=config["chunk_overlap"]
)
chunks = splitter.split_documents(docs)

# -------------------------------
# 5️⃣ Build FAISS index
# -------------------------------
texts = [c.page_content for c in chunks]
db = FAISS.from_documents(chunks, embed_model)
db.save_local("index/faiss_index")

print(f"✅ RAG index built with {len(chunks)} chunks.")
