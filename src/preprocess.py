from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
import json

# Load base book
loader = PyPDFLoader("data/base_book.pdf")
docs = loader.load()

# Split into training chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# Convert to JSONL for fine-tuning (prompt/response pairs)
data = []
for c in chunks:
    data.append({
        "instruction": "Summarize this passage for study:",
        "input": c.page_content,
        "output": c.page_content[:300]  # Simple placeholder output
    })

with open("data/book_dataset.jsonl", "w", encoding="utf-8") as f:
    for d in data:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")

print(f"✅ Created dataset with {len(data)} samples for fine-tuning.")
