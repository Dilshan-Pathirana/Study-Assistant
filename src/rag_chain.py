# src/rag_chain.py
import yaml
from sentence_transformers import SentenceTransformer
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama  # Ollama supports LLaMA locally
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.embeddings import SentenceTransformerEmbeddings

# -------------------------------
# 1️⃣ Load config
# -------------------------------
with open("models/config.yaml", "r") as f:
    config = yaml.safe_load(f)

# -------------------------------
# 2️⃣ Embedding model
# -------------------------------
embedding_model = SentenceTransformerEmbeddings(model_name=config["embedding_model"])

# -------------------------------
# 3️⃣ Load FAISS vector store
# -------------------------------
db = FAISS.load_local("index/faiss_index", embeddings=embedding_model)

# -------------------------------
# 4️⃣ Load local LLaMA 3.1 via Ollama
# -------------------------------
llm = Ollama(model=config["llm_model"])  # e.g., "llama-3.1" in Ollama

# -------------------------------
# 5️⃣ Setup conversational memory
# -------------------------------
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

# -------------------------------
# 6️⃣ Build QA chain
# -------------------------------
qa = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=db.as_retriever(search_kwargs={"k": config["retriever_k"]}),
    memory=memory
)

# -------------------------------
# 7️⃣ Function to ask questions
# -------------------------------
def ask_question(query: str):
    return qa({"question": query})["answer"]
