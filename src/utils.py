import os
from langchain_community.document_loaders import PyPDFLoader
from pptx import Presentation
from bs4 import BeautifulSoup
import requests
from langchain.docstore.document import Document

def load_pdfs(folder="data/"):
    docs = []
    for f in os.listdir(folder):
        if f.endswith(".pdf"):
            loader = PyPDFLoader(os.path.join(folder, f))
            docs.extend(loader.load())
    return docs

def load_pptx(file_path):
    prs = Presentation(file_path)
    docs = []
    for slide in prs.slides:
        text = ""
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + " "
        docs.append(Document(page_content=text))
    return docs

def load_websites(file_path="data/websites.txt"):
    docs = []
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            urls = f.readlines()
        for url in urls:
            try:
                html = requests.get(url.strip()).text
                text = BeautifulSoup(html, "html.parser").get_text()
                docs.append(Document(page_content=text))
            except:
                pass
    return docs
