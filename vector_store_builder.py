import json
from langchain.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

with open("f1_llama_dataset_all_data.json") as f:
    data = json.load(f)

documents = []
for item in data:
    instruction = item.get("instruction", "")
    output = item.get("output", "")
    content = f"Q: {instruction}\nA: {output}"
    documents.append(Document(page_content=content))

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.from_documents(documents, embeddings)
vectorstore.save_local("faiss_index")
