from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFacePipeline, HuggingFaceEmbeddings
from langchain.prompts import PromptTemplate
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from langchain.chains import RetrievalQA
from huggingface_hub import login

login(token="")

class RAG_ChatBot:
    def __init__(self, model_path, vectorstore_path):
        self.model_path = model_path
        self.vectorstore_path = vectorstore_path

    def load_vectorstore(self):
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vectorstore = FAISS.load_local(self.vectorstore_path, embeddings, allow_dangerous_deserialization=True)

    def load_custom_llm(self):
        tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForCausalLM.from_pretrained(self.model_path)
        pipe = pipeline("text-generation", model=model, tokenizer=tokenizer, max_new_tokens=100, temperature=0.1)
        self.llm = HuggingFacePipeline(pipeline=pipe)

    def build_rag_chain(self):
        retriever = self.vectorstore.as_retriever(search_type="similarity", k=1)
        prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""{context}

Q: {question}
A:"""
        )
        self.qa_chain = RetrievalQA.from_chain_type(llm=self.llm, retriever=retriever, chain_type_kwargs={"prompt": prompt_template}, return_source_documents=True)

    def run(self, query):
        result = self.qa_chain.invoke({"query": query})
        raw_output = result["result"]
        cleaned_query = query.strip().rstrip("?").lower()
        blocks = raw_output.strip().split("\n")
        for i in range(len(blocks)):
            if blocks[i].strip().lower().startswith("q:"):
                question_text = blocks[i].strip()[2:].strip().rstrip("?").lower()
                if cleaned_query == question_text and i + 1 < len(blocks):
                    if blocks[i + 1].strip().startswith("A:"):
                        answer = blocks[i + 1].strip().replace("A:", "").strip()
                        print(f"\033[1;32mBot: {answer}\033[0m")
                        return 
    
    def build_rag_agent(self):
        self.load_vectorstore()
        self.load_custom_llm()
        self.build_rag_chain()

chatbot = RAG_ChatBot(model_path='meta-llama/Llama-3.2-1B-Instruct',vectorstore_path='faiss_index')
chatbot.build_rag_agent()
chatbot.run("Give me the qualifying times of Carlos Sainz at the 2019 US Grand Prix")
