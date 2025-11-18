from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

from langchain_core.runnables import RunnableLambda, RunnableParallel


import os

SPEECH_FILE = "speech.txt"
DB_DIR = "chroma_db"

def build_vector_db():
    # print("Loading speech.txt...")
    loader = TextLoader(SPEECH_FILE, encoding="utf-8")
    docs = loader.load()

    # print("Splitting into chunks...")
    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
    chunks = splitter.split_documents(docs)

    # print(" Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # print(" Building Chroma DB...")
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=DB_DIR)
    print("[+] Vector DB saved.")
    return vectordb


def load_vector_db():
    print("gogoggoo")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectordb = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    return vectordb

def format_docs(retriever_docs):
    context_text = "\n\n".join(doc.page_content for doc in retriever_docs)
    return context_text

def create_qa_system():
    
    if not DB_DIR:
        vectordb = build_vector_db()
    
    else:
        vectordb = load_vector_db()

    retriever = vectordb.as_retriever(search_kwargs={"k": 2})
    
    
    prompt = PromptTemplate(
    
    template="""
     You are an assistant answering questions using the following context.

    Context:
    {context}

    Question:
    {question}

    Answer:""",
    input_variables=["context", "question"],
)
    

    llm = OllamaLLM(model="mistral:7b")
    
    parallel_chain = RunnableParallel({
    'context': RunnableLambda(lambda x: x["question"]) | retriever | RunnableLambda(format_docs),
    'question': RunnableLambda(lambda x: x["question"])
        })
    
    main_chain = parallel_chain | prompt | llm


    return main_chain


def main():
    print("=== AmbedkarGPT Q&A ===")
    qa = create_qa_system()

    while True:
        question = input("\nAsk a question (or type 'exit'): ").strip()
        if question.lower() == "exit":
            break

        answer = qa.invoke({"question": question})
        print("\nAnswer:", answer)


if __name__ == "__main__":
    main()