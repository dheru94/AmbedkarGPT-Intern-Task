# 🧠 AmbedkarGPT – RAG-Powered Q&A System

AmbedkarGPT is a lightweight **Retrieval-Augmented Generation (RAG)** application built using **LangChain 0.3+**, **ChromaDB**, **HuggingFace embeddings**, and **Ollama (Mistral 7B)**.  
It loads a text file (`speech.txt`), builds a local vector database, retrieves relevant context, and generates accurate answers using a custom LangChain pipeline.

---

## 🚀 Features

- 🔍 RAG-based contextual question answering  
- 📄 Uses `speech.txt` as the knowledge base  
- ⚡ Fast retrieval using ChromaDB (local persistent storage)  
- 🧠 Modern LangChain Runnables + Prompt chaining  
- 🤖 Offline LLM inference with **Ollama**  
- 🔄 Automatically builds or loads vector DB  

---

## 🛠️ Tech Stack

- Python 3.9+  
- LangChain 0.3+  
- langchain-huggingface  
- langchain-ollama  
- ChromaDB  
- Ollama (Mistral 7B)  

---

## 📁 Project Structure

```
project/
│── app.py
│── speech.txt
│── chroma_db/        # auto-generated
│── README.md
└── requirements.txt
```

---

## 🔧 Installation

### 1️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Install & setup Ollama

Download from https://ollama.com

Then pull the model:

```bash
ollama pull mistral:7b
```

---

## ▶️ Run the Application

```bash
python app.py
```

Example:

```
=== AmbedkarGPT Q&A ===
Ask a question:
```

---

## 📚 How It Works

### 1. Load and split text  
`speech.txt` is loaded → split into small chunks using RecursiveCharacterTextSplitter.

### 2. Generate embeddings  
Embeddings created using:  
`sentence-transformers/all-MiniLM-L6-v2`

### 3. Store in ChromaDB  
A persistent vector DB is created at `chroma_db/`.

### 4. Create custom RAG chain  
- Retrieve relevant chunks  
- Format into context  
- Insert into prompt  
- Mistral 7B generates the answer  

### 5. CLI Interaction  
You ask a question → system retrieves context → generates grounded answers.

---

## 🔩 Key Code Components

### Retriever

```python
retriever = vectordb.as_retriever(search_kwargs={"k": 2})
```

### Prompt

```python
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
```

### Custom Runnable Chain

```python
parallel_chain = RunnableParallel({
    'context': RunnableLambda(lambda x: x["question"]) | retriever | RunnableLambda(format_docs),
    'question': RunnableLambda(lambda x: x["question"])
})

main_chain = parallel_chain | prompt | llm
```

---

## 🐛 Troubleshooting

### ⚠️ Error: Model requires more memory

If you see:

```
model requires more system memory than is available
```

Use a smaller model:

```bash
ollama pull llama3.1:8b
ollama pull llama2:7b
```

Update your code:

```python
llm = OllamaLLM(model="llama3.1:8b")
```

---

## 📌 Future Enhancements

- Web UI using Streamlit  
- Multi-file ingestion  
- Source-cited answers  
- Docker containerization  

---

## 🤝 Contributing

Pull requests are welcome.  

---

## 📜 License

MIT License.
