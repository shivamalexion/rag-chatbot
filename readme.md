# 📚 RAG Chatbot with Gradio

This project is a **Retrieval-Augmented Generation (RAG) chatbot** built with **LangChain, SQLite, ChromaDB, and local LLMs (GGUF format via Llama.cpp)**.  
It allows you to query **PDF documents (text + tables)** and receive structured answers in **paragraphs, lists, or tables**.

The chatbot works fully **offline**:

- Extracts **text and tables** from PDFs.
- Stores **tables in SQLite** and **text embeddings in ChromaDB**.
- Uses a **local GGUF LLM** for natural language responses.
- Provides a **Gradio web interface** for interactive chat.

---

## 🚀 Setup Instructions

Follow these steps to set up and run the chatbot:

### 1️⃣ Clone the repository and create a virtual environment

````bash
git clone https://github.com/your-username/rag-chatbot.git
cd rag-chatbot


### 2️⃣ Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate (To activate the venv)


### 3️⃣ Install dependencies
pip install -r requirements.txt


### 4️⃣ Download a GGUF model

Download a quantized LLM in .gguf format (example: Mistral-7B-Instruct Q4_K_M).
Place it inside a folder called model/
eg: rag-chatbot/
├── model/
│   └── mistral-7b-instruct-v0.2.Q4_K_M.gguf


### 5️⃣ Add your PDF documents
Place your PDF files inside the docs/ folder.
eg: rag-chatbot/
├── docs/
│   ├── file1.pdf
│   ├── file2.pdf


### 6️⃣ Index the documents
Run the indexing script to process PDFs: extract text + tables, and store them into SQLite + ChromaDB.

```bash
python index1.py

### 7️⃣ Start the chatbot
Launch the chatbot with Gradio:

```bash
python model2.py
````
