# RAG System - Free Implementation

This project implements a **Retrieval-Augmented Generation (RAG)** system using local and free models. It allows you to load documents, create a vector store, and query an LLM with document context or fallback to the model's knowledge when no relevant documents are found.

---

## Features

- Load documents from PDFs, text files, or directories.
- Split documents into chunks for efficient retrieval.
- Create and persist a vector store using **Chroma**.
- Use **HuggingFace embeddings** for semantic search.
- Query an **Ollama LLM** with relevant document context.
- Interactive mode for asking questions in real-time.
- Automatically fetch Wikipedia topics as text documents.

---

## Project Structure

```
├── fetch_wikipedia.py   # Fetches text documents from Wikipedia based on predefined topics
├── rag.py               # Main RAG system script to load documents and query the LLM
├── documents/           # Folder containing text documents fetched by fetch_wikipedia.py
├── chroma_db/           # Vector store directory
├── README.md
└── requirements.txt
```

---

## Installation

1. Clone the repository:

```bash
git clone <repo_url>
cd <repo_folder>
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

### Step 1: Fetch Wikipedia documents

```bash
python fetch_wikipedia.py
```

This will fetch the topics defined in the array inside `fetch_wikipedia.py` and save them as text files in the `documents/` folder.

### Step 2: Run the RAG system

```bash
python rag.py
```

The RAG system will:

- Load documents from the `documents/` folder.
- Create or load a vector database.
- Setup the QA chain.
- Enter an interactive mode where you can ask questions.

Type `quit` or `exit` to leave the interactive mode.

---

## Example

```python
from rag import RAGSystem

rag = RAGSystem()
documents = rag.load_documents("./documents", file_type="directory")
rag.create_vectorstore(documents)
rag.setup_qa_chain(k=4)

response = rag.query("What is the main topic of these documents?")
print(response)
```

---

## Dependencies

- Python 3.10+
- LangChain and its community packages
- HuggingFace Transformers
- Chroma for vector storage
- Ollama LLM interface
- Wikipedia API

---

## Notes

- The system uses CPU by default for embeddings.
- You can change models and parameters in the `RAGSystem` initialization.
- Designed to work locally with free/open models.

---

## License

MIT License
