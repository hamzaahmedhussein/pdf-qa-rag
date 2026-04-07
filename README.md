# PDF Q&A: RAG-Powered Document Intelligence

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-Integration-green)](https://python.langchain.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade Retrieval-Augmented Generation (RAG) application that allows users to seamlessly upload PDF documents and extract heavily grounded, hallucination-free answers using natural language.

---

## Key Features

* **Grounded Answers:** Uses strict prompting to explicitly prevent hallucinations.
* **Intelligent Source Citations:** Every answer pinpoints the exact PDF page number it extracted the information from.
* **Faithfulness Verification System:** Runs a parallel LLM check to grade the final answer on whether it hallucinated beyond the context.
* **Persistent Vector Storage:** Incorporates `ChromaDB` with local volume persistence so documents are not re-embedded unnecessarily on reload.
* **Containerized Workflows:** Fully Dockerized for instant 1-click deployments.

---

## System Architecture

The core logic revolves around extracting text, semantically storing it, and retrieving the optimal chunk mappings against the user query.

```text
PDF → Chunking → Embeddings → ChromaDB
                                  ↓
Question → Embedding → Similarity Search → Top 4 Chunks → Gemini Flash LLM → Answer
```

---

## Technology Stack

* **Frontend:** Streamlit
* **Orchestration:** LangChain
* **Vector Database:** ChromaDB
* **Embeddings:** HuggingFace (`all-MiniLM-L6-v2`)
* **LLM Engine:** Google Gemini Flash (`langchain-google-genai`)
* **Containerization:** Docker & Docker Compose

---

## Quick Start

### Running via Docker (Recommended)

Running the application takes seconds using Docker Compose. The `chroma_db` is safely persisted directly to your local file system to prevent data loss upon container exit!

1. **Clone the repository**
   ```bash
   git clone https://github.com/hamzaahmedhussein/pdf-qa-rag.git
   cd pdf-qa-rag
   ```

2. **Configure Environment**
   ```bash
   cp .env.example .env
   # Add your GOOGLE_API_KEY inside the .env file
   ```

3. **Deploy**
   ```bash
   docker-compose up -d
   ```
   *The application will now be securely running at `http://localhost:8502`*

---

## Project Structure

```text
pdf-qa-rag/
├── rag/
│   ├── loader.py        # PDF extraction & cleaning
│   ├── embedder.py      # HuggingFace chunk embeddings & ChromaDB init
│   ├── retriever.py     # Similarity search retrieval methods
│   └── chain.py         # LLM pipeline and Faithfulness checking logic
├── app.py               # Main Streamlit user interface
├── docker-compose.yml   # Container orchestration
├── Dockerfile           # App image definition
└── requirements.txt     # Python dependencies
```

---

## License
This project is licensed under the MIT License - see the LICENSE file for details.
