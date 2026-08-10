# 📄 PDF Retrieval-Augmented Generation (RAG) System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-LangChain%20%2F%20LlamaIndex-orange.svg)](https://github.com/sroy3333/rag-pdf-assignment)
[![Vector Store](https://img.shields.io/badge/Vector%20DB-FAISS%20%2F%20Chroma-green.svg)](https://github.com/sroy3333/rag-pdf-assignment)
[![License](https://img.shields.io/badge/License-MIT-brightgreen.svg)](LICENSE)

An end-to-end **Retrieval-Augmented Generation (RAG)** pipeline designed to ingest, parse, embed, and query unstructured PDF documents. This project enables precise, context-aware Question Answering (QA) over single or multi-page PDF documents while minimizing hallucinations through source-grounded retrieval.

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Evaluation & Testing](#-evaluation--testing)
- [Troubleshooting & FAQs](#-troubleshooting--faqs)
- [License](#-license)

---

## 🚀 Overview

Standard Large Language Models (LLMs) often struggle with domain-specific or private documents due to context window limitations and knowledge cutoffs. This project solves that challenge by implementing a robust RAG architecture:

1. **Parsing & Chunking**: Extracting text from target PDF files and breaking it into optimal semantic chunks.
2. **Embedding & Indexing**: Converting text chunks into high-dimensional vector representations and storing them in a vector database.
3. **Retrieval**: Performing semantic similarity search to fetch the top-$K$ most relevant document chunks for a given user prompt.
4. **Generation**: Injecting retrieved context into the LLM prompt to synthesize accurate, verifiable answers with source citations.

---

## ✨ Key Features

- **Document Ingestion**: Efficient PDF text extraction using robust parsers (`PyPDF`, `PDFPlumber`, or `Unstructured`).
- **Semantic Chunking**: Configurable sliding-window text splitting (`chunk_size` and `chunk_overlap`) to maintain context boundaries.
- **Vector Search Integration**: Powered by vector stores like **FAISS** / **ChromaDB** for fast similarity retrieval ($L2$ or Cosine Distance).
- **Context-Aware QA**: Prevents hallucination by enforcing strict source-based answer generation.
- **Citation Tracking**: Returns exact page numbers and snippet sources alongside synthesized answers.
- **Interactive UI / CLI**: Supports command-line evaluation, interactive notebooks, or a lightweight web interface (Streamlit / FastAPI).

---

## 🏗️ System Architecture

┌─────────────────┐       ┌──────────────────┐       ┌─────────────────┐
│   PDF Document  │ ────► │  Text Extraction │ ────► │ Text Chunking   │
└─────────────────┘       └──────────────────┘       └────────┬────────┘
│
▼
┌─────────────────┐       ┌──────────────────┐       ┌─────────────────┐
│   User Query    │       │ Vector Database  │ ◄──── │ Embedding Model │
└────────┬────────┘       │  (FAISS/Chroma)  │       └─────────────────┘
│                └────────┬─────────┘
▼                         │
┌─────────────────┐                │
│ Query Embedding │ ───────────────┘
└────────┬────────┘   Top-K Relevant Chunks
│                     │
└──────────┬──────────┘
▼
┌───────────────────┐       ┌─────────────────┐
│  Prompt Template  │ ────► │    LLM Model    │ ────► Final Answer
│  (Context+Query)  │       │ (OpenAI / HuggingFace) │
└───────────────────┘       └─────────────────┘


---

## 📁 Project Structure

```text
rag-pdf-assignment/
├── data/
│   ├── raw/                 # Input PDF documents
│   └── processed/           # Processed chunks or vector DB stores
├── notebooks/
│   └── rag_pipeline_demo.ipynb   # Interactive exploratory notebook
├── src/
│   ├── __init__.py
│   ├── loader.py            # PDF loading & text extraction module
│   ├── chunker.py           # Text splitting & chunking strategies
│   ├── embeddings.py        # Vector embedding generation wrapper
│   ├── vectorstore.py       # Vector index creation and similarity search
│   └── pipeline.py          # End-to-end RAG orchestrator & LLM interface
├── config/
│   └── config.yaml          # Hyperparameter & pipeline configurations
├── tests/
│   └── test_pipeline.py     # Unit tests for chunking and retrieval
├── .env.example             # Example environment variable file
├── .gitignore               # Standard Git ignore file
├── requirements.txt         # Project dependencies
└── README.md                # Project documentation
⚙️ Prerequisites
Python: 3.9 or higher

API Keys: OpenAI API Key (or HuggingFace Access Token, depending on configured LLM provider)

📥 Installation & Setup
Clone the Repository

Bash
git clone [https://github.com/sroy3333/rag-pdf-assignment.git](https://github.com/sroy3333/rag-pdf-assignment.git)
cd rag-pdf-assignment
Create and Activate a Virtual Environment

Linux / macOS:

Bash
python3 -m venv venv
source venv/bin/activate
Windows:

Bash
python -m venv venv
venv\Scripts\activate
Install Dependencies

Bash
pip install --upgrade pip
pip install -r requirements.txt
Environment Variables Configuration
Copy .env.example to .env and fill in your API credentials:

Bash
cp .env.example .env
Add your keys in .env:

Code snippet
OPENAI_API_KEY="your_openai_api_key_here"
# HUGGINGFACEHUB_API_TOKEN="your_hf_token_here"
🔧 Configuration
Parameters such as chunk length, overlap, embedding models, and LLM temperature can be customized in config/config.yaml or directly in code:

YAML
ingestion:
  chunk_size: 1000
  chunk_overlap: 200

embeddings:
  model_name: "text-embedding-3-small" # or "sentence-transformers/all-MiniLM-L6-v2"

llm:
  model_name: "gpt-4o-mini"
  temperature: 0.1
  max_tokens: 500

retrieval:
  top_k: 4
🖥️ Usage
1. Ingest PDF & Query via Command Line
Place your PDF file inside data/raw/ and run the main script:

Bash
python -m src.pipeline --pdf data/raw/sample_document.pdf --query "What are the main findings in section 3?"
2. Interactive Jupyter Notebook
For an interactive walk-through of each component (chunking, embedding, vector search, generation), launch Jupyter:

Bash
jupyter notebook notebooks/rag_pipeline_demo.ipynb
3. Streamlit Interface (Optional)
If a UI wrapper is included:

Bash
streamlit run app.py
🧪 Evaluation & Testing
Run unit tests to verify the integrity of PDF extraction, chunking logic, and retrieval metrics:

Bash
pytest tests/
Key metrics monitored:

Retrieval Precision / Recall: Degree of relevant context retrieved for target queries.

Context Faithfulness: Verification that output answers are directly backed by the retrieved text snippets.

❓ Troubleshooting & FAQs

📄 License
This repository is released under the MIT License. Feel free to use and adapt this code for personal or commercial projects.
