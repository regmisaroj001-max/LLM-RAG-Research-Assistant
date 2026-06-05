# LLM-RAG-Research-Assistant

This project is my attempt to build a Retrieval-Augmented Generation (RAG) system from scratch while learning how modern AI assistants work behind the scenes.

Instead of relying entirely on frameworks, I wanted to understand each step of the pipeline, including document processing, chunking, embeddings, vector databases, retrieval, prompt augmentation, and LLM-based answer generation.

The application allows users to upload a PDF document and ask questions about its contents. Relevant sections of the document are retrieved using semantic search and provided to a local Llama 3 model to generate grounded answers.

## What I Have Built So Far

* PDF text extraction
* Text chunking with overlap
* Sentence Transformer embeddings
* ChromaDB vector storage
* Semantic similarity search
* Retrieval-Augmented Generation (RAG) pipeline
* Local Llama 3 integration using Ollama
* Streamlit user interface

## How It Works

1. A PDF document is uploaded.
2. The document text is extracted and split into chunks.
3. Each chunk is converted into an embedding vector.
4. The embeddings are stored in a vector database.
5. When a user asks a question, the question is embedded using the same embedding model.
6. Similar chunks are retrieved from the vector database.
7. The retrieved context and user question are sent to Llama 3.
8. Llama 3 generates an answer based on the retrieved information.

## Tech Stack

* Python
* Ollama
* Llama 3
* ChromaDB
* Sentence Transformers
* Streamlit
* PyPDF
* LangChain Text Splitters

## Project Structure

```text
LLM_RAG_Research_Assistant/

├── app/
│   ├── retrieval_test.py
│   ├── rag_pipeline.py
│   └── streamlit_app.py
│
├── data/
├── experiments/
├── requirements.txt
└── README.md
```

## Running the Project

Install the required packages:

```bash
pip install -r requirements.txt
```

Make sure Ollama is installed and Llama 3 is available:

```bash
ollama run llama3
```

Launch the application:

```bash
streamlit run app/streamlit_app.py
```

## What I'm Learning Through This Project

This project is helping me understand:

* Tokenization
* Transformer embeddings
* Vector databases
* Semantic search
* Retrieval-Augmented Generation (RAG)
* Local LLM deployment
* AI system architecture
* Frontend and backend integration for AI applications

## Future Improvements

Some features I plan to add next:

* Persistent vector database
* Multi-PDF support
* Chat history and memory
* Source citations
* Streaming responses
* Hybrid retrieval
* Reranking
* FastAPI deployment

## Current Status

 Work in Progress

The project is being built step by step as a learning journey to better understand how modern AI assistants and RAG systems work.
