# CourseMateAI RAG

A Retrieval-Augmented Generation (RAG) study assistant built with Python, LangChain, ChromaDB, Google Gemini embeddings, Groq LLMs, and Streamlit.

It provides both a **Bring-Your-Own-Key (BYOK) Streamlit web UI** for interactive document Q&A over uploaded `.pdf` and `.txt` files and a **persistent CLI pipeline** for indexing and querying local course notes.

---

## Key Features

- **Format-Aware Document Ingestion (`app.py`)**: Automatically selects the loader and text splitter based on the uploaded file type:
  - `.pdf` → `PyPDFLoader` + `RecursiveCharacterTextSplitter` (`chunk_size=1000`, `chunk_overlap=100`)
  - `.txt` → `TextLoader` (with encoding auto-detection) + `TokenTextSplitter` (`tiktoken`, `chunk_size=300`, `chunk_overlap=40`)
- **MMR Retrieval**: Uses Maximal Marginal Relevance (`search_type="mmr"`, `k=4`, `fetch_k=10`, `lambda_mult=0.5`) to balance query relevance with result diversity.
- **Decoupled Embedding & Chat Providers**: Uses Google Gemini (`models/gemini-embedding-001`) for dense embeddings and Groq (`openai/gpt-oss-20b`, `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`) for answer generation.
- **Session-Isolated Vector Store**: Indexes uploaded files into an isolated in-memory `chromadb.EphemeralClient()` collection per session in Streamlit, while supporting disk-persisted Chroma (`./chroma-db`) in the CLI workflow.
- **Grounded Prompts & Source Inspection**: Prompts the LLM to answer strictly from retrieved context and displays retrieved chunks with `[source, p. N]` provenance in an expandable UI panel.

---

## Project Structure

```text
05_CourseMateAI_RAG/
├── app.py                  # Streamlit BYOK web interface (PDF & TXT upload + Q&A)
├── create_db.py            # Offline PDF ingestion script -> persists to ./chroma-db
├── main.py                 # Interactive CLI Q&A loop over ./chroma-db
├── requirements.txt        # Python dependencies
├── .env.example            # Example environment variables for CLI scripts
├── document_loaders/       # Loader experiments (PDF, TXT, Web) + sample notes
├── text_splitters/         # Chunking experiments (Character, Recursive, Token/tiktoken)
├── vector_store/           # Chroma vector store & similarity search experiments
└── retrievers/             # Retriever experiments (MMR, MultiQueryRetriever, Arxiv)
```

---

## Architecture Overview

### 1. Streamlit Web UI (`app.py`)
1. User enters their **Google Gemini API key** (for embeddings) and **Groq API key** (for chat) in the sidebar.
2. User uploads one or more `.pdf` / `.txt` files.
3. Each file is routed to its matching loader and splitter, normalized with its original filename in `metadata["source"]`, and embedded into a fresh in-memory Chroma collection.
4. User questions trigger MMR retrieval; retrieved chunks are formatted with `[source, p. N]` headers, passed into `ChatPromptTemplate`, and answered by `ChatGroq` alongside an expandable **Retrieved Context** view.

### 2. Persistent CLI Pipeline (`create_db.py` → `main.py`)
1. `create_db.py` loads `document_loaders/notes.pdf`, splits it into chunks, and stores embeddings in `./chroma-db` (`collection_name="chunks"`).
2. `main.py` loads the persisted collection and runs an interactive terminal Q&A loop using MMR retrieval and `ChatGroq`.

---

## Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/pranavamrutkar9/course-mate-rag.git
cd course-mate-rag
```

### 2. Create and activate a virtual environment
```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Usage

### Option A: Run the Streamlit Web UI (Recommended)
```bash
streamlit run app.py
```
1. Enter your **Google Gemini API Key** and **Groq API Key** in the sidebar.
2. Upload `.pdf` or `.txt` files and click **Process & Index Files**.
3. Ask questions in the chat input and inspect retrieved chunks under **Retrieved Context**.

### Option B: Run the CLI Pipeline
1. Create a `.env` file from the template and add your keys:
   ```bash
   cp .env.example .env
   ```
2. Build the local Chroma index:
   ```bash
   python create_db.py
   ```
3. Start the CLI Q&A session (enter `0` to exit):
   ```bash
   python main.py
   ```

---

## Tech Stack

- **Framework**: LangChain (`langchain`, `langchain-core`, `langchain-text-splitters`, `langchain-community`, `langchain-classic`)
- **Embeddings**: `langchain-google-genai` (`models/gemini-embedding-001`)
- **LLM Inference**: `langchain-groq` (`openai/gpt-oss-20b`, Llama 3.3 / 3.1)
- **Vector Database**: `langchain-chroma`, `chromadb`
- **Document Parsing & Tokenization**: `pypdf`, `tiktoken`, `beautifulsoup4`
- **UI & Environment**: `streamlit`, `python-dotenv`
