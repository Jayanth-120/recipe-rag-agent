# 🍽️ Document Q&A RAG Agent — Recipe Generator

A full-stack **Retrieval-Augmented Generation (RAG)** web application that lets you upload recipe
documents (PDF / TXT / DOCX) and ask natural-language questions about them.

| Layer | Technology |
|---|---|
| **Backend API** | Python · Flask · LangChain · FAISS · HuggingFace Transformers |
| **Frontend UI** | Streamlit |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` |
| **LLM** | `google/flan-t5-base` (local, no API key needed) |

---

## 📁 Project Structure

```
.
├── app.py              ← Flask REST API (RAG pipeline)
├── streamlit_app.py    ← Streamlit web UI
├── requirements.txt    ← Python dependencies
├── .env.example        ← Environment variable template
├── uploads/            ← Auto-created: uploaded files (per session)
└── vector_stores/      ← Auto-created: FAISS indexes (per session)
```

---

## 🚀 Quick Start

### 1. Clone / open the project

```bash
cd "Adv Gle_Jayanth D_Document Q&A RAG Agent for Recipe Generator"
```

### 2. Create a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⚠️ First run will download ~1 GB of model weights. Subsequent starts are fast.

### 4. Configure environment (optional)

```bash
copy .env.example .env   # Windows
cp  .env.example .env    # macOS/Linux
# Edit .env if you need to change ports
```

### 5. Start the Flask backend

```bash
python app.py
```

Flask will start on **http://localhost:5000**.

### 6. Start the Streamlit frontend (new terminal)

```bash
streamlit run streamlit_app.py
```

Streamlit will open **http://localhost:8501** in your browser.

---

## 🔌 Flask REST API

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Liveness check |
| `POST` | `/upload` | Upload & index documents |
| `POST` | `/ask` | Ask a question |
| `GET` | `/sessions` | List active sessions |
| `DELETE` | `/sessions/<id>` | Delete a session |

### Upload example (curl)

```bash
curl -X POST http://localhost:5000/upload \
     -F "files=@chocolate_cake.pdf" \
     -F "files=@pasta_recipes.txt"
```

Response:
```json
{
  "session_id": "a1b2c3d4-...",
  "files_processed": ["chocolate_cake.pdf", "pasta_recipes.txt"],
  "chunks_indexed": 42,
  "message": "Documents indexed successfully. Ready for Q&A!"
}
```

### Ask example (curl)

```bash
curl -X POST http://localhost:5000/ask \
     -H "Content-Type: application/json" \
     -d '{"session_id": "a1b2c3d4-...", "question": "What ingredients are needed?"}'
```

---

## 🖥️ Streamlit UI Features

- **Sidebar document uploader** — drag & drop multiple files
- **One-click indexing** — calls the Flask `/upload` endpoint
- **Chat interface** — multi-turn Q&A with the indexed documents
- **Source references** — every answer shows the originating document, page, and snippet
- **Sample questions** — click to auto-fill the question box
- **Backend status badge** — live check of Flask health
- **Session management** — clear and re-index at any time

---

## ⚙️ Configuration

| Variable | Default | Description |
|---|---|---|
| `FLASK_PORT` | `5000` | Port Flask listens on |
| `FLASK_DEBUG` | `false` | Enable Flask debug mode |
| `FLASK_BASE_URL` | `http://localhost:5000` | URL Streamlit uses to reach Flask |

---

## 🔄 How RAG Works

```
User uploads PDFs / TXTs / DOCXs
         │
         ▼
   Document Loader (LangChain)
         │
         ▼
   Text Splitter  (512 tokens, 64 overlap)
         │
         ▼
   HuggingFace Embeddings  (all-MiniLM-L6-v2)
         │
         ▼
   FAISS Vector Store
         │
   User asks question
         │
         ▼
   Similarity Search  (top-4 chunks)
         │
         ▼
   Flan-T5 LLM  → Answer + Sources
```

---

## 🛠️ Extending the Project

- **Swap the LLM**: Replace `HuggingFacePipeline` in `app.py` with `ChatOpenAI` and set `OPENAI_API_KEY`.
- **Persistent sessions**: Store `SESSION_STORE` in Redis or save FAISS indexes to disk.
- **Authentication**: Add Flask-Login or JWT middleware.
- **More file types**: Add loaders for `.csv`, `.json`, `.epub` via LangChain community loaders.

---

## 👤 Author

**Jayanth D** — Advanced GLE Project
