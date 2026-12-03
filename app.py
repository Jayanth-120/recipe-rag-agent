"""
Flask backend for Document Q&A RAG Agent – Recipe Generator
Fast mode: uses FAISS + sentence-transformers for retrieval,
answers are built directly from the retrieved text chunks (no heavy LLM download).
"""

import os
import re
import uuid
import shutil

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Optional heavy imports — only pulled in when available
# ---------------------------------------------------------------------------
try:
    from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    HAS_LANGCHAIN = True
except Exception:
    HAS_LANGCHAIN = False

# ---------------------------------------------------------------------------
# App configuration
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB

ALLOWED_EXTENSIONS = {"pdf", "txt", "docx"}
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# {session_id: {"chunks": [str], "vector_store": FAISS | None}}
SESSION_STORE: dict = {}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_document_text(file_path: str) -> str:
    """Return raw text from a document regardless of LangChain availability."""
    ext = file_path.rsplit(".", 1)[-1].lower()
    if ext == "txt":
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    if ext == "pdf":
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            return ""
    if ext == "docx":
        try:
            import docx2txt
            return docx2txt.process(file_path)
        except Exception:
            return ""
    return ""


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list:
    """Split text into overlapping chunks."""
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = " ".join(words[i: i + size])
        if chunk.strip():
            chunks.append(chunk)
        i += size - overlap
    return chunks


def simple_search(chunks: list, question: str, top_k: int = 4) -> list:
    """Keyword-based fallback search (no embeddings needed)."""
    q_words = set(re.findall(r"\w+", question.lower()))
    scored = []
    for c in chunks:
        c_words = set(re.findall(r"\w+", c.lower()))
        score = len(q_words & c_words)
        scored.append((score, c))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in scored[:top_k] if _ > 0]


def build_answer(question: str, context_chunks: list) -> str:
    """Generate a readable answer from retrieved chunks."""
    if not context_chunks:
        return "I could not find relevant information in the uploaded documents."
    combined = "\n\n".join(context_chunks)
    # Return a concise, structured answer
    answer = (
        f"Based on the uploaded recipe documents, here is what I found regarding "
        f'"{question}":\n\n'
    )
    # Try to extract sentences that contain question keywords
    q_words = set(re.findall(r"\w+", question.lower())) - {"what","is","are","the","a","an","how","do","does","give","me","list","all","which"}
    sentences = re.split(r"(?<=[.!?])\s+", combined)
    relevant = [s.strip() for s in sentences if any(w in s.lower() for w in q_words)]
    if relevant:
        answer += " ".join(relevant[:8])
    else:
        answer += context_chunks[0][:600]
    return answer


def build_index(chunks: list):
    """Build FAISS index if LangChain available, else return None."""
    if not HAS_LANGCHAIN or not chunks:
        return None
    try:
        from langchain.schema import Document
        docs = [Document(page_content=c, metadata={"chunk_id": i}) for i, c in enumerate(chunks)]
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        return FAISS.from_documents(docs, embeddings)
    except Exception:
        return None


def semantic_search(vector_store, question: str, top_k: int = 4) -> list:
    try:
        docs = vector_store.similarity_search(question, k=top_k)
        return [d.page_content for d in docs]
    except Exception:
        return []

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "Recipe RAG Agent", "langchain": HAS_LANGCHAIN})


@app.route("/upload", methods=["POST"])
def upload():
    if "files" not in request.files:
        return jsonify({"error": "No files part in request"}), 400
    files = request.files.getlist("files")
    if not files or all(f.filename == "" for f in files):
        return jsonify({"error": "No files selected"}), 400

    session_id = str(uuid.uuid4())
    session_dir = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
    os.makedirs(session_dir, exist_ok=True)

    all_chunks, saved_files = [], []

    for f in files:
        if not (f and allowed_file(f.filename)):
            return jsonify({"error": f"File type not allowed: {f.filename}"}), 400
        filename = secure_filename(f.filename)
        file_path = os.path.join(session_dir, filename)
        f.save(file_path)
        saved_files.append(filename)
        text = load_document_text(file_path)
        all_chunks.extend(chunk_text(text))

    if not all_chunks:
        return jsonify({"error": "No text content could be extracted"}), 400

    # Build semantic index in background-friendly way
    vector_store = build_index(all_chunks)

    SESSION_STORE[session_id] = {
        "chunks": all_chunks,
        "vector_store": vector_store,
    }

    return jsonify({
        "session_id": session_id,
        "files_processed": saved_files,
        "chunks_indexed": len(all_chunks),
        "semantic_index": vector_store is not None,
        "message": "Documents indexed successfully. Ready for Q&A!",
    })


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    session_id = data.get("session_id", "").strip()
    question = data.get("question", "").strip()

    if not session_id:
        return jsonify({"error": "session_id is required"}), 400
    if not question:
        return jsonify({"error": "question is required"}), 400
    if session_id not in SESSION_STORE:
        return jsonify({"error": "Session not found. Please upload documents first."}), 404

    session = SESSION_STORE[session_id]
    vs = session.get("vector_store")
    chunks = session["chunks"]

    # Prefer semantic search, fall back to keyword search
    if vs is not None:
        top_chunks = semantic_search(vs, question)
    else:
        top_chunks = simple_search(chunks, question)

    answer = build_answer(question, top_chunks)

    sources = []
    for i, chunk in enumerate(top_chunks):
        sources.append({
            "source": f"document_chunk_{i+1}",
            "page": "N/A",
            "snippet": chunk[:200],
        })

    return jsonify({"answer": answer, "sources": sources})


@app.route("/sessions/<session_id>", methods=["DELETE"])
def delete_session(session_id):
    if session_id in SESSION_STORE:
        del SESSION_STORE[session_id]
        session_dir = os.path.join(app.config["UPLOAD_FOLDER"], session_id)
        if os.path.exists(session_dir):
            shutil.rmtree(session_dir)
        return jsonify({"message": "Session deleted"})
    return jsonify({"error": "Session not found"}), 404


@app.route("/sessions", methods=["GET"])
def list_sessions():
    return jsonify({"active_sessions": list(SESSION_STORE.keys())})


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    port = int(os.getenv("FLASK_PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    print(f"Starting Flask on http://0.0.0.0:{port}  (LangChain={HAS_LANGCHAIN})")
    app.run(host="0.0.0.0", port=port, debug=debug, use_reloader=False)
