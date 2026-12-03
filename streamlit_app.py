"""
Streamlit frontend for Document Q&A RAG Agent – Recipe Generator
Communicates with the Flask backend via HTTP.
"""

import os
import requests
import streamlit as st
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FLASK_BASE_URL = os.getenv("FLASK_BASE_URL", "http://localhost:5000")

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🍽️ Recipe RAG Agent",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* ---- Global ---- */
    html, body, [class*="css"]  { font-family: 'Segoe UI', system-ui, sans-serif; }

    /* ---- Header banner ---- */
    .banner {
        background: linear-gradient(135deg, #e85d04 0%, #f48c06 60%, #faa307 100%);
        padding: 2rem 2.5rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        color: white;
    }
    .banner h1 { font-size: 2.4rem; margin: 0 0 0.3rem 0; font-weight: 700; }
    .banner p  { font-size: 1.05rem; margin: 0; opacity: 0.92; }

    /* ---- Cards ---- */
    .card {
        background: #fff8f0;
        border: 1px solid #fcd3a2;
        border-radius: 10px;
        padding: 1.2rem 1.5rem;
        margin-bottom: 1rem;
    }
    .card-title { font-weight: 600; font-size: 1rem; color: #9d4201; margin-bottom: 0.4rem; }

    /* ---- Answer box ---- */
    .answer-box {
        background: #fff3e0;
        border-left: 5px solid #e85d04;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        font-size: 1rem;
        line-height: 1.7;
        color: #1f2328;
    }

    /* ---- Source chip ---- */
    .source-chip {
        display: inline-block;
        background: #fce9d2;
        color: #7a3800;
        border-radius: 20px;
        padding: 0.2rem 0.75rem;
        font-size: 0.8rem;
        margin: 0.2rem 0.2rem 0 0;
    }

    /* ---- Chat bubble ---- */
    .user-bubble {
        background: #e85d04;
        color: white;
        border-radius: 14px 14px 2px 14px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        max-width: 75%;
        margin-left: auto;
        font-size: 0.95rem;
    }
    .bot-bubble {
        background: #fff3e0;
        border: 1px solid #fcd3a2;
        border-radius: 14px 14px 14px 2px;
        padding: 0.7rem 1rem;
        margin: 0.4rem 0;
        max-width: 90%;
        font-size: 0.95rem;
        color: #1f2328;
    }

    /* ---- Sidebar tweak ---- */
    section[data-testid="stSidebar"] { background: #fdf4ec; }

    /* ---- Hide Streamlit default header ---- */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state defaults
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []   # list of {"role": "user"|"bot", "text": str}
if "files_processed" not in st.session_state:
    st.session_state.files_processed = []

# ---------------------------------------------------------------------------
# Helper: call Flask
# ---------------------------------------------------------------------------

def flask_upload(files_data: list) -> dict:
    url = f"{FLASK_BASE_URL}/upload"
    file_tuples = [("files", (f["name"], f["bytes"], f["type"])) for f in files_data]
    try:
        resp = requests.post(url, files=file_tuples, timeout=120)
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot reach the Flask server. Make sure it is running on " + FLASK_BASE_URL}
    except Exception as exc:
        return {"error": str(exc)}


def flask_ask(session_id: str, question: str) -> dict:
    url = f"{FLASK_BASE_URL}/ask"
    try:
        resp = requests.post(
            url,
            json={"session_id": session_id, "question": question},
            timeout=120,
        )
        return resp.json()
    except requests.exceptions.ConnectionError:
        return {"error": "Cannot reach the Flask server. Make sure it is running on " + FLASK_BASE_URL}
    except Exception as exc:
        return {"error": str(exc)}


def flask_delete_session(session_id: str) -> dict:
    url = f"{FLASK_BASE_URL}/sessions/{session_id}"
    try:
        resp = requests.delete(url, timeout=15)
        return resp.json()
    except Exception as exc:
        return {"error": str(exc)}


def flask_health() -> bool:
    try:
        resp = requests.get(f"{FLASK_BASE_URL}/health", timeout=5)
        return resp.status_code == 200
    except Exception:
        return False

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🍽️ Recipe RAG Agent")
    st.markdown("---")

    # Backend status
    backend_ok = flask_health()
    if backend_ok:
        st.success("✅ Flask backend: **Online**")
    else:
        st.error("❌ Flask backend: **Offline**\n\nRun `python app.py` to start.")

    st.markdown("---")

    # Upload section
    st.markdown("### 📂 Upload Recipe Documents")
    st.caption("Supported: **PDF**, **TXT**, **DOCX**")

    uploaded_files = st.file_uploader(
        "Drop your recipe files here",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Upload one or more recipe documents. The agent will index them for Q&A.",
    )

    if st.button("🚀 Index Documents", use_container_width=True, disabled=not uploaded_files):
        if not backend_ok:
            st.error("Backend is offline.")
        else:
            with st.spinner("Indexing documents… this may take a moment ⏳"):
                files_data = [
                    {"name": f.name, "bytes": f.read(), "type": f.type or "application/octet-stream"}
                    for f in uploaded_files
                ]
                result = flask_upload(files_data)

            if "error" in result:
                st.error(result["error"])
            else:
                # Clear old session
                if st.session_state.session_id:
                    flask_delete_session(st.session_state.session_id)
                st.session_state.session_id = result["session_id"]
                st.session_state.files_processed = result.get("files_processed", [])
                st.session_state.chat_history = []
                st.success(result.get("message", "Done!"))
                st.info(f"**Session:** `{result['session_id'][:8]}…`\n\n**Files:** {', '.join(result.get('files_processed', []))}\n\n**Chunks indexed:** {result.get('chunks_indexed', 'N/A')}")

    st.markdown("---")

    # Active session info
    if st.session_state.session_id:
        st.markdown("### 📋 Active Session")
        st.code(st.session_state.session_id, language=None)
        for fname in st.session_state.files_processed:
            st.markdown(f"- 📄 `{fname}`")

        if st.button("🗑️ Clear Session", use_container_width=True):
            flask_delete_session(st.session_state.session_id)
            st.session_state.session_id = None
            st.session_state.chat_history = []
            st.session_state.files_processed = []
            st.rerun()
    else:
        st.info("No active session. Upload and index documents to begin.")

    st.markdown("---")
    st.markdown("### 💡 Sample Questions")
    sample_questions = [
        "What ingredients are needed for the chocolate cake?",
        "List all recipes that are vegetarian.",
        "How long does the pasta recipe take to cook?",
        "What is the calorie count for the lasagna?",
        "Give me a recipe for a quick breakfast.",
        "Which recipes require fewer than 30 minutes?",
    ]
    for q in sample_questions:
        if st.button(q, key=f"sq_{q}", use_container_width=True):
            st.session_state["prefill_question"] = q

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------

# Banner
st.markdown(
    """
    <div class="banner">
      <h1>🍽️ Document Q&amp;A RAG Agent</h1>
      <p>Upload your recipe documents and ask anything — ingredients, cooking times, dietary info, and more!</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# How it works
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">📂 1. Upload Documents</div>
          Use the sidebar to upload PDF, TXT, or DOCX recipe files.
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">⚡ 2. Auto-Index</div>
          The RAG pipeline chunks, embeds, and stores your recipes in a vector database.
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        """
        <div class="card">
          <div class="card-title">💬 3. Ask Anything</div>
          Type your question and get precise answers with source references.
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

# Chat area
st.markdown("### 💬 Chat with Your Recipes")

if not st.session_state.session_id:
    st.warning("⬅️ Please upload and index your recipe documents using the sidebar first.")
else:
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="user-bubble">🧑 {msg["text"]}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="bot-bubble">🤖 {msg["text"]}</div>',
                    unsafe_allow_html=True,
                )
                if msg.get("sources"):
                    with st.expander("📚 Source References", expanded=False):
                        for src in msg["sources"]:
                            st.markdown(
                                f"""
                                <div style="margin-bottom:0.75rem;">
                                  <span class="source-chip">📄 {src['source']}</span>
                                  <span class="source-chip">🔖 Page {src['page']}</span>
                                  <br/>
                                  <small style="color:#57606a;">{src['snippet']}…</small>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

    st.markdown("")

    # Input area
    prefill = st.session_state.pop("prefill_question", "")

    with st.form("question_form", clear_on_submit=True):
        question = st.text_input(
            "Ask a question about your recipes:",
            value=prefill,
            placeholder="e.g. What are the ingredients in the pasta recipe?",
        )
        submitted = st.form_submit_button("🔍 Ask", use_container_width=False)

    if submitted and question.strip():
        st.session_state.chat_history.append({"role": "user", "text": question.strip()})

        with st.spinner("Thinking… 🤔"):
            result = flask_ask(st.session_state.session_id, question.strip())

        if "error" in result:
            st.session_state.chat_history.append({
                "role": "bot",
                "text": f"⚠️ Error: {result['error']}",
                "sources": [],
            })
        else:
            st.session_state.chat_history.append({
                "role": "bot",
                "text": result.get("answer", "No answer returned."),
                "sources": result.get("sources", []),
            })

        st.rerun()

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="text-align:center; color:#57606a; font-size:0.82rem; padding: 0.5rem 0 1rem 0;">
        🍽️ Document Q&amp;A RAG Agent for Recipe Generator &nbsp;|&nbsp;
        Built with <strong>Flask</strong> + <strong>LangChain</strong> + <strong>Streamlit</strong>
        &nbsp;|&nbsp; Jayanth D
    </div>
    """,
    unsafe_allow_html=True,
)
