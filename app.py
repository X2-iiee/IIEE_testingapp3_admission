import os
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

import streamlit as st
import numpy as np
import faiss
import fitz  # PyMuPDF
from docx import Document
from sentence_transformers import SentenceTransformer
from groq import Groq


# ============================================================
# IIEE-PCSIR ADMISSION ASSISTANT
# ============================================================
APP_TITLE = "IIEE-PCSIR | Admission Information Assistant"
DATA_DIR = Path(".iiee_data")
UPLOAD_DIR = DATA_DIR / "uploaded_documents"
INDEX_FILE = DATA_DIR / "admission_faiss.index"
CHUNKS_FILE = DATA_DIR / "chunks.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180
TOP_K = 5

# Only working, non-Llama Groq models are offered in the sidebar.
GROQ_MODELS = {
    "GPT-OSS 120B (Groq)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (Groq)": "openai/gpt-oss-20b",
    "Qwen 3.8 27B (Groq)": "qwen/qwen3.8-27b",
}


# --------------------------- Page setup ---------------------------
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #f4f8fc 0%, #eef4f7 100%); }

    [data-testid="stSidebar"] { background: #102a43; }
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] small {
        color: #f4f8fb !important;
    }

    /* Dropdown field: white background with dark selected text. */
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #ffffff !important;
        border: 2px solid #7dd3fc !important;
        border-radius: 9px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] input,
    [data-testid="stSidebar"] [data-baseweb="select"] div,
    [data-testid="stSidebar"] [data-baseweb="select"] span {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] svg {
        fill: #102a43 !important;
    }

    /* Dropdown choices and highlighted/selected choice. */
    [data-baseweb="popover"] [role="option"] {
        background: #ffffff !important;
        color: #102a43 !important;
    }
    [data-baseweb="popover"] [role="option"] * {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
    }
    [data-baseweb="popover"] [role="option"][aria-selected="true"] {
        background: #dbeafe !important;
        color: #075985 !important;
        font-weight: 700 !important;
    }

    /* File uploader panel and its text. */
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section {
        background: #ffffff !important;
        border: 2px dashed #38bdf8 !important;
        border-radius: 12px !important;
        padding: 12px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section,
    [data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
        color: #102a43 !important;
        -webkit-text-fill-color: #102a43 !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] button {
        background: #087e8b !important;
        color: #ffffff !important;
        border: 1px solid #087e8b !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    [data-testid="stSidebar"] div.stButton > button {
        background: #087e8b !important;
        color: #ffffff !important;
        border: 1px solid #38bdf8 !important;
        border-radius: 10px !important;
    }
    [data-testid="stSidebar"] div.stButton > button * {
        color: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }

    .hero {
        padding: 1.5rem 1.7rem;
        border-radius: 18px;
        background: linear-gradient(115deg, #102a43, #176b87);
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(16,42,67,.15);
    }
    .hero h1 { color: white; margin: 0; font-size: 2rem; }
    .hero p { color: #e6f4f7; margin: .45rem 0 0 0; }
    .info-card {
        background: white;
        border: 1px solid #d9e5ec;
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 3px 12px rgba(16,42,67,.05);
    }
    .small-muted { color: #627d98; font-size: .88rem; }
    div.stButton > button[kind="primary"] {
        background: #087e8b;
        border-color: #087e8b;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------- Helpers ---------------------------
def get_secret(name: str) -> Optional[str]:
    """Read a key from Streamlit secrets first, then environment variables."""
    try:
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        pass
    value = os.getenv(name)
    return value.strip() if value else None


def ensure_dirs() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return cleaned or "uploaded_document"


def extract_year(text: str, filename: str) -> str:
    match = re.search(r"\b(19\d{2}|20\d{2})\b", filename + "\n" + text[:5000])
    return match.group(1) if match else "Not stated"


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                      overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Character-based chunking with overlap; keeps the original extracted wording."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            # Prefer a paragraph or sentence boundary near the chunk limit.
            boundary = max(text.rfind("\n", start, end),
                           text.rfind(". ", start, end),
                           text.rfind("; ", start, end))
            if boundary > start + int(chunk_size * 0.60):
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def extract_pdf(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    records = []
    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    full_text = "\n".join(page.get_text("text") for page in pdf)
    year = extract_year(full_text, filename)
    for page_number, page in enumerate(pdf, start=1):
        page_text = page.get_text("text").strip()
        if page_text:
            records.append({
                "text": page_text,
                "page": page_number,
                "section": "Page content",
                "year": year,
                "document": filename,
            })
    pdf.close()
    return records


def extract_docx(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    from io import BytesIO
    doc = Document(BytesIO(file_bytes))
    paragraphs = []
    current_heading = "General content"
    for paragraph in doc.paragraphs:
        value = paragraph.text.strip()
        if not value:
            continue
        style_name = getattr(paragraph.style, "name", "") or ""
        if style_name.lower().startswith("heading"):
            current_heading = value
        paragraphs.append((value, current_heading))
    full_text = "\n".join(p[0] for p in paragraphs)
    year = extract_year(full_text, filename)
    # DOCX does not reliably store rendered page numbers. We preserve section/heading instead.
    return [
        {"text": value, "page": "Not available (DOCX)", "section": heading,
         "year": year, "document": filename}
        for value, heading in paragraphs
    ]


def extract_txt(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    text = file_bytes.decode("utf-8", errors="replace")
    year = extract_year(text, filename)
    records = []
    current_heading = "General content"
    for line in text.splitlines():
        value = line.strip()
        if not value:
            continue
        # A simple heading heuristic for plain-text documents.
        if len(value) < 100 and (
            value.isupper() or value.lower().startswith(
                ("chapter ", "section ", "heading ", "admission ", "eligibility ")
            )
        ):
            current_heading = value
        records.append({
            "text": value,
            "page": "Not available (TXT)",
            "section": current_heading,
            "year": year,
            "document": filename,
        })
    return records


def extract_document(file_bytes: bytes, filename: str) -> List[Dict[str, Any]]:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(file_bytes, filename)
    if suffix == ".docx":
        return extract_docx(file_bytes, filename)
    if suffix == ".txt":
        return extract_txt(file_bytes, filename)
    raise ValueError(f"Unsupported file type: {suffix}. Upload PDF, DOCX or TXT.")


def records_to_chunks(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    result = []
    for record in records:
        for chunk in split_into_chunks(record["text"]):
            result.append({
                "text": chunk,
                "document": record["document"],
                "page": record["page"],
                "year": record["year"],
                "section": record["section"],
            })
    return result


@st.cache_resource(show_spinner="Loading the local embedding model (first run may take a few minutes)...")
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def create_faiss_index(chunks: List[Dict[str, Any]]):
    model = load_embedding_model()
    texts = [item["text"] for item in chunks]
    vectors = model.encode(
        texts, convert_to_numpy=True, normalize_embeddings=True,
        show_progress_bar=False
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_knowledge_base(index, chunks, fingerprint: str, filenames: List[str]) -> None:
    ensure_dirs()
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    MANIFEST_FILE.write_text(json.dumps({
        "fingerprint": fingerprint,
        "filenames": filenames,
        "chunk_count": len(chunks),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "embedding_model": EMBEDDING_MODEL_NAME,
    }, ensure_ascii=False, indent=2), encoding="utf-8")


def load_knowledge_base():
    if not (INDEX_FILE.exists() and CHUNKS_FILE.exists() and MANIFEST_FILE.exists()):
        return None
    try:
        index = faiss.read_index(str(INDEX_FILE))
        chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        return index, chunks, manifest
    except Exception:
        return None


def retrieve(query: str, index, chunks: List[Dict[str, Any]],
             selected_document: str, selected_section: str, top_k: int = TOP_K):
    model = load_embedding_model()
    query_vector = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    # Fetch a wider candidate pool, then apply the sidebar filters.
    candidate_count = min(max(top_k * 8, 30), len(chunks))
    scores, ids = index.search(query_vector, candidate_count)
    matches = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        item = chunks[int(idx)].copy()
        if selected_document != "All documents" and item["document"] != selected_document:
            continue
        if selected_section != "All sections/headings" and item["section"] != selected_section:
            continue
        item["score"] = float(score)
        matches.append(item)
        if len(matches) >= top_k:
            break
    return matches


def generate_answer(question: str, matches: List[Dict[str, Any]],
                    model_id: str, api_key: str) -> str:
    context_blocks = []
    for i, item in enumerate(matches, start=1):
        context_blocks.append(
            f"[SOURCE {i}]\n"
            f"Document: {item['document']}\n"
            f"Page: {item['page']}\n"
            f"Section/heading: {item['section']}\n"
            f"Year: {item['year']}\n"
            f"Exact extracted text:\n{item['text']}"
        )
    context = "\n\n".join(context_blocks)
    system_prompt = (
        "You are the admission information assistant for IIEE-PCSIR. "
        "Answer only from the supplied uploaded-document context. Do not invent dates, "
        "fees, eligibility rules, deadlines, programs, contacts, or policies. If the "
        "documents do not contain the answer, clearly say that the uploaded documents "
        "do not provide this information and advise the user to contact the university "
        "admission office for confirmation. Be clear, polite, and helpful. "
        "When possible, mention the source document and section/page in the answer. "
        "Do not claim to be an official university representative."
    )
    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"UPLOADED DOCUMENT EXTRACTS:\n{context}\n\n"
        "Write a concise, well-organized answer based only on these extracts. "
        "If information is missing or contradictory, state that clearly."
    )

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1200,
    )
    return response.choices[0].message.content or "No answer was returned."


def clear_knowledge_base() -> None:
    for path in [INDEX_FILE, CHUNKS_FILE, MANIFEST_FILE]:
        if path.exists():
            path.unlink()
    if UPLOAD_DIR.exists():
        for path in UPLOAD_DIR.iterdir():
            if path.is_file():
                path.unlink()


# --------------------------- Sidebar ---------------------------
ensure_dirs()
st.sidebar.markdown("## 🎓 IIEE-PCSIR")
st.sidebar.caption("Admission Assistant Control Panel")

st.sidebar.markdown("### 1. Upload admission documents")
uploaded_files = st.sidebar.file_uploader(
    "Upload one or multiple files",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    help="Supported formats: PDF, Word DOCX and TXT."
)

if uploaded_files:
    st.sidebar.caption(f"{len(uploaded_files)} file(s) selected.")
    if st.sidebar.button("📚 Analyze / Update documents", type="primary", use_container_width=True):
        with st.spinner("Extracting text, creating chunks and building the FAISS index..."):
            try:
                all_chunks = []
                hashes = []
                filenames = []
                for uploaded in uploaded_files:
                    raw = uploaded.getvalue()
                    digest = sha256_bytes(raw)
                    hashes.append((uploaded.name, digest))
                    filenames.append(uploaded.name)
                    # Store original uploads so the knowledge base has a local copy.
                    stored_name = f"{digest[:12]}_{safe_filename(uploaded.name)}"
                    (UPLOAD_DIR / stored_name).write_bytes(raw)
                    extracted = extract_document(raw, uploaded.name)
                    all_chunks.extend(records_to_chunks(extracted))

                fingerprint = hashlib.sha256(
                    json.dumps(sorted(hashes), ensure_ascii=False).encode("utf-8")
                ).hexdigest()

                existing = load_knowledge_base()
                if existing and existing[2].get("fingerprint") == fingerprint:
                    st.session_state["kb"] = existing
                    st.sidebar.success("These documents are already indexed. Reusing saved FAISS index.")
                else:
                    if not all_chunks:
                        st.sidebar.error("No readable text was found. The files may be scanned images.")
                    else:
                        new_index = create_faiss_index(all_chunks)
                        save_knowledge_base(new_index, all_chunks, fingerprint, filenames)
                        st.session_state["kb"] = (
                            new_index, all_chunks, {
                                "fingerprint": fingerprint,
                                "filenames": filenames,
                                "chunk_count": len(all_chunks),
                                "created_at": datetime.now().isoformat(timespec="seconds"),
                                "embedding_model": EMBEDDING_MODEL_NAME,
                            }
                        )
                        st.sidebar.success(f"Indexed {len(filenames)} document(s) into {len(all_chunks)} chunks.")
            except Exception as exc:
                st.sidebar.error(f"Document processing failed: {exc}")

# Load the last saved index on a fresh rerun/session, if present.
if "kb" not in st.session_state:
    st.session_state["kb"] = load_knowledge_base()

kb = st.session_state.get("kb")
chunks = kb[1] if kb else []
manifest = kb[2] if kb else {}

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Search scope")
documents = sorted({item["document"] for item in chunks})
selected_document = st.sidebar.selectbox(
    "Search in",
    ["All documents"] + documents,
    help="Choose all uploaded documents or restrict answers to one document."
)
available_sections = sorted({
    item["section"] for item in chunks
    if selected_document == "All documents" or item["document"] == selected_document
})
selected_section = st.sidebar.selectbox(
    "Section / heading",
    ["All sections/headings"] + available_sections,
    help="Filter retrieval to a specific extracted heading or section."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Choose Groq AI model")
model_options = list(GROQ_MODELS.keys())
default_model_index = model_options.index("GPT-OSS 120B (Groq)")
model_label = st.sidebar.selectbox(
    "Groq model",
    model_options,
    index=default_model_index,
    help="GPT-OSS 120B is selected by default. You can change it whenever you want."
)
model_id = GROQ_MODELS[model_label]
key_name = "GROQ_API_KEY"

st.sidebar.caption("API keys are read from Streamlit Secrets or environment variables.")
st.sidebar.markdown("---")
if st.sidebar.button("🗑️ Clear saved knowledge base", use_container_width=True):
    clear_knowledge_base()
    st.session_state.pop("kb", None)
    st.session_state.pop("chat_history", None)
    st.rerun()

st.sidebar.markdown(
    "<div class='small-muted'>Supported files: PDF, DOCX, TXT<br>"
    "Embedding model: all-MiniLM-L6-v2<br>Vector database: FAISS</div>",
    unsafe_allow_html=True,
)


# --------------------------- Main interface ---------------------------
st.markdown(
    """
    <div class="hero">
      <h1>🎓 IIEE-PCSIR Admission Information Assistant</h1>
      <p>Ask questions about admissions, eligibility, programs, fees, deadlines and university information
      from the documents uploaded by the administrator.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if kb:
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Indexed documents", len(manifest.get("filenames", documents)))
    with col2:
        st.metric("Searchable text chunks", len(chunks))
    with col3:
        st.metric("Embedding database", "FAISS")
    with st.expander("📁 Indexed document details", expanded=False):
        st.write("**Documents:**", ", ".join(manifest.get("filenames", documents)))
        st.write("**Index created:**", manifest.get("created_at", "Not available"))
        st.write("**Embedding model:**", manifest.get("embedding_model", EMBEDDING_MODEL_NAME))
else:
    st.info("👈 Upload your admission documents in the sidebar, then click **Analyze / Update documents**.")
    st.markdown(
        """
        <div class="info-card">
        <h3>How this assistant works</h3>
        <ol>
          <li>Upload official admission documents (PDF, DOCX or TXT).</li>
          <li>The app extracts text and available metadata such as page, heading and year.</li>
          <li>Text is divided into overlapping chunks, converted into embeddings and indexed in FAISS.</li>
          <li>Ask a question. The app retrieves relevant passages and sends only those passages to your selected Groq AI model.</li>
          <li>Each answer displays source details and the exact extracted text used as evidence.</li>
        </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("### 💬 Ask the admission assistant")
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

for entry in st.session_state["chat_history"]:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        if entry.get("sources"):
            with st.expander("📖 View source text and metadata"):
                for i, source in enumerate(entry["sources"], start=1):
                    st.markdown(f"**Source {i}: {source['document']}**")
                    st.caption(
                        f"Page: {source['page']}  |  Year: {source['year']}  |  "
                        f"Section/heading: {source['section']}"
                    )
                    st.code(source["text"], language="text")

question = st.chat_input(
    "Example: What are the eligibility requirements for admission?",
    disabled=not bool(chunks),
)

if question:
    st.session_state["chat_history"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        api_key = get_secret(key_name)
        if not api_key:
            answer = (
                f"**API key required:** Add `{key_name}` in Streamlit Community Cloud "
                "under **App → Settings → Secrets**, or provide it as an environment variable. "
                "Only the Groq API is supported in this version."
            )
            st.warning(answer)
            st.session_state["chat_history"].append({
                "role": "assistant", "content": answer, "sources": []
            })
        else:
            with st.spinner("Searching the uploaded documents and preparing your answer..."):
                try:
                    index, current_chunks, _ = st.session_state["kb"]
                    matches = retrieve(
                        question, index, current_chunks,
                        selected_document, selected_section, TOP_K
                    )
                    if not matches:
                        answer = (
                            "I could not find a relevant passage in the selected document/section. "
                            "Try **All documents** or **All sections/headings**, or upload the relevant official document."
                        )
                        sources = []
                    else:
                        answer = generate_answer(question, matches, model_id, api_key)
                        sources = matches

                    st.markdown(answer)
                    st.caption(f"AI provider: Groq · Model: {model_id}")
                    if sources:
                        with st.expander("📖 Exact source text and metadata", expanded=True):
                            st.caption(
                                "The following passages are extracted from the uploaded files. "
                                "PDF page numbers are physical PDF page numbers; DOCX/TXT do not provide reliable page numbers."
                            )
                            for i, source in enumerate(sources, start=1):
                                st.markdown(f"**Source {i}: {source['document']}**")
                                st.caption(
                                    f"Page: {source['page']}  |  Year: {source['year']}  |  "
                                    f"Section/heading: {source['section']}  |  "
                                    f"Similarity: {source['score']:.3f}"
                                )
                                st.code(source["text"], language="text")
                    st.session_state["chat_history"].append({
                        "role": "assistant", "content": answer, "sources": sources
                    })
                except Exception as exc:
                    error_text = (
                        f"Something went wrong while generating the answer: `{exc}`. "
                        "Check that your API key is valid and that the selected model is available to your account."
                    )
                    st.error(error_text)
                    st.session_state["chat_history"].append({
                        "role": "assistant", "content": error_text, "sources": []
                    })

if st.session_state["chat_history"]:
    if st.button("Clear chat conversation"):
        st.session_state["chat_history"] = []
        st.rerun()

st.markdown("---")
st.caption(
    "Important: This is a document-grounded assistant, not an official admissions decision system. "
    "Applicants should confirm important dates, fees and eligibility with IIEE-PCSIR."
)
