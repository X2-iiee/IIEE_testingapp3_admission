import os
import re
import json
import hashlib
from pathlib import Path
from datetime import datetime
from io import BytesIO
from typing import List, Dict, Any, Optional

import streamlit as st
import numpy as np
import faiss
import fitz
from docx import Document
from groq import Groq


# ============================================================
# IIEE-PCSIR ADMISSION INFORMATION ASSISTANT
# GROQ EMBEDDINGS + FAISS + GROQ CHAT MODELS
# ============================================================

APP_TITLE = "IIEE-PCSIR | Admission Information Assistant"

DATA_DIR = Path(".iiee_data")
UPLOAD_DIR = DATA_DIR / "uploaded_documents"
INDEX_FILE = DATA_DIR / "admission_faiss.index"
CHUNKS_FILE = DATA_DIR / "chunks.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"

# Groq embedding model
EMBEDDING_MODEL = "nomic-embed-text-v1.5"

# Change this whenever the chunking or extraction pipeline changes.
PIPELINE_VERSION = "groq-embeddings-v1"

CHUNK_SIZE = 1800
CHUNK_OVERLAP = 250
TOP_K = 6
EMBEDDING_BATCH_SIZE = 32

GROQ_MODELS = {
    "GPT-OSS 120B (Groq)": "openai/gpt-oss-120b",
    "GPT-OSS 20B (Groq)": "openai/gpt-oss-20b",
    "Qwen 3.8 27B (Groq)": "qwen/qwen3.8-27b",
}


# ============================================================
# PAGE CONFIGURATION AND DESIGN
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #f4f8fc, #eef4f7);
}

[data-testid="stSidebar"] {
    background: #102a43;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] small {
    color: #f4f8fb !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: white !important;
    border: 2px solid #7dd3fc !important;
    border-radius: 9px !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] input,
[data-testid="stSidebar"] [data-baseweb="select"] div,
[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: #102a43 !important;
    -webkit-text-fill-color: #102a43 !important;
}

[data-baseweb="popover"] [role="option"] {
    background: white !important;
    color: #102a43 !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section {
    background: white !important;
    border: 2px dashed #38bdf8 !important;
    border-radius: 12px !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] section * {
    color: #102a43 !important;
    -webkit-text-fill-color: #102a43 !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #087e8b !important;
    color: white !important;
}

[data-testid="stSidebar"] div.stButton > button {
    background: #087e8b !important;
    color: white !important;
    border: 1px solid #38bdf8 !important;
    border-radius: 10px !important;
}

.hero {
    padding: 1.5rem 1.7rem;
    border-radius: 18px;
    background: linear-gradient(115deg, #102a43, #176b87);
    color: white;
    margin-bottom: 1rem;
    box-shadow: 0 8px 24px rgba(16,42,67,.15);
}

.hero h1 {
    color: white;
    margin: 0;
    font-size: 2rem;
}

.hero p {
    color: #e6f4f7;
    margin-top: .45rem;
}

.info-card {
    background: white;
    border: 1px solid #d9e5ec;
    border-radius: 14px;
    padding: 1rem 1.1rem;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# GENERAL HELPERS
# ============================================================

def ensure_dirs():
    DATA_DIR.mkdir(exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def get_secret(name: str) -> Optional[str]:
    try:
        value = st.secrets.get(name)
        if value:
            return str(value).strip()
    except Exception:
        pass

    value = os.getenv(name)
    return value.strip() if value else None


def get_groq_client():
    api_key = get_secret("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY was not found. Add it to "
            "Streamlit Community Cloud → App Settings → Secrets."
        )

    return Groq(api_key=api_key)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return cleaned.strip("._") or "document"


def extract_year(text: str, filename: str) -> str:
    match = re.search(
        r"\b(19\d{2}|20\d{2})\b",
        filename + "\n" + text[:5000]
    )
    return match.group(1) if match else "Not stated"


# ============================================================
# DOCUMENT EXTRACTION
# ============================================================

def is_probable_heading(text: str, font_size: float,
                         average_size: float, flags: int) -> bool:
    text = text.strip()

    if not text or len(text) > 130:
        return False

    bold = bool(flags & 16)
    larger = font_size >= average_size * 1.15
    uppercase = (
        len(text) > 3 and
        text.upper() == text and
        any(c.isalpha() for c in text)
    )

    return bold or larger or uppercase


def extract_pdf(file_bytes: bytes, filename: str):
    records = []

    pdf = fitz.open(stream=file_bytes, filetype="pdf")

    full_text = "\n".join(page.get_text("text") for page in pdf)
    year = extract_year(full_text, filename)

    current_heading = "General content"

    for page_number, page in enumerate(pdf, start=1):

        page_data = page.get_text("dict")
        spans = []

        for block in page_data.get("blocks", []):
            if "lines" not in block:
                continue

            for line in block["lines"]:
                line_text = "".join(
                    span.get("text", "")
                    for span in line.get("spans", [])
                ).strip()

                if not line_text:
                    continue

                line_spans = line.get("spans", [])

                if line_spans:
                    size = max(
                        span.get("size", 0)
                        for span in line_spans
                    )
                    flags = max(
                        span.get("flags", 0)
                        for span in line_spans
                    )
                else:
                    size = 0
                    flags = 0

                spans.append({
                    "text": line_text,
                    "size": size,
                    "flags": flags
                })

        if not spans:
            continue

        sizes = [x["size"] for x in spans if x["size"] > 0]
        average_size = (
            float(np.median(sizes)) if sizes else 10.0
        )

        page_content = []

        for item in spans:
            value = item["text"]

            if is_probable_heading(
                value,
                item["size"],
                average_size,
                item["flags"]
            ):
                current_heading = value

            page_content.append(value)

            # Preserve page and heading metadata.
            records.append({
                "text": value,
                "page": page_number,
                "section": current_heading,
                "year": year,
                "document": filename
            })

    pdf.close()

    return records


def extract_docx(file_bytes: bytes, filename: str):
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

        paragraphs.append({
            "text": value,
            "page": "Not available (DOCX)",
            "section": current_heading
        })

    full_text = "\n".join(x["text"] for x in paragraphs)
    year = extract_year(full_text, filename)

    for item in paragraphs:
        item["year"] = year
        item["document"] = filename

    return paragraphs


def extract_txt(file_bytes: bytes, filename: str):
    text = file_bytes.decode("utf-8", errors="replace")

    year = extract_year(text, filename)
    current_heading = "General content"
    records = []

    for line in text.splitlines():

        value = line.strip()

        if not value:
            continue

        if len(value) < 100 and (
            value.isupper() or
            value.lower().startswith((
                "chapter ",
                "section ",
                "admission ",
                "eligibility "
            ))
        ):
            current_heading = value

        records.append({
            "text": value,
            "page": "Not available (TXT)",
            "section": current_heading,
            "year": year,
            "document": filename
        })

    return records


def extract_document(file_bytes: bytes, filename: str):

    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return extract_pdf(file_bytes, filename)

    if suffix == ".docx":
        return extract_docx(file_bytes, filename)

    if suffix == ".txt":
        return extract_txt(file_bytes, filename)

    raise ValueError(
        "Unsupported format. Upload PDF, DOCX or TXT."
    )


# ============================================================
# TEXT CHUNKING
# ============================================================

def split_into_chunks(text: str):
    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        if end < len(text):

            boundary = max(
                text.rfind("\n", start, end),
                text.rfind(". ", start, end),
                text.rfind("; ", start, end)
            )

            if boundary > start + int(CHUNK_SIZE * 0.60):
                end = boundary + 1

        piece = text[start:end].strip()

        if piece:
            chunks.append(piece)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def records_to_chunks(records):
    """Combine PDF lines belonging to the same page/heading, then chunk them."""
    grouped = []
    current_key = None
    current_text = []

    for record in records:
        key = (
            record.get("document", "Unknown"),
            record.get("page", "Not available"),
            record.get("section", "General content"),
            record.get("year", "Not stated"),
        )
        text = str(record.get("text", "")).strip()
        if not text:
            continue

        if current_key is not None and key != current_key:
            grouped.append((current_key, "\n".join(current_text)))
            current_text = []

        current_key = key
        current_text.append(text)

    if current_key is not None and current_text:
        grouped.append((current_key, "\n".join(current_text)))

    result = []
    for key, combined_text in grouped:
        document, page, section, year = key
        for chunk_text in split_into_chunks(combined_text):
            result.append({
                "text": chunk_text,
                "document": document,
                "page": page,
                "section": section,
                "year": year,
            })

    return result


# ============================================================
# GROQ EMBEDDINGS
# ============================================================

def normalize_vectors(vectors):
    vectors = np.asarray(vectors, dtype="float32")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0

    return vectors / norms


def groq_embed_texts(texts: List[str], task: str):
    """
    Creates vectors using Groq's embedding API.

    task='document' for document chunks.
    task='query' for user questions.
    """

    if not texts:
        raise ValueError("No text was provided for embedding.")

    client = get_groq_client()

    prefix = (
        "search_document: "
        if task == "document"
        else "search_query: "
    )

    prepared = [
        prefix + str(text).strip()
        for text in texts
    ]

    all_vectors = []

    for start in range(0, len(prepared), EMBEDDING_BATCH_SIZE):

        batch = prepared[
            start:start + EMBEDDING_BATCH_SIZE
        ]

        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
            encoding_format="float"
        )

        response_data = getattr(response, "data", None)
        if not response_data:
            raise RuntimeError(
                "Groq returned no embedding vectors. Check that your Groq account "
                f"can use the embedding model {EMBEDDING_MODEL}."
            )

        ordered = sorted(response_data, key=lambda item: item.index)
        batch_vectors = [item.embedding for item in ordered]
        if len(batch_vectors) != len(batch):
            raise RuntimeError(
                "Groq returned a different number of embeddings than the number "
                "of text chunks. Please retry document indexing."
            )
        all_vectors.extend(batch_vectors)

    vectors = normalize_vectors(all_vectors)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise RuntimeError("The embedding response has an invalid shape.")
    return vectors


# ============================================================
# FAISS DATABASE
# ============================================================

def create_faiss_index(chunks):

    texts = [item["text"] for item in chunks]

    if not texts:
        raise ValueError("No readable text was extracted from the uploaded documents.")

    vectors = groq_embed_texts(texts, task="document")
    if vectors.size == 0 or vectors.shape[0] != len(chunks):
        raise RuntimeError("Could not create one embedding for every document chunk.")

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    return index


def save_knowledge_base(index, chunks, fingerprint, filenames):

    ensure_dirs()

    faiss.write_index(index, str(INDEX_FILE))

    CHUNKS_FILE.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    MANIFEST_FILE.write_text(
        json.dumps({
            "fingerprint": fingerprint,
            "filenames": filenames,
            "chunk_count": len(chunks),
            "created_at": datetime.now().isoformat(
                timespec="seconds"
            ),
            "embedding_model": EMBEDDING_MODEL,
            "pipeline_version": PIPELINE_VERSION
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )


def load_knowledge_base():

    if not (
        INDEX_FILE.exists()
        and CHUNKS_FILE.exists()
        and MANIFEST_FILE.exists()
    ):
        return None

    try:

        index = faiss.read_index(str(INDEX_FILE))

        chunks = json.loads(
            CHUNKS_FILE.read_text(encoding="utf-8")
        )

        manifest = json.loads(
            MANIFEST_FILE.read_text(encoding="utf-8")
        )

        # Do not reuse an index created with a different model
        # or a different extraction/chunking pipeline.
        if manifest.get("embedding_model") != EMBEDDING_MODEL:
            return None

        if manifest.get("pipeline_version") != PIPELINE_VERSION:
            return None

        if not isinstance(chunks, list) or not chunks:
            return None

        if index.ntotal != len(chunks):
            return None

        if index.d != 768:
            # Nomic Embed Text v1.5 normally returns 768-dimensional vectors.
            # Do not use an incompatible/corrupted index.
            return None

        return index, chunks, manifest

    except Exception:
        return None


# ============================================================
# HYBRID RETRIEVAL: SEMANTIC + KEYWORD SEARCH
# ============================================================

def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", text.lower())


def keyword_score(query: str, text: str):

    query_words = set(tokenize(query))
    document_words = set(tokenize(text))

    if not query_words:
        return 0.0

    overlap = query_words.intersection(document_words)

    return len(overlap) / len(query_words)


def retrieve(
    query,
    index,
    chunks,
    selected_document,
    selected_section,
    top_k=TOP_K
):

    if not chunks:
        return []

    # Apply filters BEFORE ranking so relevant passages
    # in the selected document/heading are not discarded.
    allowed = []

    for i, item in enumerate(chunks):

        if (
            selected_document != "All documents"
            and item["document"] != selected_document
        ):
            continue

        if (
            selected_section != "All sections/headings"
            and item["section"] != selected_section
        ):
            continue

        allowed.append(i)

    if not allowed:
        return []

    query_vector = groq_embed_texts(
        [query],
        task="query"
    )

    # Retrieve semantic similarities from FAISS.
    scores, ids = index.search(
        query_vector,
        index.ntotal
    )

    semantic_scores = {
        int(idx): float(score)
        for score, idx in zip(scores[0], ids[0])
        if idx >= 0
    }

    candidates = []

    for idx in allowed:

        item = chunks[idx].copy()

        semantic = semantic_scores.get(idx, 0.0)

        lexical = keyword_score(
            query,
            item["text"] + " " + item["section"]
        )

        item["semantic_score"] = semantic
        item["keyword_score"] = lexical

        candidates.append(item)

    # Normalize semantic scores within the filtered candidates.
    sem_values = [
        x["semantic_score"] for x in candidates
    ]

    sem_min = min(sem_values)
    sem_max = max(sem_values)

    for item in candidates:

        if sem_max > sem_min:
            semantic_normalized = (
                item["semantic_score"] - sem_min
            ) / (sem_max - sem_min)
        else:
            semantic_normalized = 0.0

        lexical = item["keyword_score"]

        # Hybrid ranking gives weight to both meaning and
        # exact keyword overlap.
        item["score"] = (
            0.65 * semantic_normalized
            + 0.35 * lexical
        )

    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return candidates[:top_k]


# ============================================================
# GROQ ANSWER GENERATION
# ============================================================

def generate_answer(question, matches, model_id):

    client = get_groq_client()

    context_blocks = []

    for i, item in enumerate(matches, start=1):

        context_blocks.append(
            f"[SOURCE {i}]\n"
            f"Document: {item['document']}\n"
            f"Page: {item['page']}\n"
            f"Section: {item['section']}\n"
            f"Year: {item['year']}\n"
            f"Exact extracted text:\n{item['text']}"
        )

    context = "\n\n".join(context_blocks)

    system_prompt = """
You are the IIEE-PCSIR Admission Information Assistant.

Your job is to answer questions using only the uploaded
university documents supplied in the context.

Rules:

1. Never invent admission information.
2. Never invent fees, dates, deadlines or eligibility rules.
3. Use only the provided source passages.
4. If the answer is not available in the passages, say so clearly.
5. If different documents contain conflicting information,
   explain the conflict.
6. Use clear and simple language.
7. Mention the relevant document, page and section.
8. Do not claim to be an official university representative.
9. Cite supporting passages using [SOURCE 1], [SOURCE 2], etc.
10. If a question asks for several requirements, include
    every relevant requirement found in the sources.
"""

    user_prompt = f"""
QUESTION:
{question}

UPLOADED DOCUMENT EXTRACTS:
{context}

Prepare a clear and informative answer.

Use the source references such as [SOURCE 1] in your answer.
Do not assume that missing information is available.
"""

    response = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.2,
        max_tokens=1500
    )

    return (
        response.choices[0].message.content
        or "No answer was returned."
    )


# ============================================================
# CLEAR KNOWLEDGE BASE
# ============================================================

def clear_knowledge_base():

    for path in [
        INDEX_FILE,
        CHUNKS_FILE,
        MANIFEST_FILE
    ]:
        if path.exists():
            path.unlink()

    if UPLOAD_DIR.exists():
        for path in UPLOAD_DIR.iterdir():
            if path.is_file():
                path.unlink()


# ============================================================
# SIDEBAR
# ============================================================

ensure_dirs()

st.sidebar.markdown("## 🎓 IIEE-PCSIR")
st.sidebar.caption("Admission Assistant Control Panel")

st.sidebar.markdown("### 1. Upload admission documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload one or multiple documents",
    type=["pdf", "docx", "txt"],
    accept_multiple_files=True,
    help="Supported files: PDF, DOCX and TXT."
)

# Keep the latest indexing result visible on the main page.
if "indexing_result" not in st.session_state:
    st.session_state["indexing_result"] = None
if "indexing_error" not in st.session_state:
    st.session_state["indexing_error"] = None

if uploaded_files:
    st.sidebar.caption(f"{len(uploaded_files)} document(s) selected.")

    if st.sidebar.button(
        "📚 Analyze / Update documents",
        type="primary",
        use_container_width=True,
        key="analyze_documents_button",
    ):
        st.session_state["indexing_error"] = None
        st.session_state["indexing_result"] = None
        try:
            all_chunks = []
            hashes = []
            filenames = []

            with st.spinner("Step 1/3: Reading your documents..."):
                for uploaded in uploaded_files:
                    raw = uploaded.getvalue()
                    if not raw:
                        raise ValueError(f"The file {uploaded.name} is empty.")

                    digest = sha256_bytes(raw)
                    hashes.append((uploaded.name, digest))
                    filenames.append(uploaded.name)

                    stored_name = f"{digest[:12]}_{safe_filename(uploaded.name)}"
                    (UPLOAD_DIR / stored_name).write_bytes(raw)

                    extracted = extract_document(raw, uploaded.name)
                    if not extracted:
                        raise ValueError(
                            f"No readable text was extracted from {uploaded.name}. "
                            "If this is a scanned/image-only PDF, it needs OCR text recognition first."
                        )
                    all_chunks.extend(records_to_chunks(extracted))

            if not all_chunks:
                raise ValueError(
                    "No text chunks were created. Please check that your document contains selectable text."
                )

            fingerprint = hashlib.sha256(
                json.dumps(
                    {
                        "files": sorted(hashes),
                        "pipeline": PIPELINE_VERSION,
                        "embedding_model": EMBEDDING_MODEL,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            ).hexdigest()

            existing = load_knowledge_base()
            if existing and existing[2].get("fingerprint") == fingerprint:
                st.session_state["kb"] = existing
                st.session_state["indexing_result"] = (
                    f"These documents were already indexed. Reused the saved database "
                    f"({len(existing[1])} searchable chunks)."
                )
            else:
                with st.spinner(
                    f"Step 2/3: Creating Groq embeddings for {len(all_chunks)} text chunks..."
                ):
                    new_index = create_faiss_index(all_chunks)

                with st.spinner("Step 3/3: Saving the FAISS search database..."):
                    save_knowledge_base(new_index, all_chunks, fingerprint, filenames)

                manifest = {
                    "fingerprint": fingerprint,
                    "filenames": filenames,
                    "chunk_count": len(all_chunks),
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "embedding_model": EMBEDDING_MODEL,
                    "pipeline_version": PIPELINE_VERSION,
                }
                st.session_state["kb"] = (new_index, all_chunks, manifest)
                st.session_state["indexing_result"] = (
                    f"SUCCESS! Indexed {len(filenames)} document(s) and created "
                    f"{len(all_chunks)} searchable text chunks. You can now ask questions."
                )

        except Exception as exc:
            st.session_state["kb"] = None
            st.session_state["indexing_error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        st.rerun()


# Load saved knowledge base.
# Also retry when the session contains a stale None value.
# This is important after a Streamlit rerun or app restart.
if st.session_state.get("kb") is None:
    st.session_state["kb"] = load_knowledge_base()

kb = st.session_state.get("kb")
if isinstance(kb, (tuple, list)) and len(kb) == 3:
    chunks = kb[1] if isinstance(kb[1], list) else []
    manifest = kb[2] if isinstance(kb[2], dict) else {}
else:
    kb = None
    chunks = []
    manifest = {}


# ============================================================
# SEARCH FILTERS
# ============================================================

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Search scope")

documents = sorted({
    item["document"] for item in chunks
})

selected_document = st.sidebar.selectbox(
    "Search in",
    ["All documents"] + documents
)

available_sections = sorted({
    item["section"]
    for item in chunks
    if (
        selected_document == "All documents"
        or item["document"] == selected_document
    )
})

selected_section = st.sidebar.selectbox(
    "Section / heading",
    ["All sections/headings"] + available_sections
)


# ============================================================
# GROQ CHAT MODEL SELECTION
# ============================================================

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Choose Groq AI model")

model_options = list(GROQ_MODELS.keys())

default_index = model_options.index(
    "GPT-OSS 120B (Groq)"
)

model_label = st.sidebar.selectbox(
    "Groq answer model",
    model_options,
    index=default_index
)

model_id = GROQ_MODELS[model_label]

st.sidebar.caption(
    "Embedding model: Groq nomic-embed-text-v1.5"
)

st.sidebar.caption(
    "Vector database: FAISS"
)

st.sidebar.caption(
    "Answer generation: Groq"
)


# ============================================================
# CLEAR DATABASE BUTTON
# ============================================================

st.sidebar.markdown("---")

if st.sidebar.button(
    "🗑️ Clear saved knowledge base",
    use_container_width=True
):

    clear_knowledge_base()

    st.session_state.pop("kb", None)
    st.session_state.pop("chat_history", None)

    st.rerun()


# ============================================================
# MAIN PAGE
# ============================================================

st.markdown("""
<div class="hero">
    <h1>🎓 IIEE-PCSIR Admission Information Assistant</h1>
    <p>
    Ask questions about admission requirements, eligibility,
    programs, fees, deadlines and university information.
    Answers are grounded in your uploaded documents.
    </p>
</div>
""", unsafe_allow_html=True)

if st.session_state.get("indexing_result"):
    st.success(st.session_state["indexing_result"])

if st.session_state.get("indexing_error"):
    st.error("Document indexing failed. The knowledge base was NOT created.")
    st.code(st.session_state["indexing_error"], language="text")
    st.warning(
        "Please check the error above. The most common causes are an unavailable "
        "Groq embedding model/API permission, an invalid GROQ_API_KEY, or a scanned PDF."
    )


# ============================================================
# KNOWLEDGE BASE INFORMATION
# ============================================================

if kb:

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Indexed documents",
            len(manifest.get("filenames", documents))
        )

    with col2:
        st.metric(
            "Searchable chunks",
            len(chunks)
        )

    with col3:
        st.metric(
            "Vector database",
            "FAISS"
        )

    with st.expander(
        "📁 Indexed document details"
    ):

        st.write(
            "**Documents:**",
            ", ".join(
                manifest.get("filenames", documents)
            )
        )

        st.write(
            "**Index created:**",
            manifest.get("created_at", "Not available")
        )

        st.write(
            "**Embedding model:**",
            manifest.get("embedding_model", EMBEDDING_MODEL)
        )

else:

    st.info(
        "👈 Upload admission documents in the sidebar "
        "and click Analyze / Update documents."
    )

    st.markdown("""
    <div class="info-card">
        <h3>How this assistant works</h3>
        <ol>
            <li>Upload official university documents.</li>
            <li>Extract text, page numbers and headings.</li>
            <li>Divide text into overlapping chunks.</li>
            <li>Generate embeddings using Groq.</li>
            <li>Store vectors in the FAISS database.</li>
            <li>Retrieve relevant passages using semantic and keyword search.</li>
            <li>Generate answers using your selected Groq chat model.</li>
            <li>Display source documents and exact extracted text.</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# CHAT INTERFACE
# ============================================================

st.markdown("### 💬 Ask the admission assistant")

if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []


# Display previous messages.
for entry in st.session_state["chat_history"]:

    with st.chat_message(entry["role"]):

        st.markdown(entry["content"])

        if entry.get("sources"):

            with st.expander(
                "📖 View source text and metadata"
            ):

                for i, source in enumerate(
                    entry["sources"],
                    start=1
                ):

                    st.markdown(
                        f"**Source {i}: {source['document']}**"
                    )

                    st.caption(
                        f"Page: {source['page']} | "
                        f"Year: {source['year']} | "
                        f"Section: {source['section']}"
                    )

                    st.code(
                        source["text"],
                        language="text"
                    )


# ============================================================
# CHAT INPUT - ENABLE QUESTION BOX
# ============================================================

if not chunks:
    st.warning(
        "Your knowledge base is empty. Upload your admission "
        "PDF documents and click Analyze / Update documents "
        "before asking questions."
    )

question = st.chat_input(
    "Ask anything about IIEE-PCSIR admissions..."

)


# ============================================================
# PROCESS USER QUESTION
# ============================================================

if question:

    st.session_state["chat_history"].append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        try:
            # IMPORTANT: The chat box remains writable even when no
            # knowledge base is loaded. Check it before unpacking.
            current_kb = st.session_state.get("kb")

            if not current_kb:
                # Try disk once more in case the index was saved but the
                # current Streamlit session still has an empty state.
                current_kb = load_knowledge_base()
                if current_kb is not None:
                    st.session_state["kb"] = current_kb

            if not current_kb:
                last_error = st.session_state.get("indexing_error")
                if last_error:
                    answer = (
                        "Your document could not be indexed, so I cannot search it yet. "
                        "Please read the red **Document indexing failed** message above "
                        "the dashboard. It contains the reason."
                    )
                else:
                    answer = (
                        "Your knowledge base is not ready yet. In the left sidebar, "
                        "upload your PDF and click **Analyze / Update documents**. "
                        "Wait until you see the green SUCCESS message."
                    )
                sources = []

            elif (
                not isinstance(current_kb, (tuple, list))
                or len(current_kb) != 3
            ):
                answer = (
                    "The saved knowledge base has an invalid format. "
                    "Please upload your documents again and click "
                    "**Analyze / Update documents** to rebuild the FAISS index."
                )
                sources = []

            else:
                with st.spinner(
                    "Searching documents with Groq embeddings..."
                ):
                    index, current_chunks, current_manifest = current_kb

                    if index is None or not current_chunks:
                        answer = (
                            "No searchable document chunks are available. "
                            "Please upload readable PDF, DOCX or TXT files "
                            "and analyze them again."
                        )
                        sources = []
                    else:
                        matches = retrieve(
                            question,
                            index,
                            current_chunks,
                            selected_document,
                            selected_section,
                            TOP_K
                        )

                        if not matches:
                            answer = (
                                "I could not find a matching passage "
                                "in the selected document or section. "
                                "Try selecting **All documents** and "
                                "**All sections/headings**, or upload "
                                "the relevant official document."
                            )
                            sources = []
                        else:
                            answer = generate_answer(
                                question,
                                matches,
                                model_id
                            )
                            sources = matches

            st.markdown(answer)

            if current_kb and isinstance(current_kb, (tuple, list)) and len(current_kb) == 3:
                st.caption(
                    f"Answer model: Groq {model_id} | "
                    f"Embedding model: {EMBEDDING_MODEL}"
                )

            if sources:
                with st.expander(
                    "📖 Exact source text and metadata",
                    expanded=True
                ):
                    st.caption(
                        "These are the actual passages retrieved "
                        "from your uploaded documents."
                    )

                    for i, source in enumerate(sources, start=1):
                        st.markdown(
                            f"**Source {i}: {source.get('document', 'Unknown document')}**"
                        )

                        st.caption(
                            f"Page: {source.get('page', 'Not available')} | "
                            f"Year: {source.get('year', 'Not stated')} | "
                            f"Section: {source.get('section', 'Not stated')} | "
                            f"Hybrid score: {source.get('score', 0.0):.3f} | "
                            f"Semantic: {source.get('semantic_score', 0.0):.3f} | "
                            f"Keyword: {source.get('keyword_score', 0.0):.3f}"
                        )

                        st.code(source.get("text", ""), language="text")

            st.session_state["chat_history"].append({
                "role": "assistant",
                "content": answer,
                "sources": sources
            })

        except Exception as exc:
            error_text = f"An error occurred: {type(exc).__name__}: {exc}"
            st.error(error_text)
            st.info(
                "If this error continues, share the full error message "
                "and your Streamlit app logs so the remaining issue can "
                "be identified."
            )

            st.session_state["chat_history"].append({
                "role": "assistant",
                "content": error_text,
                "sources": []
            })


# ============================================================
# CLEAR CHAT
# ============================================================

if st.session_state["chat_history"]:

    if st.button("Clear chat conversation"):

        st.session_state["chat_history"] = []

        st.rerun()


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "IIEE-PCSIR Admission Assistant | "
    "Groq Embeddings + FAISS + Groq LLM"
)

st.caption(
    "This is a document-grounded assistant, not an official "
    "admissions decision system. Confirm important dates, "
    "fees and eligibility with the university."
)