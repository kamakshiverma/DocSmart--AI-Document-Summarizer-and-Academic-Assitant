import os
import uuid
import tempfile
import shutil
import streamlit as st
from dotenv import load_dotenv
from PIL import Image
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import pytesseract
from pdf2image import convert_from_path
from PIL import ImageFilter

# =========================================================
# CONFIG
# =========================================================

load_dotenv()

st.set_page_config(
    page_title="DocSmart: AI based document summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# PROFESSIONAL UI CSS
# =========================================================

st.markdown("""
<style>

/* =====================================================
MAIN APP
===================================================== */

.stApp {
    background: #0B0F19;
    color: #E5E7EB;
}

/* =====================================================
SIDEBAR
===================================================== */

section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #1F2937;
}

/* =====================================================
HEADER
===================================================== */

.main-header {
    background: linear-gradient(
        135deg,
        #111827,
        #1F2937
    );

    padding: 30px;
    border-radius: 20px;
    text-align: center;
    margin-bottom: 25px;

    border: 1px solid #374151;

    box-shadow:
        0px 4px 20px rgba(0,0,0,0.4);
}

/* =====================================================
BUTTONS
===================================================== */

.stButton > button {

    background: #1F2937;
    color: white;

    border-radius: 12px;
    border: 1px solid #374151;

    padding: 0.7rem 1rem;

    font-weight: 600;

    transition: 0.3s;
}

.stButton > button:hover {

    background: #374151;
    transform: scale(1.02);
}

/* =====================================================
UPLOAD BOX
===================================================== */

[data-testid="stFileUploader"] {

    background: #111827;

    border-radius: 15px;

    border: 1px solid #374151;

    padding: 15px;
}

/* =====================================================
CHAT MESSAGES
===================================================== */

[data-testid="stChatMessage"] {

    background: #111827;

    border-radius: 16px;

    border: 1px solid #374151;

    padding: 15px;

    margin-bottom: 10px;
}

/* =====================================================
METRIC CARDS
===================================================== */

[data-testid="metric-container"] {

    background: #111827;

    border-radius: 15px;

    border: 1px solid #374151;

    padding: 15px;
}

/* =====================================================
CHAT INPUT
===================================================== */

[data-testid="stChatInput"] {

    background: #111827;

    border-radius: 15px;

    border: 1px solid #374151;
}

/* =====================================================
SCROLLBAR
===================================================== */

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-thumb {

    background: #374151;

    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)

# =========================================================
# OCR CONFIG
# =========================================================

POPPLER_PATH = r"C:\Program Files\poppler-25.12.0\Library\bin"
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# =========================================================
# FAST SESSION INIT
# =========================================================

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

if "processed_data" not in st.session_state:
    st.session_state.processed_data = {}

if "current_chat" not in st.session_state:

    first_id = str(uuid.uuid4())

    st.session_state.current_chat = first_id

    st.session_state.chats[first_id] = {
        "title": f"Chat {len(st.session_state.chats)+1}",
        "selected_sources": [],
        "doc_summary": None
    }

    st.session_state.chat_history[first_id] = ChatMessageHistory()

session_id = st.session_state.current_chat

# =========================================================
# CACHE MODELS (MAJOR SPEED BOOST)
# =========================================================

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5"
    )

@st.cache_resource
def load_llm(api_key):
    return ChatGroq(
        groq_api_key=api_key,
        model_name="llama-3.1-8b-instant",
        temperature=0.2
    )

embeddings = load_embeddings()

# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("## 📂 Chats")

    if st.button("➕ New Chat"):

        new_id = str(uuid.uuid4())

        st.session_state.chats[new_id] = {
            "title": f"Chat {len(st.session_state.chats)+1}",
            "selected_sources": [],
            "doc_summary": None
        }

        st.session_state.chat_history[new_id] = ChatMessageHistory()

        st.session_state.current_chat = new_id

        st.rerun()

    st.divider()

    for cid, chat in list(st.session_state.chats.items()):

        col1, col2 = st.columns([5,1])

        title = chat["title"]

        if len(title) > 25:
            title = title[:20] + "..."

        if col1.button(title, key=f"open_{cid}"):

            st.session_state.current_chat = cid
            st.rerun()

        if col2.button("✖", key=f"delete_{cid}"):

            index_dir = f"chroma_db_{cid}"

            if os.path.exists(index_dir):
                shutil.rmtree(index_dir)

            del st.session_state.chats[cid]

            if cid in st.session_state.chat_history:
                del st.session_state.chat_history[cid]

            st.rerun()

    st.divider()

    api_key_input = st.text_input(
        "Groq API Key",
        type="password"
    )

    st.divider()

    st.markdown("""
    ### ⚙ AI Pipeline

    ✅ OCR Extraction  
    ✅ Vector Embeddings  
    ✅ ChromaDB Retrieval  
    ✅ RAG Architecture  
    ✅ Conversational Memory  
    """)

# =========================================================
# API KEY
# =========================================================

api_key = api_key_input or os.getenv("GROQ_API_KEY")

if not api_key:
    st.warning("Enter Groq API Key")
    st.stop()

llm = load_llm(api_key)

# =========================================================
# PROMPT
# =========================================================

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
You are an intelligent AI document assistant.

Rules:
1. Answer ONLY from provided context
2. Do not hallucinate
3. If answer not present say:
   "Not found in selected sources."
4. Keep answers concise and accurate
5. Mention source name if possible

Context:
{context}
"""
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# =========================================================
# HEADER
# =========================================================

st.markdown("""
<div class="main-header">

<h1 style="
font-size:52px;
margin-bottom:10px;
">
🧠 DocSmart
</h1>

<p style="
font-size:20px;
color:#D1D5DB;
">
Intelligent Multi-Document AI Assistant
with RAG + OCR + Comparative Analysis
</p>

</div>
""", unsafe_allow_html=True)

# =========================================================
# FILE UPLOADER
# =========================================================

uploaded_files = st.file_uploader(
    "Upload Documents",
    type=[
        "pdf",
        "png",
        "jpg",
        "jpeg",
        "txt",
        "docx"
    ],
    accept_multiple_files=True,
    key=f"uploader_{session_id}"
)

# =========================================================
# GET CHAT DATA
# =========================================================

chat_data = st.session_state.chats[session_id]

# =========================================================
# UPDATE CHAT TITLE
# =========================================================

if uploaded_files:

    file_names = [
        os.path.splitext(f.name)[0]
        for f in uploaded_files
    ]

    short_name = " + ".join(file_names[:2])

    if len(short_name) > 30:
        short_name = short_name[:27] + "..."

    chat_data["title"] = short_name



# =========================================================
# FILE CARDS
# =========================================================
chat_data = st.session_state.chats[session_id]
if uploaded_files:

    st.subheader("📂 Uploaded Files")

    for file in uploaded_files:

        st.markdown(f"""
        <div style="
        background:#1E293B;
        padding:12px;
        border-radius:12px;
        margin-bottom:10px;
        border:1px solid #334155;
        ">
        📄 {file.name}
        </div>
        """, unsafe_allow_html=True)

# =========================================================
# PROCESS DOCUMENTS ONLY ONCE
# =========================================================

# =========================================================
# PROCESS DOCUMENTS ONLY ONCE
# =========================================================

uploaded_file_names = sorted([f.name for f in uploaded_files])

current_signature = "_".join(uploaded_file_names)

if (
    session_id not in st.session_state.processed_data
    or
    st.session_state.processed_data[session_id]["signature"]
    != current_signature
):

    if uploaded_files:

        with st.spinner("📚 Processing Documents..."):

            all_docs = []
            tmp_paths = []

            import pytesseract
            from pdf2image import convert_from_path
            from PIL import ImageFilter

            pytesseract.pytesseract.tesseract_cmd = (
                TESSERACT_PATH
            )

            for file in uploaded_files:

                file_ext = file.name.split(".")[-1].lower()

                # =================================================
                # PDF FILES
                # =================================================

                if file_ext == "pdf":

                    tmp = tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".pdf"
                    )

                    tmp.write(file.getvalue())
                    tmp.close()

                    tmp_paths.append(tmp.name)

                    docs = []

                    # =============================================
                    # NORMAL PDF EXTRACTION
                    # =============================================

                    try:

                        loader = PyPDFLoader(tmp.name)

                        docs = loader.load()

                    except Exception as e:

                        st.warning(
                            f"PDF extraction failed: {file.name}"
                        )

                    # =============================================
                    # CHECK IF PDF IS SCANNED
                    # =============================================

                    extracted_text = ""

                    if docs:

                        extracted_text = " ".join([
                            d.page_content.strip()
                            for d in docs
                        ])

                    # =============================================
                    # OCR FOR SCANNED PDF
                    # =============================================

                    if len(extracted_text.strip()) < 20:

                        st.info(
                            f"Running OCR on scanned PDF: {file.name}"
                        )

                        try:

                            pages = convert_from_path(
                                tmp.name,
                                poppler_path=POPPLER_PATH
                            )

                            ocr_text = ""

                            for page in pages:

                                # PREPROCESS IMAGE

                                page = page.convert("RGB")

                                page = page.convert("L")

                                page = page.filter(
                                    ImageFilter.SHARPEN
                                )

                                text = pytesseract.image_to_string(
                                    page
                                )

                                ocr_text += text + "\n"

                            if ocr_text.strip():

                                docs = [
                                    Document(
                                        page_content=ocr_text,
                                        metadata={
                                            "source": file.name
                                        }
                                    )
                                ]

                        except Exception as e:

                            st.error(
                                f"OCR failed for {file.name}"
                            )

                    # =============================================
                    # SAVE PDF DOCS
                    # =============================================

                    for d in docs:

                        d.metadata["source"] = file.name

                    all_docs.extend(docs)

                # =================================================
                # TXT FILES
                # =================================================

                elif file_ext == "txt":

                    try:

                        text = file.read().decode("utf-8")

                        if text.strip():

                            all_docs.append(
                                Document(
                                    page_content=text,
                                    metadata={
                                        "source": file.name
                                    }
                                )
                            )

                    except Exception as e:

                        st.error(
                            f"TXT processing failed: {file.name}"
                        )

                # =================================================
                # DOCX FILES
                # =================================================

                elif file_ext == "docx":

                    try:

                        docx = DocxDocument(file)

                        text = "\n".join([
                            para.text
                            for para in docx.paragraphs
                        ])

                        if text.strip():

                            all_docs.append(
                                Document(
                                    page_content=text,
                                    metadata={
                                        "source": file.name
                                    }
                                )
                            )

                    except Exception as e:

                        st.error(
                            f"DOCX processing failed: {file.name}"
                        )

                # =================================================
                # IMAGE OCR
                # =================================================

                elif file_ext in ["png", "jpg", "jpeg"]:

                    try:

                        image = Image.open(file)

                        # IMAGE PREPROCESSING

                        image = image.convert("RGB")

                        image = image.convert("L")

                        image = image.filter(
                            ImageFilter.SHARPEN
                        )

                        text = pytesseract.image_to_string(
                            image
                        )

                        if text.strip():

                            all_docs.append(
                                Document(
                                    page_content=text,
                                    metadata={
                                        "source": file.name
                                    }
                                )
                            )

                        else:

                            st.warning(
                                f"No text detected in {file.name}"
                            )

                    except Exception as e:

                        st.error(
                            f"Image OCR failed: {file.name}"
                        )

            # =================================================
            # CLEAN TEMP FILES
            # =================================================

            for p in tmp_paths:

                try:
                    os.unlink(p)

                except:
                    pass

            # =================================================
            # EMPTY DOCUMENT CHECK
            # =================================================

            if not all_docs:

                st.error(
                    "No readable text found in uploaded files."
                )

                st.stop()

            # =================================================
            # CHUNKING
            # =================================================

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=700,
                chunk_overlap=100
            )

            docs_chunks = splitter.split_documents(
                all_docs
            )

            # =================================================
            # EMPTY CHUNK CHECK
            # =================================================

            if not docs_chunks:

                st.error(
                    "No chunks created from documents."
                )

                st.stop()

            # =================================================
            # VECTOR STORE
            # =================================================

            INDEX_DIR = f"chroma_db_{session_id}"

            vectorstore = Chroma.from_documents(
                documents=docs_chunks,
                embedding=embeddings,
                persist_directory=INDEX_DIR
            )

            retriever = vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 4,
                    "fetch_k": 10
                }
            )

            # =================================================
            # SAVE CACHE
            # =================================================

            st.session_state.processed_data[
                session_id
            ] = {
                "docs_chunks": docs_chunks,
                "retriever": retriever,
                "all_docs": all_docs,
                "signature": current_signature
            }

# =========================================================
# LOAD CACHED DATA
# =========================================================

if session_id in st.session_state.processed_data:

    processed = st.session_state.processed_data[session_id]

    docs_chunks = processed["docs_chunks"]
    retriever = processed["retriever"]
    all_docs = processed["all_docs"]

    # =====================================================
    # METRICS
    # =====================================================

    col1, col2, col3 = st.columns(3)

    col1.metric("Documents", len(uploaded_files))
    col2.metric("Chunks", len(docs_chunks))
    col3.metric("AI Model", "Llama 3.1")

    # =====================================================
    # SOURCE SELECTION
    # =====================================================

    all_sources = list(set([
        d.metadata["source"] for d in all_docs
    ]))

    if not chat_data["selected_sources"]:
        chat_data["selected_sources"] = all_sources

    with st.sidebar:

        st.divider()

        selected_sources = st.multiselect(
            "📚 Select Sources",
            options=all_sources,
            default=chat_data["selected_sources"]
        )

    chat_data["selected_sources"] = selected_sources

    # =====================================================
    # SUMMARY BUTTON
    # =====================================================

# =====================================================
# DOCUMENT SUMMARY SELECTION
# =====================================================

    # =====================================================
    # DOCUMENT SUMMARY SELECTION
    # =====================================================

    st.subheader("📄 Generate Document Summary")

    summary_doc = st.selectbox(
        "Select document for summary",
        options=all_sources
    )

    if st.button("📄 Generate Summary"):

        # GET CHUNKS ONLY FOR SELECTED DOC
        selected_doc_chunks = [
            d.page_content
            for d in docs_chunks
            if d.metadata["source"] == summary_doc
        ]

        sample_text = "\n".join(
            selected_doc_chunks[:5]
        )

        with st.spinner(
            f"Generating summary for {summary_doc}..."
        ):

            summary = llm.invoke(
                f"""
Provide a concise and professional summary.

Document Name:
{summary_doc}

Document Content:
{sample_text}
"""
            ).content

            chat_data["doc_summary"] = summary

    if chat_data["doc_summary"]:

        st.info(chat_data["doc_summary"])

    # =====================================================
    # CHAT HISTORY
    # =====================================================

    chat_history = st.session_state.chat_history[session_id]

    for msg in chat_history.messages:

        role = "user" if msg.type == "human" else "assistant"

        st.chat_message(role).write(msg.content)

    
    # ASK QUESTION
   


user_question = st.chat_input(
    "Ask questions about your documents..."
)
if user_question:

    # =====================================================
    # SHOW USER MESSAGE
    # =====================================================

    st.chat_message("user").write(user_question)

    chat_history.add_user_message(user_question)

    # =====================================================
    # RETRIEVE DOCUMENTS
    # =====================================================

    with st.spinner("🔍 Searching Documents..."):

        docs = retriever.invoke(user_question)

        # ONLY KEEP SELECTED SOURCES
        docs = [
            d for d in docs
            if d.metadata["source"] in selected_sources
        ]

    # =====================================================
    # BUILD CONTEXT
    # =====================================================

    context = ""

    for d in docs:

        if d.metadata["source"] not in selected_sources:
            continue

        context += f"""

========================
DOCUMENT: {d.metadata['source']}
========================

{d.page_content}

"""

    # =====================================================
    # HANDLE EMPTY CONTEXT
    # =====================================================

    if not context.strip():

        st.chat_message("assistant").write(
            "Not found in selected sources."
        )

        st.stop()

    # =====================================================
    # DETECT COMPARISON QUESTIONS
    # =====================================================

    comparison_keywords = [
        "compare",
        "difference",
        "differentiate",
        "similarities",
        "similarity",
        "contrast"
    ]

    is_comparison = any(
        word in user_question.lower()
        for word in comparison_keywords
    )

    # =====================================================
    # COMPARISON MODE INDICATOR
    # =====================================================

    if is_comparison and len(selected_sources) >= 2:

        st.info(
            f"📊 Comparing {len(selected_sources)} selected documents"
        )

    # =====================================================
    # DYNAMIC SYSTEM PROMPT
    # =====================================================

    if is_comparison:

        system_prompt = f"""
You are an intelligent AI document comparison assistant.

The user has selected multiple documents.

Your responsibilities:
1. Compare the documents carefully
2. Highlight major differences
3. Highlight similarities
4. Mention document names clearly
5. Use markdown table format whenever useful
6. Structure answer properly
7. Only use provided context
8. Do not hallucinate

If information is missing, say:
"Comparison data not found in selected documents."

Context:
{context}
"""

    else:

        system_prompt = f"""
You are an intelligent AI document assistant.

Rules:
1. Answer ONLY from provided context
2. Be concise and accurate
3. Mention source names if relevant
4. Do not hallucinate
5. If answer not found say:
   "Not found in selected sources."

Context:
{context}
"""

    # =====================================================
    # FINAL MESSAGES
    # =====================================================

    final_msgs = [
        ("system", system_prompt),
        ("human", user_question)
    ]

    # =====================================================
    # GENERATE RESPONSE
    # =====================================================

    with st.spinner("🤖 AI is analyzing documents..."):

        answer = llm.invoke(final_msgs).content.strip()

    # =====================================================
    # DISPLAY RESPONSE
    # =====================================================

    with st.chat_message("assistant"):

        st.markdown(f"""
        <div style="
        background:#1E293B;
        padding:18px;
        border-radius:15px;
        border-left:5px solid #2563EB;
        color:white;
        line-height:1.7;
        font-size:16px;
        ">
        {answer}
        </div>
        """, unsafe_allow_html=True)

    # =====================================================
    # SAVE CHAT HISTORY
    # =====================================================

    chat_history.add_ai_message(answer)

# =========================================================
# FOOTER
# =========================================================

st.markdown("""
<hr>

<center>

AI Document Assistant • Powered by RAG + OCR + Llama 3.1

</center>
""", unsafe_allow_html=True)