import os
import uuid
import tempfile
import shutil
import streamlit as st
from dotenv import load_dotenv
import pytesseract
from PIL import Image
from pdf2image import convert_from_path

from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------- CONFIG ----------------

load_dotenv()
st.set_page_config(page_title="Workspace-Isolated RAG", layout="wide")

POPPLER_PATH = r"C:\Program Files\poppler-25.12.0\Library\bin"
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ---------------- SESSION INIT ----------------

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "chat_history" not in st.session_state:
    st.session_state.chat_history = {}

if "current_chat" not in st.session_state:
    first_id = str(uuid.uuid4())
    st.session_state.current_chat = first_id
    st.session_state.chats[first_id] = {
        "title": "Chat 1",
        "selected_sources": [],
        "doc_summary": None
    }
    st.session_state.chat_history[first_id] = ChatMessageHistory()

session_id = st.session_state.current_chat

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.title("Chats")

    if st.button("➕ New Chat", use_container_width=True):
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
        col1, col2 = st.columns([5, 1])

        title = chat["title"]
        if len(title) > 30:
            title = title[:20] + "..."

        if col1.button(title, key=f"open_{cid}", use_container_width=True):
            st.session_state.current_chat = cid
            st.rerun()

        if col2.button("✖", key=f"delete_{cid}"):
            index_dir = f"chroma_db_{cid}"
            if os.path.exists(index_dir):
                shutil.rmtree(index_dir)

            del st.session_state.chats[cid]
            if cid in st.session_state.chat_history:
                del st.session_state.chat_history[cid]

            if st.session_state.chats:
                st.session_state.current_chat = list(st.session_state.chats.keys())[0]
            else:
                st.session_state.current_chat = None

            st.rerun()

    st.divider()
    api_key_input = st.text_input("Groq API Key", type="password")

# ---------------- API KEY ----------------

api_key = api_key_input or os.getenv("GROQ_API_KEY")

if not api_key:
    st.warning("Enter API key")
    st.stop()

# ---------------- LLM ----------------

llm = ChatGroq(
    groq_api_key=api_key,
    model_name="llama-3.1-8b-instant",
    temperature=0.2
)

qa_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a document-grounded assistant.
        Answer ONLY using the provided context.
        If not found, say: Not found in selected sources.

        Context:
        {context}
        """
    ),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}")
])

# ---------------- MAIN ----------------

st.title("📄 Workspace-Isolated RAG Assistant")

uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf", "png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key=f"uploader_{session_id}"
)

chat_data = st.session_state.chats[session_id]

if uploaded_files:
    file_names = [file.name for file in uploaded_files]
    chat_data["title"] = " + ".join(file_names[:2])

# ---------------- LOAD DOCUMENTS ----------------

all_docs = []
tmp_paths = []

if uploaded_files:
    for file in uploaded_files:

        if file.type == "application/pdf":
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
            tmp.write(file.getvalue())
            tmp.close()
            tmp_paths.append(tmp.name)

            loader = PyPDFLoader(tmp.name)
            docs = loader.load()

            if all(d.page_content.strip() == "" for d in docs):
                pages = convert_from_path(tmp.name, poppler_path=POPPLER_PATH)
                ocr_text = ""
                for img in pages:
                    ocr_text += pytesseract.image_to_string(img) + "\n"
                docs = [Document(page_content=ocr_text, metadata={"source": file.name})]

            for d in docs:
                d.metadata["source"] = file.name

            all_docs.extend(docs)

        else:
            image = Image.open(file)
            text = pytesseract.image_to_string(image)
            if text.strip():
                all_docs.append(Document(page_content=text, metadata={"source": file.name}))

    for p in tmp_paths:
        try:
            os.unlink(p)
        except:
            pass

if not all_docs and not os.path.exists(f"chroma_db_{session_id}"):
    st.info("Upload files to start this chat.")
    st.stop()

# ---------------- CHUNKING ----------------

if all_docs:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
    docs_chunks = splitter.split_documents(all_docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    INDEX_DIR = f"chroma_db_{session_id}"

    if os.path.exists(INDEX_DIR):
        vectorstore = Chroma(
            persist_directory=INDEX_DIR,
            embedding_function=embeddings
        )
    else:
        vectorstore = Chroma.from_documents(
            documents=docs_chunks,
            embedding=embeddings,
            persist_directory=INDEX_DIR
        )

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 12, "fetch_k": 30}
    )

    # ---------------- SOURCE SELECTION ----------------

    all_sources = list(set([d.metadata["source"] for d in all_docs]))

    if not chat_data["selected_sources"]:
        chat_data["selected_sources"] = all_sources

    chat_data["selected_sources"] = [
        s for s in chat_data["selected_sources"] if s in all_sources
    ]

    with st.sidebar:
        st.divider()
        st.subheader("📚 Select Sources")

        selected_sources = st.multiselect(
            "Choose documents to use:",
            options=all_sources,
            default=chat_data["selected_sources"],
            key=f"sources_{session_id}"
        )

    chat_data["selected_sources"] = selected_sources

    # ---------------- SUMMARY ----------------

    if chat_data["doc_summary"] is None:
        sample_text = "\n".join([d.page_content[:800] for d in docs_chunks[:5]])
        with st.spinner("Generating summary..."):
            chat_data["doc_summary"] = llm.invoke(
                f"Provide a concise summary:\n{sample_text}"
            ).content.strip()

    st.subheader("📄 Document Summary")
    st.info(chat_data["doc_summary"])

    # ---------------- CHAT ----------------

    if session_id not in st.session_state.chat_history:
        st.session_state.chat_history[session_id] = ChatMessageHistory()

    chat_history = st.session_state.chat_history[session_id]

    for msg in chat_history.messages:
        role = "user" if msg.type == "human" else "assistant"
        st.chat_message(role).write(msg.content)

    user_question = st.chat_input("Ask a question", key=f"chat_input_{session_id}")

    if user_question:
        st.chat_message("user").write(user_question)
        chat_history.add_user_message(user_question)

        docs = retriever.invoke(user_question)

        context = ""
        for d in docs:
            if d.metadata["source"] not in chat_data["selected_sources"]:
                continue
            context += f"[SOURCE: {d.metadata['source']}]\n{d.page_content}\n\n"

        if not context.strip():
            st.chat_message("assistant").write("Not found in selected sources.")
            st.stop()

        final_msgs = qa_prompt.format_messages(
            input=user_question,
            context=context,
            chat_history=chat_history.messages
        )

        answer = llm.invoke(final_msgs).content.strip()

        st.chat_message("assistant").write(answer)
        chat_history.add_ai_message(answer)
