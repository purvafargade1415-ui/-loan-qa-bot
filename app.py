from dotenv import load_dotenv
import os
import csv
import html
import datetime

load_dotenv()

import streamlit as st
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq

MODEL = "openai/gpt-oss-120b"
NOT_FOUND_TEXT = "I don't have that information in the uploaded document."
SYSTEM_PROMPT = (
    "You are a loan document expert. Answer clearly and concisely "
    "using only the context provided. "
    f'If the answer is not in the context, say "{NOT_FOUND_TEXT}"'
)

st.set_page_config(
    page_title="Loan Document Q&A Bot",
    page_icon="🏦",
    layout="centered"
)


# ---------- Helpers ----------
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def safe(text):
    return html.escape(str(text))


def short_name(name, limit=20):
    return name if len(name) <= limit else name[:limit] + "..."


def log_query(question, answered, pages):
    """Append every question to query_log.csv (useful for later SQL / Power BI analysis)."""
    is_new = not os.path.exists("query_log.csv")
    with open("query_log.csv", "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "question", "answered", "source_pages"])
        writer.writerow([
            datetime.datetime.now().isoformat(timespec="seconds"),
            question,
            answered,
            pages,
        ])


def set_pending(q):
    st.session_state.pending_q = q


def clear_chat():
    st.session_state.messages = []


def new_document():
    st.session_state.messages = []
    st.session_state.vectorstore = None
    st.session_state.pdf_name = None
    st.session_state.chunk_count = 0


# ---------- Custom CSS ----------
st.markdown("""
<style>
    .stApp { max-width: 800px; margin: 0 auto; }

    .header-box {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        padding: 30px;
        border-radius: 15px;
        text-align: center;
        margin-bottom: 25px;
    }
    .header-box h1 {
        color: #ffffff;
        font-size: 2rem;
        margin: 0;
    }
    .header-box p {
        color: #a0aec0;
        margin: 8px 0 0;
    }

    .stat-box {
        background: white;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        border: 1px solid #e2e8f0;
    }
    .stat-number {
        font-size: 1.5rem;
        font-weight: bold;
        color: #4f46e5;
    }
    .stat-label {
        font-size: 12px;
        color: #718096;
    }
</style>
""", unsafe_allow_html=True)

# ---------- Header ----------
st.markdown("""
<div class="header-box">
    <h1>🏦 Loan Document Q&A Bot</h1>
    <p>Upload any loan policy PDF and ask questions in plain English</p>
</div>
""", unsafe_allow_html=True)

# ---------- Groq client ----------
if not os.getenv("GROQ_API_KEY"):
    st.error("GROQ_API_KEY is missing. Add it to your .env file and restart the app.")
    st.stop()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# ---------- Session state ----------
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# ---------- Upload section ----------
if st.session_state.vectorstore is None:
    st.markdown("### 📄 Upload Document")
    uploaded_file = st.file_uploader(
        "Choose a loan policy PDF",
        type="pdf",
        help="Upload any loan policy, terms & conditions PDF"
    )

    if uploaded_file is not None:
        with st.spinner("🔍 Reading and processing your document..."):
            reader = PdfReader(uploaded_file)

            # Keep page numbers so answers can cite their source pages
            pages = [
                Document(
                    page_content=(page.extract_text() or ""),
                    metadata={"page": i + 1},
                )
                for i, page in enumerate(reader.pages)
            ]
            pages = [p for p in pages if p.page_content.strip()]

            if not pages:
                st.error(
                    "Couldn't extract any text from this PDF. "
                    "It may be a scanned image. Please try a text-based PDF."
                )
                st.stop()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            chunks = splitter.split_documents(pages)

            st.session_state.vectorstore = FAISS.from_documents(
                chunks, get_embeddings()
            )
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.chunk_count = len(chunks)

        st.success("✅ Document processed successfully!")
        st.rerun()

else:
    # ---------- Get the new question (typed or from a suggestion button) ----------
    question = st.chat_input("Ask a question about the document...")
    if not question:
        question = st.session_state.pop("pending_q", None)

    # ---------- Answer it BEFORE drawing the page, so the chat is always up to date ----------
    if question and question.strip():
        question = question.strip()
        with st.spinner("🤔 Searching document and generating answer..."):
            relevant_docs = st.session_state.vectorstore.similarity_search(
                question, k=3
            )
            context = "\n\n".join(doc.page_content for doc in relevant_docs)
            pages_used = sorted({doc.metadata.get("page") for doc in relevant_docs})

            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Context:\n{context}\n\nQuestion: {question}",
                        },
                    ],
                )
                answer = response.choices[0].message.content
            except Exception as e:
                answer = None
                st.error(f"Could not get an answer right now: {e}")

        if answer is not None:
            st.session_state.messages.append(
                {"role": "user", "content": question}
            )
            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "pages": pages_used,
                "chunks": [
                    (doc.metadata.get("page"), doc.page_content)
                    for doc in relevant_docs
                ],
            })
            answered = "don't have that information" not in answer.lower()
            log_query(question, answered, pages_used)

    # ---------- Stats row ----------
    questions_asked = sum(1 for m in st.session_state.messages if m["role"] == "user")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">📄</div>
            <div class="stat-label">{safe(short_name(st.session_state.pdf_name))}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">{st.session_state.chunk_count}</div>
            <div class="stat-label">Text Chunks</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">{questions_asked}</div>
            <div class="stat-label">Questions Asked</div>
        </div>
        """, unsafe_allow_html=True)

    btn1, btn2 = st.columns(2)
    with btn1:
        st.button("🧹 Clear chat", use_container_width=True, on_click=clear_chat)
    with btn2:
        st.button("📄 New document", use_container_width=True, on_click=new_document)

    st.markdown("---")

    # ---------- Suggested questions (only on an empty chat) ----------
    if not st.session_state.messages:
        st.markdown("### 💡 Try asking:")
        s1, s2 = st.columns(2)
        with s1:
            st.button(
                "📌 What are the interest rates?",
                on_click=set_pending,
                args=("What are the interest rates?",),
            )
            st.button(
                "📌 What is the processing fee?",
                on_click=set_pending,
                args=("What is the processing fee?",),
            )
        with s2:
            st.button(
                "📌 What loans are available?",
                on_click=set_pending,
                args=("What loans are available?",),
            )
            st.button(
                "📌 How is interest calculated?",
                on_click=set_pending,
                args=("How is interest calculated?",),
            )

    # ---------- Chat thread ----------
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🙋" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("pages"):
                    st.caption(f"Sources: pages {msg['pages']}")
                if msg.get("chunks"):
                    with st.expander("📄 View source sections from PDF"):
                        for i, (page, text) in enumerate(msg["chunks"], start=1):
                            st.markdown(f"**Chunk {i} (page {page}):**")
                            st.write(text)
                            st.markdown("---")