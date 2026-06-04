from dotenv import load_dotenv
import os
load_dotenv()
import streamlit as st
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq

st.set_page_config(
    page_title="Loan Document Q&A Bot",
    page_icon="🏦",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
    .main { background-color: #f8f9fa; }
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

    .user-bubble {
        background: #4f46e5;
        color: white;
        padding: 12px 18px;
        border-radius: 18px 18px 4px 18px;
        margin: 8px 0;
        max-width: 80%;
        margin-left: auto;
        text-align: right;
    }
    .bot-bubble {
        background: #ffffff;
        color: #1a1a2e;
        padding: 12px 18px;
        border-radius: 18px 18px 18px 4px;
        margin: 8px 0;
        max-width: 80%;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .chat-label-user {
        text-align: right;
        font-size: 12px;
        color: #718096;
        margin-bottom: 2px;
    }
    .chat-label-bot {
        font-size: 12px;
        color: #718096;
        margin-bottom: 2px;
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

# Header
st.markdown("""
<div class="header-box">
    <h1>🏦 Loan Document Q&A Bot</h1>
    <p>Upload any loan policy PDF and ask questions in plain English</p>
</div>
""", unsafe_allow_html=True)

# Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = None
if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

# Upload section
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
            text = ""
            for page in reader.pages:
                text += page.extract_text()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=500,
                chunk_overlap=50
            )
            chunks = splitter.split_text(text)

            embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2"
            )
            st.session_state.vectorstore = FAISS.from_texts(
                chunks, embeddings
            )
            st.session_state.pdf_name = uploaded_file.name
            st.session_state.chunk_count = len(chunks)

        st.success("✅ Document processed successfully!")
        st.rerun()

else:
    # Stats row
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-number">📄</div>
            <div class="stat-label">{st.session_state.pdf_name[:20]}...</div>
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
            <div class="stat-number">{len(st.session_state.chat_history)}</div>
            <div class="stat-label">Questions Asked</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Chat history
    if st.session_state.chat_history:
        st.markdown("### 💬 Conversation")
        for chat in st.session_state.chat_history:
            st.markdown(f'<div class="chat-label-user">You</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="user-bubble">🙋 {chat["question"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="chat-label-bot">Bot</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="bot-bubble">🤖 {chat["answer"]}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)

    # Suggested questions
    if len(st.session_state.chat_history) == 0:
        st.markdown("### 💡 Try asking:")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📌 What are the interest rates?"):
                st.session_state.suggested = "What are the interest rates?"
            if st.button("📌 What is the processing fee?"):
                st.session_state.suggested = "What is the processing fee?"
        with col2:
            if st.button("📌 What loans are available?"):
                st.session_state.suggested = "What loans are available?"
            if st.button("📌 How is interest calculated?"):
                st.session_state.suggested = "How is interest calculated?"

    # Question input
    st.markdown("### ❓ Ask a Question")
    question = st.text_input(
        "Type your question here...",
        placeholder="e.g. What is the interest rate for personal loans?",
        label_visibility="collapsed"
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        ask_clicked = st.button("🔍 Get Answer", use_container_width=True)
    with col2:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.vectorstore = None
            st.session_state.pdf_name = None
            st.session_state.chunk_count = 0
            st.rerun()

    if ask_clicked and question:
        with st.spinner("🤔 Searching document and generating answer..."):
            relevant_docs = st.session_state.vectorstore.similarity_search(
                question, k=3
            )
            context = "\n".join([doc.page_content for doc in relevant_docs])

            prompt = f"""
            You are a loan document expert. Answer clearly and concisely 
            using only the context below.
            If answer is not in context, say "I don't have that information 
            in the uploaded document."
            
            Context: {context}
            Question: {question}
            Answer:
            """

            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": prompt}]
            )
            answer = response.choices[0].message.content

        st.session_state.chat_history.append({
            "question": question,
            "answer": answer
        })

        # Answer box
        st.markdown("### 💡 Answer")
        st.info(answer)

        with st.expander("📄 View Source Sections from PDF"):
            for i, doc in enumerate(relevant_docs):
                st.markdown(f"**Chunk {i+1}:**")
                st.write(doc.page_content)
                st.markdown("---")