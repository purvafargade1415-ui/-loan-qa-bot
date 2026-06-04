from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq
import os
from dotenv import load_dotenv
load_dotenv()

# Step 1: Read PDF
print("Reading PDF...")
reader = PdfReader("loan.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()
print(f"Total text extracted: {len(text)} characters")

# Step 2: Split into chunks
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_text(text)
print(f"Total chunks created: {len(chunks)}")

# Step 3: Create vector database
print("Creating vector database... (first time takes 2-3 mins)")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

if os.path.exists("faiss_index"):
    print("Loading existing vector database...")
    vectorstore = FAISS.load_local("faiss_index", embeddings, 
                  allow_dangerous_deserialization=True)
else:
    print("Creating new vector database...")
    vectorstore = FAISS.from_texts(chunks, embeddings)
    vectorstore.save_local("faiss_index")
    
print("Vector database ready!")

# Step 4: Ask questions
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

print("\n=== SBI Loan Q&A Bot ===")
print("Type 'quit' to exit\n")

while True:
    question = input("Ask a question: ")
    if question.lower() == 'quit':
        break

    relevant_docs = vectorstore.similarity_search(question, k=3)
    context = "\n".join([doc.page_content for doc in relevant_docs])

    prompt = f"""
    You are an SBI loan expert. Answer using only the context below.
    If answer is not in context, say "I don't have that information."
    
    Context: {context}
    Question: {question}
    Answer:
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    print(f"\nAnswer: {response.choices[0].message.content}\n")