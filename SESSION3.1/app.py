import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer
import chromadb

# Load environment variables from 'env' or '.env'
load_dotenv("env")
load_dotenv(".env")

CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "imported_docs"

st.set_page_config(page_title="RAG Q&A Box", page_icon="💬", layout="centered")
st.title("💬 Document Q&A Box")
st.caption("Ask questions about your imported files using ChromaDB + Groq")


@st.cache_resource
def get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def answer_question(query: str, top_k: int = 4):
    model = get_embedding_model()
    collection = get_chroma_collection()

    if collection.count() == 0:
        return "No documents found in ChromaDB. Please run `python ingest.py` first.", []

    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    context = "\n\n---\n\n".join(docs)
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "GROQ_API_KEY not found in `env` or `.env`.", []

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful Q&A assistant. Answer the user's question using ONLY "
                    "the provided context. If the answer is not in the context, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {query}",
            },
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content, list(zip(docs, metas))


# Q&A Box UI
question = st.text_input("Ask a question about your documents:", placeholder="e.g., What is the main topic of the document?")

if st.button("Ask", type="primary") or question:
    if question.strip():
        with st.spinner("Searching documents and generating answer..."):
            answer, sources = answer_question(question)

        st.subheader("Answer")
        st.write(answer)

        if sources:
            with st.expander("View Retrieved Chunks"):
                for i, (doc, meta) in enumerate(sources, 1):
                    st.markdown(f"**Chunk {i}** — `{meta.get('source', 'unknown')}`")
                    st.text(doc)
