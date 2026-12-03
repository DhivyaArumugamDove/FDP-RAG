import os
import glob
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb

DOCS_DIR = "docs"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "imported_docs"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def load_documents(docs_dir: str) -> list[dict]:
    """Load .txt, .md, and .pdf files from docs_dir."""
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir, exist_ok=True)
        print(f"[INFO] Created '{docs_dir}/' folder. Place your files there and re-run.")
        return []

    documents = []
    for filepath in glob.glob(os.path.join(docs_dir, "*")):
        ext = os.path.splitext(filepath)[1].lower()
        filename = os.path.basename(filepath)
        text = ""

        if ext in (".txt", ".md"):
            with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
                text = f.read()
        elif ext == ".pdf":
            reader = PdfReader(filepath)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            print(f"[SKIP] Unsupported file type: {filename}")
            continue

        if text.strip():
            documents.append({"source": filename, "text": text})
            print(f"[LOADED] {filename} ({len(text)} chars)")

    return documents


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def main():
    print("=== Step 1: Loading Imported Files ===")
    docs = load_documents(DOCS_DIR)
    if not docs:
        print("No documents found in 'docs/'. Add .txt, .md, or .pdf files and run again.")
        return

    print("\n=== Step 2: Splitting into Chunks ===")
    all_chunks = []
    all_metadatas = []
    all_ids = []

    for doc in docs:
        chunks = split_into_chunks(doc["text"])
        for idx, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({"source": doc["source"], "chunk_index": idx})
            all_ids.append(f"{doc['source']}_chunk_{idx}")
        print(f"[CHUNKED] {doc['source']} -> {len(chunks)} chunks")

    print(f"\nTotal chunks created: {len(all_chunks)}")

    print("\n=== Step 3: Generating Embeddings ===")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()
    print(f"[EMBEDDED] {len(embeddings)} vectors generated.")

    print("\n=== Step 4: Storing in ChromaDB ===")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    collection.upsert(
        ids=all_ids,
        documents=all_chunks,
        embeddings=embeddings,
        metadatas=all_metadatas,
    )
    print(f"[STORED] Saved {collection.count()} total chunks in '{CHROMA_DIR}/' (collection: '{COLLECTION_NAME}').")
    print("\nIngestion complete! You can now run the Q&A UI with: streamlit run app.py")


if __name__ == "__main__":
    main()
