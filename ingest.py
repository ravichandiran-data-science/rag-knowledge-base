
# ingest.py
import os
import json
from pathlib import Path
from tqdm import tqdm
import faiss
import numpy as np
from embeddings import get_embedding_for_text
from dotenv import load_dotenv

load_dotenv()

DOCS_DIR = Path("docs")
INDEX_DIR = Path("index")
INDEX_DIR.mkdir(exist_ok=True)
INDEX_PATH = INDEX_DIR / "faiss.index"
META_PATH = INDEX_DIR / "metadata.json"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))   # characters approximation
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))

def read_text_file(path: Path):
    return path.read_text(encoding="utf-8")

def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def main():
    docs = list(DOCS_DIR.glob("*.*"))
    embeddings = []
    metadatas = []
    for doc_path in tqdm(docs, desc="Loading docs"):
        if doc_path.suffix.lower() in [".txt", ".md"]:
            text = read_text_file(doc_path)
        else:
            # add PDF handling as needed
            text = read_text_file(doc_path)  # placeholder
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            emb = get_embedding_for_text(chunk)
            embeddings.append(emb)
            metadatas.append({
                "source": doc_path.name,
                "chunk_id": i,
                "text": chunk[:400]  # store excerpt for citation preview
            })

    if not embeddings:
        print("No chunks found. Put sample docs into docs/ and retry.")
        return

    d = len(embeddings[0])
    xb = np.array(embeddings).astype("float32")

    # build FAISS index (Flat L2)
    index = faiss.IndexFlatL2(d)
    index.add(xb)
    faiss.write_index(index, str(INDEX_PATH))

    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(metadatas, f, ensure_ascii=False, indent=2)

    print(f"Indexed {len(embeddings)} chunks. Index stored at {INDEX_PATH}.")

if __name__ == "__main__":
    main()
