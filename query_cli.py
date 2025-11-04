# query_cli.py
import numpy as np
import faiss
import json
import os
import time
from embeddings import get_embedding_for_text
from llm import generate_answer_with_context

INDEX_DIR = "index"
INDEX_PATH = os.path.join(INDEX_DIR, "faiss.index")
META_PATH = os.path.join(INDEX_DIR, "metadata.json")

K = 4   # number of nearest neighbours to retrieve

def load_index():
    index = faiss.read_index(INDEX_PATH)
    with open(META_PATH, "r", encoding="utf-8") as f:
        metas = json.load(f)
    return index, metas

def retrieve(query):
    idx, metas = load_index()
    qvec = np.array(get_embedding_for_text(query)).astype("float32").reshape(1, -1)
    D, I = idx.search(qvec, K)
    results = []
    for rank, i in enumerate(I[0]):
        if i < 0:
            continue
        meta = metas[i]
        results.append({"rank": rank+1, "score": float(D[0][rank]), "meta": meta})
    return results

def build_context(retrieved):
    # build context string with citations
    parts = []
    citations = []
    for r in retrieved:
        m = r["meta"]
        citation = f"{m['source']}#chunk{m['chunk_id']}"
        citations.append(citation)
        parts.append(f"Source: {citation}\n{m['text']}\n")
    return "\n---\n".join(parts), citations

def main():
    print("RAG CLI — type your question (type 'exit' to quit)")
    while True:
        q = input("\nQuestion: ")
        if q.strip().lower() in ("exit", "quit"):
            break
        start = time.time()
        retrieved = retrieve(q)
        context_text, citations = build_context(retrieved)
        # call LLM to generate answer with the context; return answer + citations
        answer = generate_answer_with_context(q, context_text)
        latency = time.time() - start
        print("\n--- ANSWER ---\n")
        print(answer)
        print("\n--- CITATIONS ---")
        for c in citations:
            print("-", c)
        print(f"\nLatency: {latency:.2f}s")

if __name__ == "__main__":
    main()
