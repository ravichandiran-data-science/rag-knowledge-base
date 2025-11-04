# embeddings.py
import numpy as np
from sentence_transformers import SentenceTransformer

# load once (small, fast model)
_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def get_embedding_for_text(text: str):
    """
    Returns a 384-dim embedding vector for the input text using a local
    Hugging Face model. No API key or network call required.
    """
    emb = _model.encode(text, normalize_embeddings=True)
    # ensure list of floats (faiss wants float32)
    return np.array(emb, dtype=np.float32).tolist()
