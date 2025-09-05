# src/sbert_index.py
from typing import List, Tuple
import numpy as np
from threading import Lock

from sentence_transformers import SentenceTransformer

# Türkçe için güçlü ve hafif çokdilli model
DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

_model = None
_model_lock = Lock()

def get_sbert(model_name: str = DEFAULT_MODEL) -> SentenceTransformer:
    global _model
    with _model_lock:
        if _model is None:
            _model = SentenceTransformer(model_name)  # lazy load + cache
    return _model

class SbertSearchIndex:
    """
    Basit SBERT arama indeksi.
    - texts: dokümandan çıkmış cümle listesi
    - emb: L2-normalize edilmiş embedding matris (N x D)
    query(q, topk) -> [(idx, score)], score = cosine sim. (dot product)
    """
    def __init__(self, texts: List[str], model_name: str = DEFAULT_MODEL):
        self.texts = texts[:] if texts else []
        self.model = get_sbert(model_name)
        if self.texts:
            # normalize_embeddings=True -> birim vektör, dot=cosine
            embs = self.model.encode(
                self.texts,
                batch_size=64,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            self.emb = embs.astype(np.float32, copy=False)
        else:
            self.emb = None

    def query(self, q: str, topk: int = 3) -> List[Tuple[int, float]]:
        if not q or self.emb is None or len(self.texts) == 0:
            return []
        qv = self.model.encode(
            [q],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].astype(np.float32, copy=False)
        # cosine = dot because vectors are normalized
        scores = (self.emb @ qv).ravel()
        order = np.argsort(-scores)[:topk]
        return [(int(i), float(scores[i])) for i in order]
