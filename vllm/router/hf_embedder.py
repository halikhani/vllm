# vllm/router/hf_embedder.py
from __future__ import annotations
from typing import List, Optional
from sentence_transformers import SentenceTransformer
from .embedder import BaseEmbedder

class HFEmbedder(BaseEmbedder):
    def __init__(self, model_name: str, device: Optional[str] = None):
        self.model = SentenceTransformer(model_name, device=device)

    def embed(self, text: str) -> List[float]:
        vec = self.model.encode(text, normalize_embeddings=True)
        return vec.tolist()