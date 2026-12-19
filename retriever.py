import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PASSAGE_COL = "passage_text"
MODEL_NAME = "intfloat/multilingual-e5-small"

class ArabicRetriever:
    def __init__(self, csv_path: str, index_path: str):
        self.df = pd.read_csv(csv_path)
        self.index = faiss.read_index(index_path)
        self.model = SentenceTransformer(MODEL_NAME)

    def search(self, question: str, top_k: int = 3):
        q_emb = self.model.encode(["query: " + question], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, top_k)

        hits = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            row = self.df.iloc[int(idx)]
            hits.append({
                "doc_id": int(row["doc_id"]),
                "score": float(score),
                "text": str(row[PASSAGE_COL]),
            })
        return hits
