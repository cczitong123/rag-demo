import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def load_index(index_path="data/index/faiss.index"):
    return faiss.read_index(index_path)

def load_metadata(meta_path="data/index/metadata.json"):
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)

class SimpleEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device="cpu", normalize=True):
        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            batch_size=8,
            show_progress_bar=False,
            normalize_embeddings=self.normalize
        )

def query(question: str, top_k: int = 5):
    embedder = SimpleEmbedder()
    index = load_index()
    metadata = load_metadata()

    q_vec = embedder.encode([question])
    D, I = index.search(np.array(q_vec), top_k)

    print(f"\n{question}\n")
    for rank, (score, idx) in enumerate(zip(D[0], I[0]), 1):
        item = metadata[idx]
        text = item["text"].replace("\n", " ")
        source = item["source"]
        print(f"{rank}. [{source}]")
        print(f"   {text[:300]}{'...' if len(text) > 300 else ''}")
        print(f"   Similiarity Score：{score:.4f}")
        print()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, required=True, help="your question")
    parser.add_argument("--topk", type=int, default=5, help="return top k results")
    args = parser.parse_args()

    query(args.question, top_k=args.topk)
