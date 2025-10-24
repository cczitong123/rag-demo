import os
import glob
import json
from sentence_transformers import SentenceTransformer
import faiss

from tqdm import tqdm

class SimpleEmbedder:
    def __init__(self, model_name="BAAI/bge-small-en-v1.5", device="cpu", normalize=True):

        self.model = SentenceTransformer(model_name, device=device)
        self.normalize = normalize

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            normalize_embeddings=self.normalize
        )


def load_paragraphs_from_dir(txt_dir: str):
    data = []
    for path in glob.glob(os.path.join(txt_dir, "*.txt")):
        pdf_name = os.path.basename(path).replace(".txt", "")
        with open(path, encoding="utf-8") as f:
            raw = f.read()

        # chunk into paragraphs
        paragraphs = [p.strip() for p in raw.split("\n\n") if len(p.strip()) > 20]
        for para in paragraphs:
            data.append({
                "text": para,
                "source": pdf_name
            })
    return data

def main():
    txt_dir = "data/ocr_rl_merge"
    index_out_dir = "data/index"
    os.makedirs(index_out_dir, exist_ok=True)

    print("📥 loading...")
    docs = load_paragraphs_from_dir(txt_dir)
    texts = [d["text"] for d in docs]

    embedder = SimpleEmbedder()
    embeddings = embedder.encode(texts)

    print("🗃 creating FAISS...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    faiss.write_index(index, os.path.join(index_out_dir, "faiss.index"))
    with open(os.path.join(index_out_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(docs, f, indent=2, ensure_ascii=False)

    print(f"✅ Saved to {index_out_dir}/")

if __name__ == "__main__":
    main()
