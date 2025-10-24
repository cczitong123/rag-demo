import os
import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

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

# retrieval top k paragraphs
def retrieve_context(question, top_k=5):
    embedder = SimpleEmbedder()
    index = faiss.read_index("data/index/faiss.index")
    with open("data/index/metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)

    q_vec = embedder.encode([question])
    D, I = index.search(np.array(q_vec), top_k)
    results = [metadata[i] for i in I[0]]
    return results

def build_prompt(contexts, question):
    context_lines = []
    for c in contexts:
        cleaned_text = c["text"].strip().replace("\n", " ")
        context_lines.append(f"[{c['source']}] {cleaned_text}")
    
    context_text = "\n".join(context_lines[:3])[:1200] 

    prompt = f"""
You are an AI research assistant. 

Use ONLY the following context from academic papers to answer the user question in 2-4 concise bullet points.

--- Context ---
{contexts}

--- Question ---
{question}

--- Answer ---
"""

    return prompt



_model = None
_tokenizer = None

def call_llm(prompt, model_name="deepseek-ai/deepseek-coder-1.3b-instruct", max_new_tokens=512):

    global _tokenizer, _model
    if _model is None:
        print("loading local LLM ...")
        _tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        _model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True).to("cuda").eval()

    inputs = _tokenizer(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = _model.generate(
                                **inputs,
                                max_new_tokens=512,
                                do_sample=False,         
                                temperature=0.6,        
                            )
    decoded = _tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("📤 Raw decoded output:\n", decoded)

    # get answer part
    if "Answer" in decoded:
        return decoded.split("Answer")[-1].strip()
    else:
        return decoded.strip()

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    print(f"\n🔍 user's question：{args.question}\n")
    contexts = retrieve_context(args.question, top_k=args.topk)

    print("📄 Top-K related paragraphs：\n")
    for i, c in enumerate(contexts, 1):
        print(f"{i}. [{c['source']}]\n   {c['text'].strip()[:200]}...\n")

    prompt = build_prompt(contexts, args.question)
    print("🤖 calling LLM to generate answers...\n")
    answer = call_llm(prompt)
    print("\n📜 Prompt Preview:\n")
    print(prompt)

    print("✅ LLM answers：\n")
    print(answer)

if __name__ == "__main__":
    main()

