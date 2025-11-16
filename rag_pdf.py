import os
import requests
import numpy as np
from PyPDF2 import PdfReader
from typing import List, Tuple
import faiss
from utils import chunk_text

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # HF embeddings inference model
GEN_MODEL = "google/flan-t5-large"  # HF generation inference model

class RAG:
    def __init__(self, hf_token: str):
        self.hf_token = hf_token
        self.docs: List[str] = []
        self.ids: List[str] = []
        self.index = None
        self.dim = None

    def has_embeddings(self):
        return self.index is not None and len(self.docs) > 0

    def add_pdfs_filelikes(self, uploaded_filelikes: List[Tuple[str, object]]):
        # uploaded_filelikes: list of (filename, BytesIO)
        texts = []
        for fname, fh in uploaded_filelikes:
            try:
                reader = PdfReader(fh)
                full = []
                for p in reader.pages:
                    try:
                        txt = p.extract_text() or ""
                    except Exception:
                        txt = ""
                    full.append(txt)
                full_text = "\n".join(full)
                texts.append(full_text)
            except Exception as e:
                print(f"Failed to read {fname}: {e}")
        chunks = []
        for t in texts:
            chunks.extend(chunk_text(t, chunk_size=500, overlap=80))
        self.docs = chunks
        if not self.docs:
            raise RuntimeError("No text extracted from PDFs")
        embs = self._embed_texts(self.docs)
        self._build_faiss(embs)

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if not self.hf_token:
            raise ValueError("HF token required for embeddings")
        url = f"https://api-inference.huggingface.co/embeddings/{EMBED_MODEL}"
        headers = {"Authorization": f"Bearer {self.hf_token}", "Content-Type": "application/json"}
        batch_size = 16
        all_embs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            data = {"inputs": batch}
            resp = requests.post(url, headers=headers, json=data, timeout=120)
            resp.raise_for_status()
            emb = resp.json()
            for e in emb:
                all_embs.append(np.array(e, dtype=np.float32))
        arr = np.stack(all_embs, axis=0)
        return arr

    def _embed_query(self, q: str) -> np.ndarray:
        if not self.hf_token:
            raise ValueError("HF token required for embeddings")
        url = f"https://api-inference.huggingface.co/embeddings/{EMBED_MODEL}"
        headers = {"Authorization": f"Bearer {self.hf_token}", "Content-Type": "application/json"}
        resp = requests.post(url, headers=headers, json={"inputs": q}, timeout=60)
        resp.raise_for_status()
        return np.array(resp.json()[0], dtype=np.float32)

    def _build_faiss(self, embs: np.ndarray):
        n, d = embs.shape
        self.dim = d
        index = faiss.IndexFlatIP(d)
        # normalize for cosine
        faiss.normalize_L2(embs)
        index.add(embs)
        self.index = index

    def _search(self, qvec: np.ndarray, top_k: int = 4):
        qvec = qvec.reshape(1, -1).astype('float32')
        faiss.normalize_L2(qvec)
        dist, idx = self.index.search(qvec, top_k)
        idx_list = idx[0].tolist()
        return idx_list, dist[0].tolist()

    def _generate_answer(self, query: str, contexts: List[str]) -> str:
        if not self.hf_token:
            raise ValueError("HF token required for generation")
        prompt = "\n\n---\nContext:\n"
        for c in contexts:
            prompt += c + "\n\n"
        prompt += f"\nQuestion: {query}\nAnswer concisely and clearly based on the context above. If the answer is not contained, say 'I don't know from the documents.'"
        url = f"https://api-inference.huggingface.co/models/{GEN_MODEL}"
        headers = {"Authorization": f"Bearer {self.hf_token}"}
        payload = {"inputs": prompt, "options": {"use_cache": False, "wait_for_model": True}}
        resp = requests.post(url, headers=headers, json=payload, timeout=120)
        resp.raise_for_status()
        out = resp.json()
        if isinstance(out, dict) and "error" in out:
            raise RuntimeError(out["error"])
        if isinstance(out, list) and len(out) > 0:
            if "generated_text" in out[0]:
                return out[0]["generated_text"]
            # some HF models return 'generated_text'
            # others return a single string
            possible = out[0]
            if isinstance(possible, str):
                return possible
        return str(out)

    def answer(self, query: str, top_k: int = 4):
        qv = self._embed_query(query)
        idxs, sims = self._search(qv, top_k=top_k)
        selected = [self.docs[i] for i in idxs]
        answer = self._generate_answer(query, selected)
        return answer, selected