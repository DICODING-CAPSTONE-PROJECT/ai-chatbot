"""
Modul Vector Store (ChromaDB) & Embedding untuk Chatbot RAG Kalerose Florist.
Mendukung 2 konfigurasi untuk eksperimen & benchmarking (Fase 2):
1. Config A (baseline_word_tfidf): Word unigram TF-IDF + TruncatedSVD embedding di ChromaDB, retrieval cosine murni tanpa metadata filter/boost.
2. Config B (hybrid_ngram_metadata): Gabungan Word (1,2)-gram + Char-wb (3,5)-gram TF-IDF + TruncatedSVD embedding di ChromaDB, dilengkapi Metadata-Aware Filtering & Boosting (budget, kategori, acara, warna, tipe dokumen).
"""

import json
import math
import pickle
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import Normalizer

from app.config import CHROMA_PERSIST_DIR, KB_CLEAN_PATH

try:
    import chromadb
    CHROMADB_AVAILABLE = True
except Exception:
    CHROMADB_AVAILABLE = False


def load_kb_records(kb_path: Path = KB_CLEAN_PATH) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(kb_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


class SklearnEmbeddingModel:
    """
    Model embedding deterministik berbasis scikit-learn (Word TF-IDF vs Hybrid Word+Char N-gram SVD).
    Kompatibel penuh dengan ChromaDB EmbeddingFunction dan dapat disimpan ke disk.
    """

    def __init__(self, mode: str = "hybrid_ngram", n_components: int = 128) -> None:
        self.mode = mode
        self.n_components = n_components
        if mode == "baseline_word":
            self.vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 1),
                lowercase=True,
                sublinear_tf=True,
            )
        else:
            self.vectorizer = FeatureUnion([
                (
                    "word",
                    TfidfVectorizer(
                        analyzer="word",
                        ngram_range=(1, 2),
                        lowercase=True,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        lowercase=True,
                        sublinear_tf=True,
                    ),
                ),
            ])
        self.svd: Optional[TruncatedSVD] = None
        self.normalizer = Normalizer(copy=False)
        self.is_fitted = False

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        tfidf_mat = self.vectorizer.fit_transform(texts)
        max_comp = min(self.n_components, tfidf_mat.shape[0] - 1, tfidf_mat.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=max_comp, random_state=42)
        dense = self.svd.fit_transform(tfidf_mat)
        dense = self.normalizer.fit_transform(dense)
        self.is_fitted = True
        return dense.astype(np.float32)

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self.is_fitted or self.svd is None:
            raise RuntimeError("Embedding model belum di-fit.")
        tfidf_mat = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf_mat)
        dense = self.normalizer.transform(dense)
        return dense.astype(np.float32)


class KaleroseVectorStore:
    """
    Wrapper Vector Database (ChromaDB PersistentClient + fallback numpy index dengan API identik).
    Mendukung penyimpanan persisten, cosine similarity search, dan metadata filtering/reranking.
    """

    def __init__(
        self,
        collection_name: str = "kalerose_kb_hybrid",
        mode: str = "hybrid_ngram_metadata",
        persist_dir: Path = CHROMA_PERSIST_DIR,
    ) -> None:
        self.collection_name = collection_name
        self.mode = mode
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        emb_mode = "baseline_word" if "baseline" in mode else "hybrid_ngram"
        self.embedder = SklearnEmbeddingModel(mode=emb_mode, n_components=128)
        self.records: List[Dict[str, Any]] = []
        self.embeddings: Optional[np.ndarray] = None
        self.chroma_client = None
        self.chroma_collection = None

    @property
    def model_artifact_path(self) -> Path:
        return self.persist_dir / f"{self.collection_name}_embedder.pkl"

    def build_and_persist(self, records: Optional[List[Dict[str, Any]]] = None) -> int:
        if records is None:
            records = load_kb_records()
        self.records = records
        texts = [r["text"] for r in records]
        vectors = self.embedder.fit_transform(texts)
        self.embeddings = vectors

        # Save sklearn embedder + records cache
        with open(self.model_artifact_path, "wb") as f:
            pickle.dump(
                {
                    "embedder": self.embedder,
                    "records": self.records,
                    "embeddings": self.embeddings,
                },
                f,
            )

        # Also index into ChromaDB persistent storage if available
        if CHROMADB_AVAILABLE:
            try:
                self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir / "chroma"))
                try:
                    self.chroma_client.delete_collection(self.collection_name)
                except Exception:
                    pass
                self.chroma_collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                ids = [r["chunk_id"] for r in records]
                metadatas = [
                    {
                        "doc_type": str(r.get("doc_type", "")),
                        "category": str(r.get("category", "")),
                        "sub_category": str(r.get("sub_category", "")),
                        "product_name": str(r.get("product_name", "")),
                        "price_idr": int(r.get("price_idr") or 0),
                        "price_display": str(r.get("price_display", "")),
                        "price_tier": str(r.get("price_tier", "")),
                        "color_theme": str(r.get("color_theme", "")),
                        "occasions": str(r.get("occasions", "")),
                        "flower_freshness": str(r.get("flower_freshness", "")),
                        "source_document": str(r.get("source_document", "")),
                        "product_id": str(r.get("product_id", "")),
                        "image_file": str(r.get("image_file", "")),
                        "rag_status": str(r.get("rag_status", "")),
                    }
                    for r in records
                ]
                batch_size = 100
                for start in range(0, len(records), batch_size):
                    end = start + batch_size
                    self.chroma_collection.add(
                        ids=ids[start:end],
                        documents=texts[start:end],
                        embeddings=vectors[start:end].tolist(),
                        metadatas=metadatas[start:end],
                    )
            except Exception:
                self.chroma_collection = None

        return len(records)

    def load_or_build(self) -> None:
        if self.model_artifact_path.exists():
            with open(self.model_artifact_path, "rb") as f:
                data = pickle.load(f)
                self.embedder = data["embedder"]
                self.records = data["records"]
                self.embeddings = data["embeddings"]
            if CHROMADB_AVAILABLE:
                try:
                    self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir / "chroma"))
                    self.chroma_collection = self.chroma_client.get_collection(self.collection_name)
                except Exception:
                    self.chroma_collection = None
        else:
            self.build_and_persist()

    def search(
        self,
        query: str,
        top_k: int = 5,
        intent: Optional[str] = None,
        slots: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Melakukan retrieval dokumen paling relevan dari ChromaDB / Vector Index.
        Jika mode == 'hybrid_ngram_metadata', menerapkan metadata filtering & boosting
        berdasarkan intent dan slots (budget_max, budget_min, occasion, category, color, freshness).
        """
        if not self.records or self.embeddings is None:
            self.load_or_build()

        q_vec = self.embedder.transform([query])[0]

        # Query ChromaDB collection if available to verify vector DB retrieval
        chroma_scores: Dict[str, float] = {}
        if self.chroma_collection is not None:
            try:
                n_res = min(len(self.records), max(top_k * 8, 40))
                res = self.chroma_collection.query(
                    query_embeddings=[q_vec.tolist()],
                    n_results=n_res,
                    include=["distances"],
                )
                if res and res.get("ids") and res.get("distances"):
                    for cid, dist in zip(res["ids"][0], res["distances"][0]):
                        chroma_scores[cid] = 1.0 - float(dist)
            except Exception:
                pass

        raw_sims = np.dot(self.embeddings, q_vec)
        slots = slots or {}
        use_metadata = "metadata" in self.mode

        q_lower = query.lower()
        scored_items: List[Tuple[float, Dict[str, Any]]] = []

        budget_max = slots.get("budget_max")
        budget_min = slots.get("budget_min")
        slot_occasion = (slots.get("occasion") or "").lower()
        slot_category = (slots.get("category") or "").lower()
        slot_color = (slots.get("color") or "").lower()
        slot_freshness = (slots.get("freshness") or "").lower()

        for idx, rec in enumerate(self.records):
            cid = rec["chunk_id"]
            base_score = chroma_scores.get(cid, float(raw_sims[idx]))
            score = base_score

            if use_metadata:
                doc_type = rec.get("doc_type", "")
                cat_lower = rec.get("category", "").lower()
                sub_lower = rec.get("sub_category", "").lower()
                pname_lower = rec.get("product_name", "").lower()
                occ_lower = rec.get("occasions", "").lower()
                color_lower = rec.get("color_theme", "").lower()
                fresh_lower = rec.get("flower_freshness", "").lower()
                price_idr = int(rec.get("price_idr") or 0)

                # 1. Exact product name match boost
                if pname_lower and len(pname_lower) >= 4 and pname_lower in q_lower:
                    score += 0.55

                # 2. Intent-aware doc_type routing boost
                if intent == "info_layanan":
                    if doc_type in ("policy_faq", "addons_pricelist"):
                        score += 0.40
                    else:
                        score -= 0.15
                elif intent in ("tanya_produk", "rekomendasi_produk"):
                    if doc_type in ("product", "edition_overview"):
                        score += 0.15

                # 3. Policy & Add-ons keyword triggers
                policy_triggers = [
                    ("cara pesan", "KB-POL-001"),
                    ("format order", "KB-POL-001"),
                    ("revisi", "KB-POL-001"),
                    ("bayar", "KB-POL-002"),
                    ("dp ", "KB-POL-002"),
                    ("transfer", "KB-POL-002"),
                    ("kirim", "KB-POL-003"),
                    ("ongkir", "KB-POL-003"),
                    ("kurir", "KB-POL-003"),
                    ("reschedule", "KB-POL-003"),
                    ("refund", "KB-POL-003"),
                    ("pickup", "KB-POL-003"),
                    ("urgent", "KB-POL-004"),
                    ("dadakan", "KB-POL-004"),
                    ("60 menit", "KB-POL-004"),
                    ("hari ini", "KB-POL-004"),
                    ("add on", "KB-POL-005"),
                    ("add-on", "KB-POL-005"),
                    ("boneka", "KB-POL-005"),
                    ("balon", "KB-POL-005"),
                    ("coklat", "KB-POL-005"),
                    ("polaroid", "KB-POL-005"),
                    ("kartu ucapan", "KB-POL-005"),
                    ("paperbag", "KB-POL-005"),
                    ("ukuran buket", "KB-POL-005"),
                    ("alamat", "KB-POL-006"),
                    ("lokasi", "KB-POL-006"),
                    ("jalan nias", "KB-POL-006"),
                    ("316", "KB-POL-006"),
                    ("workshop", "KB-POL-006"),
                    ("event", "KB-POL-006"),
                    ("nongkrong", "KB-POL-006"),
                    ("whatsapp", "KB-POL-006"),
                    ("instagram", "KB-POL-006"),
                ]
                for kw, target_id in policy_triggers:
                    if kw in q_lower and cid == target_id:
                        score += 0.55

                # 4. Category & Sub-category matching
                if slot_category:
                    if slot_category in cat_lower or slot_category in sub_lower:
                        score += 0.30
                    elif doc_type in ("product", "edition_overview"):
                        score -= 0.15

                for sub_kw in ["money bouquet", "buket uang", "lily", "sunflower", "matahari", "tulip", "bloombox", "vas", "standing", "cake", "teddy", "artificial", "bunga palsu", "bunga segar", "fresh flower"]:
                    if sub_kw in q_lower:
                        if (
                            (sub_kw in ("money bouquet", "buket uang") and cat_lower == "money bouquet")
                            or (sub_kw in ("sunflower", "matahari") and "sunflower" in sub_lower)
                            or (sub_kw in ("artificial", "bunga palsu") and "artificial" in fresh_lower)
                            or (sub_kw in ("bunga segar", "fresh flower") and cat_lower == "fresh flower")
                            or (sub_kw in sub_lower or sub_kw in pname_lower)
                        ):
                            score += 0.32

                # 5. Occasion / Recipient slot matching
                if slot_occasion:
                    if slot_occasion in occ_lower:
                        score += 0.25
                    # Specific warm boosters for common occasions
                    if slot_occasion in ("pacar", "romantis", "anniversary", "valentine") and color_lower in ("red", "pink", "tulip_pastel", "soft_pastel"):
                        score += 0.15
                    elif slot_occasion in ("wisuda", "graduation") and (color_lower in ("yellow", "colorful", "blue", "pink") or cat_lower == "money bouquet"):
                        score += 0.15

                # 6. Color & Freshness slot matching
                if slot_color and slot_color in color_lower:
                    score += 0.25
                if slot_freshness and slot_freshness in fresh_lower:
                    score += 0.20

                # 7. Budget filtering & proximity boosting
                if budget_max and doc_type == "product":
                    if price_idr > 0:
                        if price_idr <= budget_max and (not budget_min or price_idr >= budget_min):
                            score += 0.30
                        elif price_idr > budget_max:
                            score -= 0.45
                        elif budget_min and price_idr < budget_min:
                            score -= 0.20
                    else:
                        score -= 0.25

            scored_items.append((score, rec))

        scored_items.sort(key=lambda x: x[0], reverse=True)

        results: List[Dict[str, Any]] = []
        for final_score, rec in scored_items[:top_k]:
            item = dict(rec)
            item["similarity_score"] = round(float(final_score), 4)
            results.append(item)
        return results
