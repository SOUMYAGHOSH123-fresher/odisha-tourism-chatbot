"""
Retrieval Module for Odisha Tourism Chatbot (Pure Semantic Vector Search).

Features:
1. Pure Semantic Vector Search:
   - Uses local fastembed (BAAI/bge-small-en-v1.5) ONNX model to generate 384-dim dense embeddings.
   - Calculates cosine similarity against vector_store.npz.
   - Naturally understands semantic equivalence ("Odisha" == "Orissa", "Kalinga", typos, concepts)
     without needing static keyword dictionaries or external APIs.
2. Relevance Filtering: Automatically drops weak or off-topic chunks based on cosine similarity thresholds.
3. Retrieval Inspector: Full transparency into why chunks are RETAINED vs. DROPPED.
4. Context Budgeting: Priority-packs Rank 1 down up to character limit (4,000 chars).
5. Self-Contained: Directly uses vector_store.npz (storing embeddings, text, and metadata). No JSON file required.
"""

from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import os
import sys
import threading
import numpy as np
from dotenv import load_dotenv

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.embeddings import get_embedding

load_dotenv()

DEFAULT_MAX_CONTEXT_CHARS = 8000
DEFAULT_VECTOR_STORE = ROOT_DIR / "data/processed/vector_store.npz"


class VectorRetriever:
    """
    Pure Semantic Vector Retriever using dense embeddings and cosine similarity.
    Reads directly from vector_store.npz (storing embeddings, text, and metadata).
    No chunks.json needed!
    """

    def __init__(self, store_path: str | Path = DEFAULT_VECTOR_STORE):
        self.store_path = Path(store_path)
        if not self.store_path.exists():
            # Fallback to relative path if absolute didn't find it
            alt_path = ROOT_DIR / "data/processed/vector_store.npz"
            if alt_path.exists():
                self.store_path = alt_path
            else:
                raise FileNotFoundError(
                    f"Vector store not found at: {self.store_path}. Please embed your documents first."
                )

        data = np.load(self.store_path, allow_pickle=True)
        self.embeddings = data["embeddings"]  # Shape: (N, D), unit normalized
        self.chunks = list(data["chunks"])    # List of chunk dicts
        self.corpus_size = len(self.chunks)

        # Group chunk indices by source PDF for stratified per-document retrieval
        self.source_indices: Dict[str, List[int]] = {}
        for idx, chunk_item in enumerate(self.chunks):
            if isinstance(chunk_item, dict):
                meta = chunk_item.get("metadata", {})
                source = meta.get("source_file") or meta.get("document_title") or "unknown"
            else:
                source = "unknown"
            self.source_indices.setdefault(source, []).append(idx)

    def _unpack_chunk(self, doc_idx: int) -> Tuple[str, str, Dict[str, Any]]:
        chunk_item = self.chunks[doc_idx]
        if isinstance(chunk_item, dict):
            text = chunk_item.get("text", "")
            chunk_id = chunk_item.get("chunk_id", f"chunk_{doc_idx}")
            metadata = chunk_item.get("metadata", {})
        else:
            text = str(chunk_item)
            chunk_id = f"chunk_{doc_idx}"
            metadata = {}
        return text, chunk_id, metadata

    def inspect_search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.35,
        relative_threshold: float = 0.50,
        per_pdf_k: int = 5
    ) -> Dict[str, Any]:
        """
        Stratified Per-PDF Vector Retrieval Inspector:
        1. Computes cosine similarity for all indexed chunks.
        2. Gathers up to `per_pdf_k` top candidates from each source PDF.
        3. Filters candidates using global `min_score` and `relative_threshold`
           against the global top score (so irrelevant PDFs drop to 0 chunks).
        4. Selects up to `top_k` retained chunks using round-robin diversity
           across qualifying PDFs, filling remaining slots by highest score.
        """
        if not query.strip() or self.corpus_size == 0:
            return {
                "query": query,
                "expanded_terms": ["Stratified Vector Search (bge-small-en)"],
                "summary": {
                    "total_candidates": 0,
                    "retained_count": 0,
                    "dropped_count": 0,
                    "retained_chars": 0,
                    "retained_chunks": []
                },
                "candidates": []
            }

        # Embed query vector using local fastembed
        query_vec = get_embedding(query)

        # Cosine similarity via dot product (both query and stored vectors are unit normalized)
        scores = np.dot(self.embeddings, query_vec)
        global_top_score = float(np.max(scores)) if len(scores) > 0 else 0.0

        if global_top_score <= 0:
            return {
                "query": query,
                "expanded_terms": ["Stratified Vector Search (bge-small-en)"],
                "summary": {
                    "total_candidates": 0,
                    "retained_count": 0,
                    "dropped_count": 0,
                    "retained_chars": 0,
                    "retained_chunks": []
                },
                "candidates": []
            }

        # Step 1: Collect top `per_pdf_k` candidates from each source PDF
        pooled_candidates: List[Tuple[int, float, str]] = []
        for source, indices in self.source_indices.items():
            idx_arr = np.array(indices, dtype=np.int64)
            source_scores = scores[idx_arr]
            top_local_pos = np.argsort(source_scores)[::-1][:per_pdf_k]
            for pos in top_local_pos:
                doc_idx = int(idx_arr[pos])
                pooled_candidates.append((doc_idx, float(scores[doc_idx]), source))

        # Sort pooled candidates globally by similarity score descending
        pooled_candidates.sort(key=lambda item: item[1], reverse=True)

        # Step 2: Evaluate global relevance thresholds
        eligible_by_source: Dict[str, List[Dict[str, Any]]] = {}
        candidate_records: List[Dict[str, Any]] = []

        for rank, (doc_idx, score, source) in enumerate(pooled_candidates, 1):
            text, chunk_id, metadata = self._unpack_chunk(doc_idx)
            score_rounded = round(score, 3)

            if score < min_score:
                status = "DROPPED"
                reason = f"Similarity score ({score_rounded}) is below minimum threshold ({min_score})"
            elif score < (global_top_score * relative_threshold):
                rel_pct = round((score / global_top_score) * 100, 1)
                status = "DROPPED"
                reason = (
                    f"Score ({score_rounded}) is too low relative to global Rank 1 "
                    f"({rel_pct}% of top score, cutoff is {int(relative_threshold * 100)}%)"
                )
            else:
                status = "ELIGIBLE"
                reason = f"Score ({score_rounded}) is high-confidence semantic match"

            record = {
                "rank": rank,
                "chunk_id": chunk_id,
                "score": score_rounded,
                "status": status,
                "reason": reason,
                "metadata": metadata,
                "preview": text[:200] + ("..." if len(text) > 200 else ""),
                "full_text": text,
                "_source": source
            }
            candidate_records.append(record)
            if status == "ELIGIBLE":
                eligible_by_source.setdefault(source, []).append(record)

        # Step 3: Diversity-first round-robin selection across qualifying PDFs up to `top_k`
        selected_ids = set()
        if eligible_by_source and top_k > 0:
            # Order sources by their best chunk's score descending
            ordered_sources = sorted(
                eligible_by_source.keys(),
                key=lambda s: eligible_by_source[s][0]["score"],
                reverse=True
            )
            layer = 0
            while len(selected_ids) < top_k:
                added_in_layer = False
                for source in ordered_sources:
                    source_list = eligible_by_source[source]
                    if layer < len(source_list):
                        selected_ids.add(source_list[layer]["chunk_id"])
                        added_in_layer = True
                        if len(selected_ids) >= top_k:
                            break
                if not added_in_layer:
                    break
                layer += 1

        # Finalize statuses and build retained_chunks
        evaluated_candidates = []
        retained_chunks = []
        total_retained_chars = 0

        for record in candidate_records:
            source = record.pop("_source")
            if record["status"] == "ELIGIBLE":
                if record["chunk_id"] in selected_ids:
                    record["status"] = "RETAINED"
                    retained_chunks.append({
                        "rank": record["rank"],
                        "chunk_id": record["chunk_id"],
                        "score": record["score"],
                        "metadata": record["metadata"],
                        "text": record["full_text"]
                    })
                    total_retained_chars += len(record["full_text"])
                else:
                    record["status"] = "DROPPED"
                    record["reason"] = f"Not selected within top_k={top_k} diverse chunks across sources"
            evaluated_candidates.append(record)

        retained_count = len(retained_chunks)
        dropped_count = len(evaluated_candidates) - retained_count

        return {
            "query": query,
            "expanded_terms": ["Stratified Vector Search (bge-small-en)"],
            "summary": {
                "total_candidates": len(evaluated_candidates),
                "retained_count": retained_count,
                "dropped_count": dropped_count,
                "retained_chars": total_retained_chars,
                "retained_chunks": retained_chunks
            },
            "candidates": evaluated_candidates
        }

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.35,
        relative_threshold: float = 0.50
    ) -> List[Dict[str, Any]]:
        """Standard search: returns only retained chunks."""
        inspection = self.inspect_search(
            query=query,
            top_k=top_k,
            min_score=min_score,
            relative_threshold=relative_threshold
        )
        return inspection.get("summary", {}).get("retained_chunks", [])


# Global cached retriever instance protected by lock for concurrent FastAPI requests
_RETRIEVER_INSTANCE: Optional[VectorRetriever] = None
_RETRIEVER_LOCK = threading.Lock()


def get_retriever(store_path: str | Path = DEFAULT_VECTOR_STORE) -> VectorRetriever:
    """Loads vector_store.npz and initializes the retriever instance thread-safely."""
    global _RETRIEVER_INSTANCE
    with _RETRIEVER_LOCK:
        if _RETRIEVER_INSTANCE is None:
            _RETRIEVER_INSTANCE = VectorRetriever(store_path)
        return _RETRIEVER_INSTANCE


def reload_retriever(store_path: str | Path = DEFAULT_VECTOR_STORE) -> VectorRetriever:
    """Forces reloading vector_store.npz from disk after new documents are committed."""
    global _RETRIEVER_INSTANCE
    with _RETRIEVER_LOCK:
        _RETRIEVER_INSTANCE = VectorRetriever(store_path)
        return _RETRIEVER_INSTANCE


def inspect_retrieval(
    query: str,
    top_k: int = 5,
    min_score: float = 0.35,
    store_path: str | Path = DEFAULT_VECTOR_STORE
) -> Dict[str, Any]:
    retriever = get_retriever(store_path)
    return retriever.inspect_search(query, top_k=top_k, min_score=min_score)


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    min_score: float = 0.35,
    store_path: str | Path = DEFAULT_VECTOR_STORE
) -> List[Dict[str, Any]]:
    retriever = get_retriever(store_path)
    return retriever.search(query, top_k=top_k, min_score=min_score)


def build_budgeted_context(
    retained_chunks: List[Dict[str, Any]],
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
) -> Tuple[str, Dict[str, Any]]:
    """Packs retained chunks into prompt, prioritizing complete table data up to max_context_chars."""
    if not retained_chunks:
        return "", {
            "total_retained": 0,
            "packed_count": 0,
            "omitted_count": 0,
            "total_chars": 0,
            "budget_cap": max_context_chars,
            "budget_hit": False
        }

    # Prioritize chunks that contain complete tables so tabular data is never dropped
    sorted_chunks = sorted(
        retained_chunks,
        key=lambda c: (
            not bool(c.get("metadata", {}).get("has_table", False) or "[Table Data]" in c.get("text", "")),
            c.get("rank", 999)
        )
    )

    packed_blocks = []
    current_chars = 0
    packed_count = 0
    budget_hit = False

    for item in sorted_chunks:
        meta = item.get("metadata", {})
        doc = meta.get("document_title", meta.get("source_file", "Document"))
        pages = meta.get("page_numbers", [])
        section = meta.get("section_heading", "General")
        text = item.get("text", "")

        header = f"[Document: {doc} | Section: {section} | Page: {pages}]"
        block = f"{header}\n{text}"
        block_len = len(block)

        if current_chars + block_len > max_context_chars:
            if packed_count == 0:
                # Always pack at least the top item even if slightly over
                packed_blocks.append(block)
                current_chars += block_len
                packed_count += 1
            budget_hit = True
            continue

        packed_blocks.append(block)
        current_chars += block_len
        packed_count += 1

    context_string = "\n\n---\n\n".join(packed_blocks)
    omitted_count = len(retained_chunks) - packed_count

    budget_report = {
        "total_retained": len(retained_chunks),
        "packed_count": packed_count,
        "omitted_count": omitted_count,
        "total_chars": current_chars,
        "budget_cap": max_context_chars,
        "budget_hit": budget_hit
    }

    return context_string, budget_report


if __name__ == "__main__":
    args = sys.argv[1:]
    test_query = "Explain me the Industrial evolution of Odisha?"

    if args and args[0] == "inspect":
        test_query = args[1] if len(args) > 1 else test_query
    elif args:
        test_query = args[0]

    print("=" * 80)
    print(f"VECTOR RETRIEVAL & BUDGETING INSPECTION FOR: '{test_query}'")
    print("=" * 80)

    report = inspect_retrieval(test_query, top_k=5)
    summary = report["summary"]

    for cand in report["candidates"]:
        status_icon = "✅ [RETAINED]" if cand["status"] == "RETAINED" else "❌ [DROPPED]"
        meta = cand["metadata"]
        print(f"\n{status_icon} Rank {cand['rank']} | ID: {cand['chunk_id']} | Score: {cand['score']}")
        print(f"  Reason: {cand['reason']}")
        print(f"  Document: {meta.get('document_title', meta.get('source_file'))} | Page: {meta.get('page_numbers')} | Section: {meta.get('section_heading')}")
        print(f"  Preview: {cand['preview']}")
        print("-" * 80)

    context_str, budget = build_budgeted_context(summary["retained_chunks"], max_context_chars=4000)

    print(f"\nSUMMARY:")
    print(f"• Total Candidates Evaluated: {summary['total_candidates']}")
    print(f"• Chunks Retained for LLM:   {summary['retained_count']}")
    print(f"• Chunks Filtered Out:       {summary['dropped_count']}")
    print(f"• Chunks Packed into Budget: {budget['packed_count']} (Budget Cap: {budget['budget_cap']} chars)")
    print(f"• Chunks Omitted by Budget:  {budget['omitted_count']}")
    print(f"• Total Context Size to LLM: {budget['total_chars']} chars")
    print("=" * 80)
