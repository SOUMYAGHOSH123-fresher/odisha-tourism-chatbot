"""
Embedding and Vector Store Module for Odisha Tourism Chatbot.

Provides:
1. dry_run_pipeline(): Evaluates PDF extraction and chunking without saving to Vector DB.
2. commit_to_vector_store(): Embeds chunks and saves persistently to data/processed/.
3. search_vector_store(): Semantic similarity search for user queries.
"""

import sys
from pathlib import Path
from typing import List, Dict, Any, Optional
import os
import json
import numpy as np
from dotenv import load_dotenv



# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.extract import extract_text_from_pdf
from src.chunk import chunk_text

load_dotenv()

# Global cached local model (lazy loaded)
_LOCAL_MODEL = None


def get_local_model():
    """Loads fastembed TextEmbedding local model."""
    global _LOCAL_MODEL
    if _LOCAL_MODEL is None:
        try:
            from fastembed import TextEmbedding
            _LOCAL_MODEL = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        except Exception:
            _LOCAL_MODEL = None
    return _LOCAL_MODEL


def get_embeddings(texts: List[str]) -> np.ndarray:
    """
    Generates normalized embedding vectors for a batch of texts.
    Prioritizes local fastembed, then OpenAI.
    """
    model = get_local_model()
    if model is not None:
        raw_list = list(model.embed(texts))
        arr = np.array(raw_list, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-10)

    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key and openai_key.startswith("sk-"):
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        resp = client.embeddings.create(
            input=texts,
            model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        )
        arr = np.array([d.embedding for d in resp.data], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / (norms + 1e-10)

    raise RuntimeError(
        "No embedding provider available! Please ensure fastembed is installed."
    )


def get_embedding(text: str) -> np.ndarray:
    """Generates normalized embedding vector for a single text."""
    return get_embeddings([text])[0]


def dry_run_pipeline(
    pdf_path: str | Path,
    target_words: int = 250,
    overlap_sentences: int = 1
) -> Dict[str, Any]:
    """
    Step 1: Dry-Run / Staging Mode.
    Extracts and chunks the PDF, returning statistics and a chunk preview
    WITHOUT writing anything to the vector database.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found at: {pdf_path}")

    # Extract text & tables
    extracted_text = extract_text_from_pdf(pdf_path)
    # Generate chunks
    chunks = chunk_text(extracted_text, target_words=target_words, overlap_sentences=overlap_sentences)

    total_chunks = len(chunks)
    word_counts = [len(c.split()) for c in chunks] if chunks else [0]
    avg_words = int(np.mean(word_counts)) if chunks else 0

    # Build preview of sample chunks
    sample_previews = []
    for idx, c in enumerate(chunks[:3]):
        sample_previews.append({
            "chunk_id": idx,
            "word_count": len(c.split()),
            "preview": c[:250] + ("..." if len(c) > 250 else "")
        })

    return {
        "status": "dry_run_success",
        "file_name": pdf_path.name,
        "total_extracted_chars": len(extracted_text),
        "total_chunks": total_chunks,
        "avg_words_per_chunk": avg_words,
        "min_words_in_chunk": min(word_counts) if chunks else 0,
        "max_words_in_chunk": max(word_counts) if chunks else 0,
        "sample_previews": sample_previews,
        "chunks": chunks  # Full chunks list available for review or direct commit
    }


def commit_to_vector_store(
    chunks: List[Any],
    output_path: str | Path = "data/processed/vector_store.npz",
    append: bool = True
) -> Dict[str, Any]:
    """
    Step 2: Commit / Index Mode.
    Embeds the provided chunks and saves the vectors persistently.
    If append=True and vector store exists, merges new chunks without duplicating.
    """
    if not chunks:
        raise ValueError("Cannot commit an empty list of chunks!")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating embeddings for {len(chunks)} chunks...")
    texts = [c["text"] if isinstance(c, dict) else str(c) for c in chunks]
    new_embeddings = get_embeddings(texts)
    new_chunks_arr = np.array(chunks, dtype=object)

    if append and output_path.exists():
        existing = np.load(output_path, allow_pickle=True)
        existing_embeddings = existing["embeddings"]
        existing_chunks = existing["chunks"]

        # Collect sources and chunk id prefixes of incoming chunks to replace existing versions
        incoming_sources = set()
        incoming_prefixes = set()
        for nc in chunks:
            if isinstance(nc, dict):
                meta = nc.get("metadata", {})
                if meta.get("source_file"):
                    incoming_sources.add(meta["source_file"])
                cid = nc.get("chunk_id", "")
                if "_" in cid:
                    incoming_prefixes.add(cid.rsplit("_", 1)[0])

        # Retain existing chunks that do NOT belong to the incoming document
        retain_indices = []
        for i, ec in enumerate(existing_chunks):
            is_same_doc = False
            if isinstance(ec, dict):
                e_meta = ec.get("metadata", {})
                e_src = e_meta.get("source_file")
                e_cid = ec.get("chunk_id", "")
                e_prefix = e_cid.rsplit("_", 1)[0] if "_" in e_cid else ""

                if incoming_sources and e_src in incoming_sources:
                    is_same_doc = True
                elif incoming_prefixes and e_prefix in incoming_prefixes:
                    is_same_doc = True
            if not is_same_doc:
                retain_indices.append(i)

        if retain_indices:
            cleaned_existing_embeddings = existing_embeddings[retain_indices]
            cleaned_existing_chunks = existing_chunks[retain_indices]
            combined_embeddings = np.vstack([cleaned_existing_embeddings, new_embeddings])
            combined_chunks = np.concatenate([cleaned_existing_chunks, new_chunks_arr])
        else:
            combined_embeddings = new_embeddings
            combined_chunks = new_chunks_arr

        new_count = len(chunks)
    else:
        combined_embeddings = new_embeddings
        combined_chunks = new_chunks_arr
        new_count = len(combined_chunks)

    # Save to disk as compressed numpy archive (.npz)
    np.savez_compressed(
        output_path,
        embeddings=combined_embeddings,
        chunks=combined_chunks
    )

    print(f"Vector store updated at {output_path} (Total {len(combined_chunks)} vectors indexed).")
    return {
        "status": "committed",
        "new_indexed": new_count,
        "total_indexed": len(combined_chunks),
        "vector_dim": combined_embeddings.shape[1],
        "output_path": str(output_path)
    }


def search_vector_store(
    query: str,
    top_k: int = 5,
    store_path: str | Path = "data/processed/vector_store.npz"
) -> List[Dict[str, Any]]:
    """
    Searches the stored vectors for the most relevant chunks matching the query.
    """
    store_path = Path(store_path)
    if not store_path.exists():
        raise FileNotFoundError(f"Vector store not found at {store_path}. Run commit first.")

    data = np.load(store_path, allow_pickle=True)
    embeddings = data["embeddings"]
    chunks = data["chunks"]

    # Embed query and normalize
    query_vec = get_embedding(query)

    # Cosine similarity via dot product (since vectors are unit normalized)
    scores = np.dot(embeddings, query_vec)

    # Top-K indices sorted in descending order
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for rank, idx in enumerate(top_indices, 1):
        item = chunks[idx]
        if isinstance(item, dict):
            results.append({
                "rank": rank,
                "chunk_id": item.get("chunk_id", f"c{idx}"),
                "score": float(scores[idx]),
                "metadata": item.get("metadata", {}),
                "text": item.get("text", "")
            })
        else:
            results.append({
                "rank": rank,
                "chunk_id": f"c{idx}",
                "score": float(scores[idx]),
                "metadata": {},
                "text": str(item)
            })
    return results
    return results


if __name__ == "__main__":
    import sys

    # Quick CLI tester:
    # python src/embeddings.py dry-run data/raw/Chapter-II.pdf
    # python src/embeddings.py commit data/raw/Chapter-II.pdf
    mode = sys.argv[1] if len(sys.argv) > 1 else "dry-run"
    pdf_target = sys.argv[2] if len(sys.argv) > 2 else "data/raw/Chapter-II.pdf"

    if mode == "dry-run":
        print(f"--- Running Dry-Run on {pdf_target} ---")
        report = dry_run_pipeline(pdf_target)
        print(f"File: {report['file_name']}")
        print(f"Total Chunks: {report['total_chunks']}")
        print(f"Avg Words: {report['avg_words_per_chunk']}")
        print("\nSample Preview (Chunk 1):")
        print(report["sample_previews"][0]["preview"])
        print("\nDry-run completed. No vectors were saved to disk.")

    elif mode == "commit":
        print(f"--- Committing {pdf_target} to Vector Store ---")
        dry_result = dry_run_pipeline(pdf_target)
        commit_result = commit_to_vector_store(dry_result["chunks"])
        print("Commit completed successfully:", commit_result)
