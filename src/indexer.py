import json
import pickle
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.chuncking import Chunk
from src.search_file import take_all_files_paths


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "do", "does",
    "did", "how", "what", "which", "where", "when", "why", "who", "can",
    "could", "should", "would", "to", "of", "in", "on", "for", "with", "and",
    "or", "it", "this", "that", "i", "my", "me", "you", "your", "use",
}


def tokenize(text: str) -> list[str]:
    """Normalize text and split identifiers for BM25 indexing and retrieval.

    Args:
        text: Text to tokenize.

    Returns:
        Lowercase tokens without configured stop words.
    """
    tokens: list[str] = []
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text):
        tokens.append(word.lower())
        parts = re.findall(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+",
                           word.replace("_", " "))
        if len(parts) > 1:
            tokens.extend(p.lower() for p in parts)
    return [t for t in tokens if t not in STOP_WORDS]


def index(max_chunk_size: int = 2000,
          raw_dir: str = "data/raw",
          output_dir: str = "data/processed",
          k1: float = 1.5,
          b: float = 0.75) -> None:
    """Chunk source files and build a persisted BM25 index.

    Args:
        max_chunk_size: Maximum size of each source chunk.
        raw_dir: Directory containing source files.
        output_dir: Directory in which to write chunks and the BM25 index.
        k1: BM25 term-frequency scaling parameter.
        b: BM25 document-length normalization parameter.
    """
    if not Path(raw_dir).is_dir():
        print(f"Error: folder not found: {raw_dir}")
        return
    try:
        chunker = Chunk(chunk_size=max_chunk_size,
                        chunk_overlap=min(200, max_chunk_size // 10))
    except ValueError as e:
        print(f"Error: {e}")
        return

    chunks: list[dict[str, Any]] = []
    for file in tqdm(take_all_files_paths(raw_dir), desc="Chunking"):
        chunks.extend(chunker.create_chunk(file))
    tokenized = [
        tokenize(c["file_path"]) + tokenize(c["text"])
        for c in tqdm(chunks, desc="Tokenizing")
    ]
    bm25 = BM25Okapi(tokenized, k1=k1, b=b)

    out = Path(output_dir)
    try:
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "chunks.json", "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent="\t")
        with open(out / "bm25.pkl", "wb") as f:
            pickle.dump(bm25, f)
    except OSError as e:
        print(f"Error: cannot write the index ({e})")
        return
    print(f"Ingestion complete {len(chunks)} chunks in {out}/")
