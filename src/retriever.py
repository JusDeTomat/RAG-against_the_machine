import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from src.indexer import tokenize
from src.models import MinimalSource


class Retriever:
    """Retrieve character-indexed source ranges from a processed BM25 index."""

    def __init__(self, processed_dir: str = "data/processed") -> None:
        """Load chunks and the BM25 index from a processed directory.

        Args:
            processed_dir: Directory containing ``chunks.json`` and
            ``bm25.pkl``.
        """
        folder = Path(processed_dir)
        with open(folder / "chunks.json", encoding="utf-8") as f:
            self.chunks: list[dict[str, Any]] = json.load(f)
        with open(folder / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)

    def search(self, query: str, k: int = 10) -> list[MinimalSource]:
        """Return the highest-ranked source ranges for a query.

        Args:
            query: Search query text.
            k: Maximum number of source ranges to return.

        Returns:
            Ranked minimal source ranges, or an empty list for an empty query
            or a non-positive result count.
        """
        tokens = tokenize(query)
        if not tokens or k <= 0:
            return []
        scores = self.bm25.get_scores(tokens)
        best = np.argsort(scores)[::-1][:k]
        return [
            MinimalSource(
                file_path=self.chunks[i]["file_path"],
                first_character_index=self.chunks[i]["first_character_index"],
                last_character_index=self.chunks[i]["last_character_index"],
            )
            for i in best
        ]


def search(query: str, k: int = 10,
           processed_dir: str = "data/processed") -> None:
    """Search the processed index and print source locations.

    Args:
        query: Search query text.
        k: Maximum number of source ranges to print.
        processed_dir: Directory containing the processed search index.
    """
    if not str(query).strip():
        print("Error: empty query")
        return
    if not isinstance(k, int) or k <= 0:
        print("Error: k must be int and k > 0")
        return
    try:
        retriever = Retriever(processed_dir)
    except (OSError, json.JSONDecodeError, pickle.UnpicklingError) as e:
        print(f"Error: cannot load the index ({e}). Run 'index' first.")
        return
    print("\nSource:")
    for s in retriever.search(str(query), k):
        print(f"{s.file_path} "
              f"[{s.first_character_index}:{s.last_character_index}]")
    print()
