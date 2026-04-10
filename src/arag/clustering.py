"""Shared clustering helpers for offline entity card building."""

from __future__ import annotations

from typing import List


def cluster_embeddings(embeddings, distance_threshold: float) -> List[int]:
    """Return cluster id per row. Single row -> [0].

    Uses cosine distance on L2-normalized vectors (e.g. from sentence-transformers).
    """
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    n = len(embeddings)
    if n == 1:
        return [0]
    X = np.asarray(embeddings, dtype=np.float64)
    clustering = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = clustering.fit_predict(X)
    return labels.tolist()
