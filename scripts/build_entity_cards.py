#!/usr/bin/env python3
"""
Build offline entity disambiguation cards: NER mentions + context embedding clustering.

Usage:
    python scripts/build_entity_cards.py \\
        --chunks data/musique/chunks.json \\
        --output data/musique/index \\
        --model Qwen/Qwen3-Embedding-0.6B \\
        --device cuda:0

Requires: uv sync --extra full --extra entity
    and: python -m spacy download en_core_web_sm
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from tqdm import tqdm

from arag.clustering import cluster_embeddings

# Entity labels to index (spaCy English)
DEFAULT_ENTITY_LABELS = frozenset({"PERSON", "ORG", "GPE", "WORK_OF_ART", "LOC", "FAC", "EVENT"})

ROLE_WORDS = frozenset(
    {
        "senator",
        "mayor",
        "governor",
        "president",
        "minister",
        "nba",
        "nfl",
        "ceo",
        "director",
        "professor",
        "dr",
        "mr",
        "mrs",
        "ms",
        "representative",
        "congressman",
        "congresswoman",
    }
)

YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def load_chunks(chunks_file: str) -> List[Dict[str, Any]]:
    """Load chunks (same format as build_index.py)."""
    with open(chunks_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data and isinstance(data[0], dict):
        return data

    chunks = []
    for item in data:
        if isinstance(item, str):
            parts = item.split(":", 1)
            if len(parts) == 2:
                chunks.append({"id": parts[0], "text": parts[1]})
    return chunks


def normalize_surface(text: str) -> str:
    return " ".join(text.lower().split())


def extract_attributes_from_context(
    context: str,
    mention_text: str,
    doc_entities: List[Tuple[str, str]],
) -> List[str]:
    """Lightweight distinguishing strings: years, co-occurring entity names, role hints."""
    attrs: List[str] = []
    seen: Set[str] = set()

    def add(s: str) -> None:
        s = s.strip()
        if not s or len(s) > 120:
            return
        key = s.lower()
        if key in seen:
            return
        seen.add(key)
        attrs.append(s)

    for m in YEAR_RE.finditer(context):
        add(m.group(0))

    mention_lower = mention_text.lower()
    for ent_text, _ in doc_entities:
        if ent_text.lower() == mention_lower:
            continue
        if ent_text in context:
            add(ent_text)

    ctx_lower = context.lower()
    for w in ROLE_WORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", ctx_lower):
            add(w.upper() if len(w) <= 4 else w.capitalize())

    return attrs[:8]


def build_entity_cards(
    chunks_file: str,
    output_dir: str,
    model_name: str,
    spacy_model: str = "en_core_web_sm",
    device: str | None = None,
    batch_size: int = 32,
    entity_labels: frozenset | None = None,
    distance_threshold: float = 0.35,
    min_surface_mentions: int = 1,
) -> None:
    """Extract NER mentions, cluster by embedding, write entity_cards.json."""
    import spacy
    from sentence_transformers import SentenceTransformer

    labels = entity_labels or DEFAULT_ENTITY_LABELS

    print(f"Loading spaCy: {spacy_model}")
    nlp = spacy.load(spacy_model)

    print(f"Loading chunks from: {chunks_file}")
    chunks = load_chunks(chunks_file)
    print(f"Loaded {len(chunks)} chunks")

    # mention records: (surface_norm, entity_type, chunk_id, context, attrs_seed list)
    records: List[Dict[str, Any]] = []

    for chunk in tqdm(chunks, desc="NER pass"):
        cid = str(chunk["id"])
        text = chunk.get("text") or ""
        if not text.strip():
            continue
        doc = nlp(text)
        for ent in doc.ents:
            if ent.label_ not in labels:
                continue
            surface = ent.text.strip()
            if len(surface) < 2:
                continue
            surface_norm = normalize_surface(surface)
            sent = ent.sent
            context = sent.text.strip() if sent is not None else text[:500]

            sent_doc = nlp(context) if sent is not None else doc
            co_ents = [(e.text, e.label_) for e in sent_doc.ents]

            attrs = extract_attributes_from_context(context, surface, co_ents)[:6]

            records.append(
                {
                    "surface_norm": surface_norm,
                    "entity_type": ent.label_,
                    "chunk_id": cid,
                    "context": context,
                    "attributes_seed": attrs,
                }
            )

    # Group by surface
    by_surface: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_surface[r["surface_norm"]].append(r)

    print(f"Loading embedding model: {model_name}")
    st_model = SentenceTransformer(model_name, device=device)

    out_cards: Dict[str, List[Dict[str, Any]]] = {}
    contexts_to_encode: List[str] = []
    surface_span: List[Tuple[str, int, int]] = []  # (surface_norm, start_idx, end_idx exclusive)

    for surface_norm, group in sorted(by_surface.items()):
        if len(group) < min_surface_mentions:
            continue
        start = len(contexts_to_encode)
        for item in group:
            contexts_to_encode.append(item["context"])
        end = len(contexts_to_encode)
        surface_span.append((surface_norm, start, end))

    if not contexts_to_encode:
        print("No entity mentions found; writing empty by_surface.")
        all_embeddings = []
    else:
        print(f"Encoding {len(contexts_to_encode)} mention contexts...")
        all_embeddings = st_model.encode(
            contexts_to_encode,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
        )

    for surface_norm, start, end in tqdm(surface_span, desc="Clustering"):
        group = by_surface[surface_norm]
        embs = all_embeddings[start:end]
        labels_idx = cluster_embeddings(embs, distance_threshold=distance_threshold)
        clusters: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for lab, item in zip(labels_idx, group):
            clusters[lab].append(item)

        cards: List[Dict[str, Any]] = []
        for ci, items in sorted(clusters.items()):
            chunk_ids: List[str] = []
            seen_c: Set[str] = set()
            for it in items:
                cid = it["chunk_id"]
                if cid not in seen_c:
                    seen_c.add(cid)
                    chunk_ids.append(cid)

            types = [it["entity_type"] for it in items]
            entity_type = max(set(types), key=types.count)

            attr_set: List[str] = []
            seen_a: Set[str] = set()
            for it in items:
                for a in it.get("attributes_seed", []):
                    k = a.lower()
                    if k not in seen_a:
                        seen_a.add(k)
                        attr_set.append(a)
            attributes = attr_set[:6]

            card_id = _stable_card_id(surface_norm, chunk_ids, ci)

            cards.append(
                {
                    "card_id": card_id,
                    "entity_type": entity_type,
                    "attributes": attributes,
                    "chunk_ids": chunk_ids,
                }
            )

        out_cards[surface_norm] = cards

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    artifact = output_path / "entity_cards.json"
    payload = {
        "version": 1,
        "embedding_model": model_name,
        "spacy_model": spacy_model,
        "distance_threshold": distance_threshold,
        "by_surface": out_cards,
    }
    print(f"Writing {artifact}")
    with open(artifact, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    n_surfaces = len(out_cards)
    n_cards = sum(len(v) for v in out_cards.values())
    print(f"Done. Surfaces with cards: {n_surfaces}, total cards: {n_cards}")


def _stable_card_id(surface_norm: str, chunk_ids: List[str], cluster_index: int) -> str:
    h = hashlib.sha256(
        (surface_norm + "|" + ",".join(sorted(chunk_ids)) + "|" + str(cluster_index)).encode()
    ).hexdigest()[:12]
    safe = re.sub(r"[^a-z0-9]+", "_", surface_norm)[:40].strip("_") or "ent"
    return f"{safe}_{h}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build entity disambiguation cards (offline)")
    parser.add_argument("--chunks", "-c", required=True, help="Path to chunks.json")
    parser.add_argument("--output", "-o", required=True, help="Output directory (entity_cards.json written here)")
    parser.add_argument(
        "--model",
        "-m",
        default="Qwen/Qwen3-Embedding-0.6B",
        help="SentenceTransformer model (same as semantic index)",
    )
    parser.add_argument("--device", "-d", default=None, help="Device (cuda:0, cpu, ...)")
    parser.add_argument("--batch-size", "-b", type=int, default=32, help="Embedding batch size")
    parser.add_argument(
        "--spacy-model",
        default="en_core_web_sm",
        help="spaCy model name (install: python -m spacy download en_core_web_sm)",
    )
    parser.add_argument(
        "--distance-threshold",
        type=float,
        default=0.35,
        help="Agglomerative clustering cosine distance threshold (lower = more clusters)",
    )
    args = parser.parse_args()

    build_entity_cards(
        chunks_file=args.chunks,
        output_dir=args.output,
        model_name=args.model,
        spacy_model=args.spacy_model,
        device=args.device,
        batch_size=args.batch_size,
        distance_threshold=args.distance_threshold,
    )


if __name__ == "__main__":
    main()
