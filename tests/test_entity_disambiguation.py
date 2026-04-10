"""Tests for entity disambiguation tool and clustering helper."""

import json

import numpy as np

from arag.clustering import cluster_embeddings
from arag.core.context import AgentContext
from arag.tools.disambiguate_entity import DisambiguateEntityTool, normalize_mention


def test_normalize_mention():
    assert normalize_mention("  Michael   Jordan  ") == "michael jordan"


def test_cluster_embeddings_single():
    emb = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    assert cluster_embeddings(emb, distance_threshold=0.3) == [0]


def test_cluster_embeddings_two_groups():
    # Two orthogonal directions -> two clusters at low threshold
    emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.99, 0.01],
        ],
        dtype=np.float64,
    )
    labels = cluster_embeddings(emb, distance_threshold=0.35)
    assert len(set(labels)) == 2


def test_disambiguate_entity_tool(tmp_path):
    payload = {
        "version": 1,
        "by_surface": {
            "michael jordan": [
                {
                    "card_id": "c1",
                    "entity_type": "PERSON",
                    "attributes": ["1963", "NBA", "Chicago Bulls"],
                    "chunk_ids": ["10", "11"],
                },
                {
                    "card_id": "c2",
                    "entity_type": "PERSON",
                    "attributes": ["politician"],
                    "chunk_ids": ["20"],
                },
            ]
        },
    }
    p = tmp_path / "entity_cards.json"
    p.write_text(json.dumps(payload), encoding="utf-8")

    tool = DisambiguateEntityTool(entity_cards_file=str(p))
    ctx = AgentContext()
    text, log = tool.execute(ctx, mention="Michael Jordan", top_k_cards=10)

    assert "Card 1" in text and "Card 2" in text
    assert "chunk_ids: [10, 11]" in text or "10, 11" in text
    assert log["cards_found"] == 2
    assert ctx.total_retrieved_tokens > 0


def test_disambiguate_entity_missing(tmp_path):
    p = tmp_path / "entity_cards.json"
    p.write_text(json.dumps({"by_surface": {}}), encoding="utf-8")
    tool = DisambiguateEntityTool(entity_cards_file=str(p))
    text, _ = tool.execute(AgentContext(), mention="Nobody")
    assert "No disambiguation entries" in text
