"""Entity disambiguation tool — returns lightweight cards from offline entity_cards.json."""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple, TYPE_CHECKING

from arag.tools.base import BaseTool

if TYPE_CHECKING:
    from arag.core.context import AgentContext

try:
    import tiktoken

    HAS_TIKTOKEN = True
except ImportError:
    HAS_TIKTOKEN = False


def normalize_mention(text: str) -> str:
    return " ".join(text.strip().lower().split())


class DisambiguateEntityTool(BaseTool):
    """Lookup precomputed entity disambiguation cards by surface form."""

    def __init__(self, entity_cards_file: str):
        self.entity_cards_file = Path(entity_cards_file)
        self._by_surface: Dict[str, List[Dict[str, Any]]] = {}
        self._load()

        if not HAS_TIKTOKEN:
            raise ImportError("tiktoken required. Install: pip install tiktoken")
        self.tokenizer = tiktoken.encoding_for_model("gpt-4o")

    def _load(self) -> None:
        if not self.entity_cards_file.is_file():
            raise FileNotFoundError(f"Entity cards not found: {self.entity_cards_file}")
        with open(self.entity_cards_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        self._by_surface = data.get("by_surface", {})

    @property
    def name(self) -> str:
        return "disambiguate_entity"

    def get_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": "disambiguate_entity",
                "description": """Resolve ambiguous entity mentions using offline disambiguation cards.

Use this when keyword_search or semantic_search suggests the SAME surface string (e.g. a person or organization name) may refer to DIFFERENT real-world entities in different chunks—before you read_chunk and lock in the wrong referent.

Returns compact cards: entity type, a few distinguishing attributes (years, roles, co-occurring entities), and linked chunk IDs. Then use read_chunk on the relevant chunk IDs.

If only one card exists, the mention is still grounded to supporting chunk IDs.""",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "mention": {
                            "type": "string",
                            "description": "Entity surface form as it might appear in text (e.g. 'Michael Jordan', 'Apple').",
                        },
                        "top_k_cards": {
                            "type": "integer",
                            "description": "Max number of distinct entity cards to return (default: 10, max: 20).",
                            "default": 10,
                        },
                    },
                    "required": ["mention"],
                },
            },
        }

    def execute(
        self,
        context: "AgentContext",
        mention: str,
        top_k_cards: int = 10,
    ) -> Tuple[str, Dict[str, Any]]:
        top_k_cards = max(1, min(int(top_k_cards or 10), 20))
        key = normalize_mention(mention)
        cards = self._by_surface.get(key, [])

        if not cards:
            tool_result = (
                f"No disambiguation entries found for mention '{mention}'. "
                "Try keyword_search with alternate spellings or related terms, then read_chunk."
            )
            context.add_retrieval_log(
                tool_name="disambiguate_entity",
                tokens=len(self.tokenizer.encode(tool_result)),
                metadata={"mention": mention, "cards_found": 0},
            )
            return tool_result, {"retrieved_tokens": len(self.tokenizer.encode(tool_result)), "cards_found": 0}

        shown = cards[:top_k_cards]
        parts: List[str] = []
        for i, c in enumerate(shown, start=1):
            cid = c.get("card_id", "?")
            et = c.get("entity_type", "?")
            attrs = c.get("attributes") or []
            chunks = c.get("chunk_ids") or []
            attr_str = "; ".join(attrs) if attrs else "(no extracted attributes)"
            chunk_str = ", ".join(str(x) for x in chunks)
            parts.append(
                f"Card {i} — id={cid} | type={et} | attributes: {attr_str} | chunk_ids: [{chunk_str}]"
            )

        tool_result = f"Disambiguation for '{mention}' ({len(shown)} card(s)):\n\n" + "\n\n".join(parts)
        if len(cards) > top_k_cards:
            tool_result += f"\n\n({len(cards) - top_k_cards} more card(s) omitted; increase top_k_cards if needed.)"

        retrieved_tokens = len(self.tokenizer.encode(tool_result))
        context.add_retrieval_log(
            tool_name="disambiguate_entity",
            tokens=retrieved_tokens,
            metadata={
                "mention": mention,
                "cards_found": len(shown),
                "card_ids": [c.get("card_id") for c in shown],
            },
        )
        tool_log = {"retrieved_tokens": retrieved_tokens, "cards_found": len(shown)}
        return tool_result, tool_log
