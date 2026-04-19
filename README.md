# ER-A-RAG: Entity resolution for agentic retrieval

This repository accompanies the work **ER-A-RAG: Enhancing Agentic Retrieval Augmented Generation using Entity Resolution**. It implements an agentic retrieval workflow in the spirit of hierarchical tool interfaces, extended with an explicit entity grounding step to reduce alias fragmentation, entity collision, and broken multi-hop chains.


## What this codebase provides

1. A tool-augmented LLM agent that iterates retrieval, optional entity grounding, chunk reading, and answer generation under a token budget.
2. Four baseline retrieval interfaces: lexical keyword search, dense semantic search, full chunk read, plus LLM reasoning over tool outputs.
3. A fifth interface for entity-centric grounding: offline entity disambiguation cards are exposed to the model as the tool `disambiguate_entity` (the paper refers to this capability as **entity resolution** / `entity_resolution`).
4. Scripts to build a semantic index, optionally build entity cards from the corpus (NER plus embedding clustering), run batched evaluation with checkpoint resume, and score predictions.

## Agent tools

1. `keyword_search`: lexical match over chunked evidence.
2. `semantic_search`: dense retrieval over a precomputed sentence index.
3. `read_chunk`: fetch full chunk text for grounded answering.
4. LLM planner: selects tools and integrates evidence (prompts live under `src/arag/agent/prompts/`).
5. `disambiguate_entity`: resolves ambiguous surface mentions using `entity_cards.json` when present under the configured index directory (or a path set in config). If no entity cards file exists, this tool is not registered and the stack falls back to the four-tool setup.

## Requirements

1. Python 3.10 or newer.
2. Core dependencies from `pyproject.toml` (`requests`, `tiktoken`, `pyyaml`, `tqdm`, `numpy`).
3. Optional groups: `--extra full` for sentence transformers and index building; `--extra entity` for spaCy-based entity card construction; `--extra dev` for tests and linting.
4. API access for the LLM you configure via environment variables (OpenAI-compatible endpoints are supported through the project config).

## Environment variables

Set these before running `scripts/batch_runner.py` or `scripts/eval.py`:

1. `ARAG_API_KEY`: API key for your provider.
2. `ARAG_BASE_URL`: base URL for the chat completions API (for example `https://api.openai.com/v1`).
3. `ARAG_MODEL`: model name to use for the agent and for eval when applicable.

## Quick start

1. Install the package and extras, for example: `uv sync --extra full --extra entity` (or `pip install -e ".[full,entity]"` in a virtual environment).
2. If you use entity cards, download the spaCy model: `python -m spacy download en_core_web_sm`.
3. Prepare `data/chunks.json` and a JSON list of questions in the format expected by `scripts/batch_runner.py` (see `configs/example.yaml` for paths).
4. Build the semantic index: `python scripts/build_index.py --chunks <path/to/chunks.json> --output <index_dir> --model <embedding_model> --device cpu` (adjust `--device` for CUDA or MPS if available).
5. Optional: build entity cards into the same index directory: `python scripts/build_entity_cards.py --chunks <path/to/chunks.json> --output <index_dir> --model <embedding_model> --device <device>` so that `entity_cards.json` exists next to `sentence_index.pkl`.
6. Copy and edit `configs/example.yaml` (or use `configs/musique_quick_entity.yaml` for the small MuSiQue-style quick test) to point `data.chunks_file`, `data.questions_file`, and `data.index_dir` at your artifacts.
7. Run evaluation: `python scripts/batch_runner.py --config <your.yaml> --questions <questions.json> --output results/<run_name>`.

For a concise CPU-oriented smoke test and paired baseline versus entity-tool configs, see `QuickTest.md`.

## Evaluation outputs

1. `scripts/batch_runner.py` writes `predictions.jsonl` under the chosen output directory (one JSON object per question, including trajectories and retrieval logs when enabled).
2. `scripts/eval.py` reads those predictions and can compute accuracy-style metrics using the configured LLM as a judge plus string containment checks.

## Repository layout (high level)

1. `src/arag/`: core config, LLM client, agent loop, and tool implementations.
2. `scripts/`: index build, entity card build, batch runner, and evaluation.
3. `configs/`: YAML examples for experiments.
4. `tests/`: import and entity disambiguation tests.

## Citation

If you use this code with the ER-A-RAG paper, please cite that work and, where relevant, the A-RAG baseline reference from your bibliography.
