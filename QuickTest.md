# Quick Test on Mac (CPU/MPS-safe)

This is a lightweight smoke-test flow to validate:

1. Existing 4-tool pipeline
2. Pipeline with the 5th tool (`disambiguate_entity`)

Use tiny limits and a small embedding model to avoid OOM on Mac.
The quick run below uses 5 curated MuSiQue questions with strong entity mentions so NER/entity-disambiguation is likely to be exercised.

## 0) Prerequisites

```bash
cd /Users/akshatmajila/arag
uv sync --extra full --extra entity
python -m spacy download en_core_web_sm
```

Set your API credentials (required for `batch_runner.py` and `eval.py`):

```bash
export ARAG_API_KEY="your-api-key"
export ARAG_BASE_URL="https://api.openai.com/v1"
export ARAG_MODEL="gpt-5-mini"
```

If you prefer `.env`, make sure it actually gets exported to your shell before running commands.

## 1) Build lightweight semantic index

```bash
uv run python scripts/build_index.py \
  --chunks data/musique/chunks.json \
  --output data/musique/index_small \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --device cpu \
  --batch-size 8
```

## 2) Create quick configs (isolated baseline vs entity-tool)

Create `configs/musique_quick_baseline.yaml`:

```yaml
llm:
  temperature: 0.0
  max_tokens: 2048
  reasoning_effort: "low"

embedding:
  model: "sentence-transformers/all-MiniLM-L6-v2"
  device: "cpu"
  batch_size: 8

agent:
  max_loops: 5
  max_token_budget: 32000
  verbose: false

data:
  questions_file: "data/musique/questions_ner_quick.json"
  chunks_file: "data/musique/chunks.json"
  index_dir: "data/musique/index_small_baseline"
```

Create `configs/musique_quick_entity.yaml`:

```yaml
llm:
  temperature: 0.0
  max_tokens: 2048
  reasoning_effort: "low"

embedding:
  model: "sentence-transformers/all-MiniLM-L6-v2"
  device: "cpu"
  batch_size: 8

agent:
  max_loops: 5
  max_token_budget: 32000
  verbose: false

data:
  questions_file: "data/musique/questions_ner_quick.json"
  chunks_file: "data/musique/chunks.json"
  index_dir: "data/musique/index_small_entity"
```

## 3) Prepare isolated index directories

Use separate index directories so baseline cannot accidentally auto-enable `disambiguate_entity`.

```bash
mkdir -p data/musique/index_small_baseline data/musique/index_small_entity
cp data/musique/index_small/sentence_index.pkl data/musique/index_small_baseline/sentence_index.pkl
cp data/musique/index_small/sentence_index.pkl data/musique/index_small_entity/sentence_index.pkl
```

Optional safety check before baseline run:

```bash
ls data/musique/index_small_baseline/entity_cards.json
# should print: No such file or directory
```

## 4) Run existing (4-tool) pipeline (baseline)

```bash
uv run python scripts/batch_runner.py \
  --config configs/musique_quick_baseline.yaml \
  --questions data/musique/questions_ner_quick.json \
  --output results/quick_baseline \
  --limit 5 --workers 1
```

## 5) Build entity cards for 5th tool (entity run only)

```bash
uv run python scripts/build_entity_cards.py \
  --chunks data/musique/chunks.json \
  --output data/musique/index_small_entity \
  --model sentence-transformers/all-MiniLM-L6-v2 \
  --device cpu \
  --batch-size 8 \
  --spacy-model en_core_web_sm \
  --distance-threshold 0.35
```

This writes:

- `data/musique/index_small_entity/entity_cards.json`

`batch_runner.py` auto-enables `disambiguate_entity` when this file exists under `index_dir`.

## 6) Run pipeline with 5th tool enabled

```bash
uv run python scripts/batch_runner.py \
  --config configs/musique_quick_entity.yaml \
  --questions data/musique/questions_ner_quick.json \
  --output results/quick_with_entity_tool \
  --limit 5 --workers 1
```

## 7) Evaluate both runs

```bash
uv run python scripts/eval.py \
  --predictions results/quick_baseline/predictions.jsonl \
  --workers 1

uv run python scripts/eval.py \
  --predictions results/quick_with_entity_tool/predictions.jsonl \
  --workers 1
```

## Common issues

- `ValueError: API key required`  
  Set `ARAG_API_KEY` in the current shell (`export ...`) before running.

- MPS/CUDA OOM while embedding  
  Use `--device cpu`, small model (`all-MiniLM-L6-v2`), and low `--batch-size`.

