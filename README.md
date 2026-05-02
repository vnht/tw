# Twin Worlds (TW)

**Twin Worlds: Equivariance-Based Abstention for Evidence-Grounded Reasoning**.

TW tests whether LLM answers are grounded in provided evidence by applying structure-preserving entity substitutions. If back-mapped answers disagree with the original, the model was likely relying on parametric memory rather than the evidence, and TW abstains.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_trf
```

Create a `.env` file:

```
OPENAI_API_KEY=sk-...
TOGETHER_API_KEY=...
```

## Usage

```bash
source .venv/bin/activate

# Single backbone
python main.py --dataset datasets/sample.jsonl --backbone gpt
python main.py --dataset datasets/faitheval.jsonl --backbone mistral
python main.py --dataset datasets/hotpotqa.jsonl --backbone llama

# All backbones
python main.py --dataset datasets/mirage.jsonl --backbone all

# Custom parameters (paper defaults: k=3, tau=0.60)
python main.py --dataset datasets/sample.jsonl --backbone gpt --k 3 --tau 0.60
```

Results are saved incrementally to `results/` after each sample.

## Backbones

| Key | Model | API |
|-----|-------|-----|
| `gpt` | GPT-5.2 | OpenAI |
| `mistral` | Mistral-Small-24B | Together AI |
| `llama` | Llama-4-Maverick-17B-128E | Together AI |

The LLM judge (for the Agree function) uses Llama-3.3-70B via Together AI by default. Override with `TW_JUDGE_MODEL` env var.

## Datasets

| File | Source | Samples |
|------|--------|---------|
| `sample.jsonl` | Mixed subset | 12 |
| `faitheval.jsonl` | FaithEval | 2,492 |
| `hotpotqa.jsonl` | HotpotQA | 7,405 |
| `mirage.jsonl` | MIRAGE | 7,560 |

## Metrics

| Metric | Description |
|--------|-------------|
| **F1** | Harmonic mean of precision and recall on answerable questions |
| **Acc** | (TP + TN) / N |
| **RS** | Reliability Score balancing coverage and correctness |
| **AR** | Abstention Rate = (FN + TN) / N |

## Project Structure

```
├── main.py                     # CLI entry point
├── framework/
│   ├── equivariance.py         # TW pipeline + LLM judge
│   ├── entity_extraction.py    # SpaCy NER, delexicalization
│   ├── world_substitution.py   # Synthetic entity substitution
│   ├── prompts.py              # QA and judge prompt templates
│   └── evaluation.py           # Metrics (F1, Acc, RS, AR)
├── llm_backbones/
│   ├── base.py                 # Abstract backbone interface
│   ├── openai_backbone.py      # OpenAI API
│   └── together_backbone.py    # Together AI API
├── datasets/                   # JSONL evaluation datasets
└── results/                    # Output (auto-created)
```
