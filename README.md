# Alternative Asset NLP Signal Engine

Event-driven NLP for alternative asset investment Alpha signals.

A lightweight NLP pipeline that transforms financial news into explainable
alternative asset investment signals through information extraction, semantic
event matching, financial knowledge rules, targeted sentiment analysis and
Alpha inference.

---

## Highlights

- Event-driven alternative asset analysis instead of document-level sentiment.
- Domain-specific information extraction using an LLM schema.
- Lightweight semantic event matching with multilingual embeddings.
- Financial rule layer for explainable event scoring.
- Targeted FinBERT sentiment instead of global document sentiment.
- Score fusion between rule-based knowledge and financial language models.
- Alpha factor inference (Policy / Capital Flow / Credit / Operations / Macro).
- Explainable investment reports with event contribution analysis.
- Fully modular NLP pipeline for future expansion.

## Architecture

```text
                        Data Connectors (RSS / Yahoo Finance)
                                  |
                                  v
                    LLM Information Extraction
         (Asset / Entity / Region / Industry / Keywords)
                                  |
                                  v
                     Sentence Window Construction
                                  |
                                  v
                  Semantic Event Matching (E5-small)
                                  |
                                  v
                  Financial Event Knowledge Base
                  (Rule Layer + Synonym Mapping)
                                  |
                                  v
                    Rule-based Financial Scoring
                                  |
                                  v
                     Targeted FinBERT Sentiment
                                  |
                                  v
                           Score Fusion
                      (Rule 0.4 + FinBERT 0.6)
                                  |
                                  v
                    Alpha Factor Inference
          (Policy / Capital Flow / Credit /
           Operations / Macro)
                                  |
                                  v
                    Alternative Asset Signals in
                 Explainable Markdown / HTML Report
```

## Project Structure

```text
Alternative-Asset-NLP-Signal-Engine/
|
|-- README.md
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|-- .env.example
|
|-- config/
|-- connectors/
|-- extraction/
|-- semantic_matching/
|-- rule_layer/
|-- sentiment/
|-- aggregation/
|-- reporting/
|
|-- examples/
|      example_report.md
|      example_report.html
|
|-- docs/
|      architecture.png (planned)
|
`-- src/
```

The implementation follows a clean-architecture layout under `src/aaip/`.
The high-level modules map to the actual code as follows:

| Public module | Implementation |
|---|---|
| `connectors` | `src/aaip/connectors/` |
| `extraction` | `src/aaip/nlp/llm_extractor.py` |
| `semantic_matching` | `src/aaip/nlp/semantic_matcher.py` |
| `rule_layer` | `src/aaip/nlp/rule_scorer.py` + `config/event_rule_layer.csv` |
| `sentiment` | `src/aaip/nlp/targeted_sentiment.py` |
| `aggregation` | `src/aaip/nlp/asset_signal_builder.py` |
| `reporting` | `src/aaip/reporting/` |

## Current Features

- [x] RSS financial news ingestion
- [x] Yahoo Finance news ingestion
- [x] Multilingual document processing
- [x] LLM information extraction
- [x] Semantic event matching
- [x] Financial rule layer
- [x] Targeted sentiment analysis
- [x] Score fusion
- [x] Alpha factor inference
- [x] Explainable reports

The MVP is now complete.

## Models

```text
embedding_model:
  intfloat/multilingual-e5-small

sentiment_model:
  yiyanghkust/finbert-tone
  yiyanghkust/finbert-tone-chinese
```

Both models are automatically downloaded from Hugging Face during the first
execution. The model weights are not stored in this repository.

## Installation

Requirements: Python 3.12+.

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows

pip install -r requirements.txt
cp .env.example .env
```

Then edit `.env` and set at least:

```text
AAIP_LLM_API_KEY=your-deepseek-api-key
AAIP_LLM_MODEL=deepseek-chat
```

## Quick Start

Build or refresh the local sample cache from the live connectors:

```bash
python scripts/test_llm_extraction.py
```

Run the event pipeline on the sample documents and generate the research
report:

```bash
python scripts/test_event_pipeline.py
```

Run the end-to-end validation on live RSS and Yahoo Finance articles (up to
100 documents from the last 7 days):

```bash
python scripts/run_end_to_end_validation.py
```

Generate the extraction-quality analysis after a validation run:

```bash
python scripts/generate_extraction_analysis.py
```

Start the FastAPI service:

```bash
uvicorn aaip.main:app --reload --host 0.0.0.0 --port 8000
```

## Example Report

- [example_report.md](examples/example_report.md)
- [example_report.html](examples/example_report.html)

The example report demonstrates the expected output format: executive summary,
asset analysis, event contribution analysis, Alpha exposure, signal confidence,
and article-level detail.

## Roadmap

- Scheduled live ingestion for RSS and Yahoo Finance connectors
- Statistics stage with production-grade telemetry
- Additional connectors (PDF, Hansheng, custom APIs)
- Model evaluation and regression suites
- Extended multilingual vocabulary and event alias coverage
- API and observability polish

## License

MIT. See [LICENSE](LICENSE).

## Disclaimer

This project is an experimental research tool. It does not provide investment
advice, and its outputs should not be used as the sole basis for any financial
decision. Model outputs, semantic matches, rule scores, and Alpha labels are
probabilistic and may contain errors.
