# Initial MVP Release

**Version:** v0.1.0

## Summary

This is the first MVP release of the Alternative Asset NLP Signal Engine. The
project transforms financial news into explainable alternative asset
investment signals using LLM information extraction, multilingual semantic
event matching, a financial rule layer, targeted FinBERT sentiment, score
fusion, and Alpha factor inference.

## Features

- RSS and Yahoo Finance news ingestion
- Multilingual document processing
- LLM information extraction with a controlled schema
- Semantic event matching with `intfloat/multilingual-e5-small`
- Financial event knowledge base and rule scoring
- Targeted FinBERT sentiment analysis
- Score fusion: `final_score = 0.6 * FinBERT + 0.4 * Rule`
- Alpha factor inference: Policy / Capital Flow / Credit / Operations / Macro
- Explainable Markdown and HTML investment reports
- End-to-end validation and extraction-quality analysis scripts

## Models

- `intfloat/multilingual-e5-small` (embeddings)
- `yiyanghkust/finbert-tone` and `yiyanghkust/finbert-tone-chinese` (sentiment)

Both model families are downloaded from Hugging Face on first execution.

## Known Limitations

- The LLM-controlled vocabulary is primarily Chinese; English finance news
  has lower extraction coverage.
- Yahoo Finance can intermittently return bot pages or 403 responses.
- Live scheduled ingestion and production telemetry are planned for later
  releases.
