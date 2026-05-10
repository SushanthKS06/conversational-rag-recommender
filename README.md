# SHL Conversational Assessment Recommender

A production-grade FastAPI service that recommends SHL assessments through conversational interaction. The system uses a hybrid retrieval approach combining semantic search with metadata filtering to provide accurate, grounded recommendations for hiring managers and recruiters.

## Overview

This project implements an intelligent assessment recommendation system that:

- Accepts natural language queries about hiring needs
- Classifies user intent (CLARIFY, RECOMMEND, REFINE, COMPARE, REFUSE)
- Retrieves relevant assessments using FAISS vector search + keyword filtering
- Validates all output URLs against a pre-scraped catalog to prevent hallucinations
- Enforces strict schema compliance via Pydantic models
- Limits conversations to 8 turns to prevent infinite loops

## Features

- **Conversational Interface**: Natural language interaction for hiring managers and recruiters
- **Hybrid Retrieval**: Semantic search (FAISS) + keyword filtering for high Recall@10
- **Intent Classification**: Rule-based classification (CLARIFY/RECOMMEND/REFINE/COMPARE/REFUSE)
- **URL Hallucination Prevention**: Validator ensures all URLs are from the scraped catalog
- **Schema Compliance**: Pydantic models enforce exact response format
- **Turn Cap**: Maximum 8 turns per conversation

## Project Structure

```
shl-recommender/
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI app, /health, /chat endpoints
│   ├── models.py            # Pydantic request/response models
│   ├── agent.py             # Core agent orchestration
│   ├── intent.py            # Intent classification logic
│   ├── retriever.py         # Hybrid FAISS retrieval
│   ├── prompt_builder.py    # System prompt assembly
│   ├── validator.py         # Post-LLM validation
│   ├── config.py            # Configuration management
│   └── llm_client.py        # LLM provider abstraction
├── catalog/
│   ├── __init__.py
│   ├── scraper.py           # Catalog scraper (httpx + BeautifulSoup)
│   ├── embedder.py          # FAISS index builder
│   ├── catalog.json         # Scraped catalog (114 assessments)
│   └── faiss_index/         # FAISS index files
│       ├── index.faiss
│       ├── index.pkl
│       └── embeddings.npy
├── prompts/
│   ├── system_prompt.txt    # Master system prompt
│   ├── clarify_examples.txt # Few-shot examples for clarify intent
│   ├── compare_examples.txt # Few-shot examples for compare intent
│   └── refuse_examples.txt  # Few-shot examples for refuse intent
├── tests/                   # Test suite
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_behaviors.py    # Behavior probe tests
│   ├── test_retrieval.py    # Retrieval tests
│   └── fixtures/
│       └── traces.json      # Test traces for evaluation
├── eval/                    # Evaluation harness
│   ├── run_eval.py          # Evaluation runner
│   └── score_report.py      # Score reporting
├── .env                     # Environment variables
├── .env.example             # Environment template
├── requirements.txt         # Python dependencies
├── Dockerfile               # Container definition
├── docker-compose.yml       # Docker Compose configuration
└── render.yaml              # Render deployment config
```

## Prerequisites

- Python 3.10+
- Groq API key (or compatible LLM provider)
- Docker (optional, for containerized deployment)

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and add your API key:

```bash
cp .env.example .env
# Edit .env with your GROQ_API_KEY
```

The `.env` file should contain:
```
GROQ_API_KEY=your_api_key_here
```

### 3. Generate Catalog and FAISS Index

The system requires a pre-scraped catalog and FAISS index for retrieval:

```bash
# Step 1: Scrape the SHL catalog
python catalog/scraper.py

# Step 2: Build FAISS index from scraped catalog
python catalog/embedder.py
```

This will create:
- `catalog/catalog.json` - 114 SHL assessments with metadata
- `catalog/faiss_index/index.faiss` - FAISS index file
- `catalog/faiss_index/index.pkl` - Metadata pickle file
- `catalog/faiss_index/embeddings.npy` - Embedding vectors

## Running the Application

### Local Development

Start the FastAPI server with hot reload:

```bash
uvicorn app.main:app --reload
```

The server will start at `http://localhost:8000`.

### Docker Deployment

Build and run using Docker Compose:

```bash
docker-compose up --build
```

### Verify Installation

Check the health endpoint:

```bash
curl http://localhost:8000/health
```

Expected response:
```json
{"status": "healthy"}
```

## API Endpoints

### GET /health

Returns the health status of the service.

**Response:**
```json
{
  "status": "healthy"
}
```

### POST /chat

The main endpoint for conversational assessment recommendations.

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "I'm hiring a software engineer"}
  ]
}
```

**Response:**
```json
{
  "reply": "Here are some recommendations...",
  "recommendations": [
    {
      "name": "Verify G+",
      "url": "https://www.shl.com/solutions/products/verify-g/",
      "test_type": "A"
    }
  ],
  "end_of_conversation": false
}
```

### Request Model

| Field | Type | Description |
|-------|------|-------------|
| messages | List[Message] | Conversation history |
| messages[].role | string | "user" or "assistant" |
| messages[].content | string | Message content |

### Response Model

| Field | Type | Description |
|-------|------|-------------|
| reply | string | Natural language response |
| recommendations | List[Recommendation] | Assessment recommendations |
| recommendations[].name | string | Assessment name |
| recommendations[].url | string | Assessment URL (validated) |
| recommendations[].test_type | string | Test type code (A/K/P/S/B/C) |
| end_of_conversation | bool | Whether conversation should end |

## Testing

Run the full test suite:

```bash
pytest tests/ -v
```

Run specific test files:

```bash
# Behavior tests
pytest tests/test_behaviors.py -v

# Retrieval tests
pytest tests/test_retrieval.py -v
```

## Evaluation

Evaluate the system against test traces:

```bash
python eval/run_eval.py tests/fixtures/traces.json http://localhost:8000
```

This will compute Recall@10 and behavior probe pass rates.

## Deployment

### Render Deployment

Deploy to Render using the included `render.yaml`:

```bash
render deploy
```

Ensure your Render environment has the `GROQ_API_KEY` configured.

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| GROQ_API_KEY | Yes | API key for LLM inference |

## Architecture Details

### Hybrid Retrieval

The system combines:
1. **Semantic Search**: FAISS vector search using `all-MiniLM-L6-v2` embeddings
2. **Metadata Filtering**: Hard filters on test_type, remote_testing, adaptive_support
3. **Reranking**: Results sorted by cosine similarity

### Intent Classification

Rule-based classification into 6 intents:
- **CLARIFY**: User query is too vague
- **RECOMMEND**: User wants assessment recommendations
- **REFINE**: User wants to modify previous recommendations
- **COMPARE**: User wants to compare two assessments
- **REFUSE**: User asks out-of-scope questions
- **CONCLUDE**: Conversation should end

### URL Hallucination Prevention

Three-layer defense:
1. Pre-flight heuristics catch obvious prompt injections
2. System prompt instructs LLM to only use catalog URLs
3. Post-response validator removes any URL not in the allowlist

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| FAISS IndexFlatIP | Exact nearest neighbor for small catalog (<500 items) |
| Hybrid Retrieval | Combines semantic similarity with metadata filtering |
| Intent Hints | Guides LLM response mode without extra API call |
| Temperature 0.1 | Near-deterministic for schema compliance |
| Groq | Fast LLM inference for <30s response time |
| 8 Turn Cap | Prevents infinite conversations while allowing refinement |

## Troubleshooting

### Common Issues

**No embeddings found:**
```
Run: python catalog/embedder.py
```

**LLM API errors:**
```
Check: GROQ_API_KEY is set in .env
Verify: API key has sufficient quota
```

**Import errors:**
```
Run: pip install -r requirements.txt
```

### Logging

Enable debug logging by setting:
```bash
export LOG_LEVEL=DEBUG
```

## License

This project is provided as-is for assessment recommendation purposes.
