# Odisha Tourism AI Guide & Chatbot

A RAG- and multi-agent-powered assistant for Odisha tourism, heritage, culture, festivals, cuisine, and trip planning. Combines local PDF knowledge retrieval, AutoGen multi-agent planning, live web search fallback (Tavily), and a FastAPI web interface.

## Features

- **RAG Knowledge Retrieval** — PDF extraction, chunking, embeddings (`fastembed` / OpenAI), and semantic retrieval with budgeted context and source citations.
- **Multi-Agent Trip Planning** — AutoGen-based routing and planning agents (`src/agents/`) for itineraries, travel options, hotels, trains, flights, and weather.
- **Live Web Search Fallback** — Tavily search integration (`src/tools/tavily_search.py`) for up-to-date information.
- **FastAPI Web App** — Interactive chat and places UI served with Jinja2-style HTML templates, static assets, user accounts (salted `scrypt` password hashing), and SQLite/PostgreSQL persistence.
- **PDF Dry-Run Evaluation & Telemetry** — Inspect retrieval results, evaluate uploaded PDFs without persisting them, and monitor latency/token usage.

## Project Structure

```
Odisha_Tourisum_chatbot/
├── data/
│   ├── raw/                 # Source Odisha tourism PDFs (gitignored)
│   └── processed/           # Extracted chunks, vector store & SQLite DB (gitignored)
├── src/
│   ├── api.py               # FastAPI server & HTTP endpoints
│   ├── extract.py           # PDF text extraction
│   ├── chunk.py             # Text chunking & splitting
│   ├── embeddings.py        # Vector embedding generation
│   ├── retrieve.py          # Semantic search & context budgeting
│   ├── chat.py              # Chat generation (Groq / OpenAI)
│   ├── db.py                # SQLite / PostgreSQL persistence & auth
│   ├── places.py            # Places data & dynamic image lookup
│   ├── hotels.py            # Hotel recommendations
│   ├── trains.py            # Train recommendations
│   ├── weather.py           # Weather helper
│   ├── schemas.py           # Pydantic schemas
│   ├── validators.py        # Input & domain validators
│   ├── agents/
│   │   ├── router.py        # Intent router & follow-up suggestions
│   │   └── planning_travel.py # AutoGen multi-agent planner
│   └── tools/
│       ├── flights.py       # Flight lookup tool
│       ├── tavily_search.py # Tavily live web search tool
│       └── travel_tools.py  # Shared travel agent tools
├── static/
│   ├── css/                 # Stylesheets
│   ├── js/                  # Frontend logic
│   └── images/              # Place images & watermark SVG (cache/ is gitignored)
├── templates/               # Web UI HTML templates
├── tests/                   # Automated unit & integration tests
├── .env.example             # Environment variable template
├── requirements.txt         # Python dependencies
└── README.md
```

## Setup

1. **Create and activate a virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables**
   ```bash
   cp .env.example .env
   ```
   Fill in the API keys you plan to use (`GROQ_API_KEY`, `OPENAI_API_KEY`, `TAVILY_API_KEY`, etc.). Never commit `.env`.

4. **Add source documents (optional)**
   Place Odisha tourism PDFs in `data/raw/` and run your ingestion pipeline (`extract.py` → `chunk.py` → `embeddings.py`).

## Running the App

```bash
uvicorn src.api:app --reload --port 8080
```

Then open `http://localhost:8080` in your browser.

## Running Tests

```bash
python3 -m unittest discover -s tests
```
