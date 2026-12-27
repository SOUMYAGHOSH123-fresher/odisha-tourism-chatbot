# Odisha Tourism Knowledge & Chatbot System

A knowledge-driven assistant providing detailed, authentic information regarding Odisha's tourism destinations, culture, heritage, festivals, cuisine, and history.

## Project Structure

```
Odisha_Tourisum_chatbot/
├── data/
│   ├── raw/             # Put your Odisha tourism PDF files here
│   └── processed/       # Extracted & cleaned text / JSON outputs
├── src/
│   ├── __init__.py
│   ├── extract.py       # Step 1: PDF text extraction logic
│   ├── chunk.py         # Step 2: Custom chunking implementation
│   ├── embed.py         # Step 3: Vector embeddings & index creation
│   └── retrieve.py      # Step 4: Semantic search & retrieval
├── notebooks/           # Interactive testing / scratchpad
├── requirements.txt     # Python dependencies
└── README.md
```

## Roadmap

1. **Step 1: Document Ingestion** - Place Odisha tourism PDFs into `data/raw/`.
2. **Step 2: PDF Text Extraction** - Write extraction logic in `src/extract.py`.
3. **Step 3: Chunking & Text Splitting** - Implement chunking logic in `src/chunk.py`.
4. **Step 4: Vector Embeddings & Indexing** - Convert chunks to embeddings and store in ChromaDB.
5. **Step 5: Retrieval & Q&A Generation** - Query relevant chunks and synthesize answers.
6. **Step 6: User Interface** - Streamlit / Terminal interface.
