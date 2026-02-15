# Intelligent Research Assistant

RAG system for querying academic papers using Gemini and LangChain.

## Setup
1. Clone repo
2. `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and add your API key
4. Add PDFs to `data/` folder
5. Run `python ingest.py` to create vector store
6. Run `python app.py` for Streamlit interface

## Performance
Achieved 96-100% recall on test sets using LLM-as-judge evaluation.
