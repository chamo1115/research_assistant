# 📚 Intelligent Research Assistant

An agent-based RAG (Retrieval-Augmented Generation) system that answers questions from your personal research papers and falls back to web search when needed. Built with LangChain v1.0, Google Gemini, and Tavily search.

## ✨ Features

- **📄 PDF Question Answering** – Upload your research papers and ask questions about them
- **🌐 Smart Web Fallback** – Automatically searches the web when information isn't in your documents
- **🧠 Conversation Memory** – Remembers context across follow-up questions
- **🔍 Source Citations** – Every answer includes references to the actual source documents
- **📊 Evaluation Framework** – Tools to test and measure your RAG system's performance

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/chamo1115/research_assistant.git
cd research_assistant
```

### 2. Set up your environment
```bash
# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Add your API keys
Create a `.env` file in the root directory:
```bash
GOOGLE_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here  # Optional, but enables web search
```
- Get a Gemini API key: [Google AI Studio](https://makersuite.google.com/app/apikey)
- Get a free Tavily API key: [Tavily](https://app.tavily.com)

### 4. Add your PDFs
Place your research papers (PDF, TXT, or MD files) in the `data/` folder:
```bash
cp /path/to/your/papers/*.pdf data/
```

### 5. Ingest your documents
```bash
python ingest.py
```
This processes your PDFs and creates a searchable vector database.

### 6. Launch the app
```bash
streamlit run app.py
```
Your browser will open automatically to `http://localhost:8501`

## 🎯 Usage Examples

Once the app is running, try asking:

- "What are the main contributions of this paper?"
- "Compare the methodologies across these papers"
- "What are the latest developments in this field?" (triggers web search)
- Follow up with: "What were the key results again?" (tests memory)

## 🧪 Evaluating Your System

The `evaluation/` folder contains tools to measure how well your RAG system performs. The included test cases were built for specific papers, so **you'll need to create your own test cases** for your documents.

### To create your own evaluation:

1. Place your test questions in `evaluation/test_sets/` using the JSON format shown in the existing files
2. Run evaluation on a single test set:
   ```bash
   python evaluation/dashboard_llm.py --test-set your_test_set.json
   ```
3. Run evaluation on all test sets:
   ```bash
   python evaluation/dashboard_llm.py --full
   ```

The evaluator uses Gemini as a judge to measure:
- **Faithfulness** – Is the answer grounded in the documents?
- **Relevance** – Does it actually answer the question?
- **Recall** – Did we retrieve all the needed information?

## 📁 Project Structure

```
research_assistant/
├── app.py                 # Streamlit web interface
├── query.py               # Main agent logic
├── ingest.py              # Document processing pipeline
├── config.py              # Configuration settings
├── requirements.txt       # Dependencies
├── data/                  # Add your PDFs here (empty in repo)
├── vector_store/          # Created after ingestion (ignored by git)
└── evaluation/            # Testing and evaluation tools
    ├── test_sets/         # Your custom test cases go here
    ├── dashboard_llm.py   # Evaluation runner
    └── evaluators/        # LLM-as-judge metrics
```

## 🔧 How It Works

1. **Document Processing** – Your PDFs are split into chunks and embedded using Google's Gemini embeddings
2. **Smart Retrieval** – When you ask a question, the system finds the most relevant chunks
3. **Agent Decision** – The LangChain agent decides whether to:
   - Answer from your documents (and cite them)
   - Search the web via Tavily (for external information)
4. **Memory** – The conversation history is preserved, so follow-up questions work naturally
5. **Response** – You get a clean answer with source citations that expand to show the original text

## 🛠️ Requirements

- Python 3.10+
- Google Gemini API key
- Tavily API key (optional, for web search)

## 🤝 Contributing

Found a bug or want to improve something? Feel free to open an issue or submit a pull request!

## 📝 License

MIT License – use freely, modify, and share.

## 🙏 Acknowledgments

- Built with [LangChain](https://langchain.com)
- Powered by [Google Gemini](https://deepmind.google/technologies/gemini/)
- Web search by [Tavily](https://tavily.com)

