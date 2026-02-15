"""
Configuration for Intelligent Research Assistant (IRA) - Phase 1
RAG System with Google Gemini
"""

import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Load environment variables
load_dotenv()

class Config:
    """Central configuration for the Gemini RAG pipeline"""
    
    # ========== API CONFIGURATION ==========
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file")
    
    # ========== PROJECT PATHS ==========
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    DOCUMENT_DIR = os.path.join(PROJECT_ROOT, "data")
    VECTOR_STORE_PATH = os.path.join(PROJECT_ROOT, "vector_store", "chroma_db")
    EVALUATION_DIR = os.path.join(PROJECT_ROOT, "evaluation")
    
    # ========== DOCUMENT PROCESSING ==========
    # Supported file extensions
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
    
    # Text splitting configuration
    TEXT_SPLITTER = RecursiveCharacterTextSplitter(
        chunk_size=1000,           # Size of each chunk
        chunk_overlap=200,         # Overlap between chunks
        length_function=len,
        separators=["\n\n", "\n", " ", ""]  # Splitting hierarchy
    )
    
    # ========== EMBEDDING CONFIGURATION ==========
    EMBEDDING_MODEL = "models/gemini-embedding-001"  # Gemini embedding model
    
    # ========== RETRIEVAL CONFIGURATION ==========
    RETRIEVER_K = 15  # Number of chunks to retrieve
    SIMILARITY_THRESHOLD = 0.7  # Minimum similarity score
    
    # ========== GEMINI LLM CONFIGURATION ==========
    # Model choices: "gemini-1.5-pro-latest" or "gemini-1.5-flash-latest"
    LLM_MODEL = "gemini-2.5-flash"  # Faster and cheaper
    LLM_TEMPERATURE = 0.1  # Lower temperature for more factual responses
    LLM_MAX_OUTPUT_TOKENS = 1024
    
    # Safety settings (adjust based on your needs)
    SAFETY_SETTINGS = [
        {
            "category": "HARM_CATEGORY_HARASSMENT",
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_HATE_SPEECH", 
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
            "threshold": "BLOCK_NONE"
        },
        {
            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
            "threshold": "BLOCK_NONE"
        }
    ]
    
    # ========== PROMPT TEMPLATES ==========
    QA_PROMPT_TEMPLATE = """You are an Intelligent Research Assistant. Your task is to answer questions based ONLY on the provided context.

CONTEXT:
{context}

QUESTION: {question}

INSTRUCTIONS:
1. Answer the question using ONLY information from the context above
2. If the context doesn't contain relevant information, say: "I cannot find relevant information in the provided documents."
3. Always cite your sources using [Source: filename, page X]
4. Keep answers concise but complete
5. Do not make up information or use external knowledge

ANSWER:"""
    
    # ========== LOGGING CONFIGURATION ==========
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    # ========== VALIDATION ==========
    @classmethod
    def validate_paths(cls):
        """Ensure required directories exist"""
        os.makedirs(cls.DOCUMENT_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(cls.VECTOR_STORE_PATH), exist_ok=True)
        os.makedirs(cls.EVALUATION_DIR, exist_ok=True)
        
        # Check if documents exist
        if not os.listdir(cls.DOCUMENT_DIR):
            print(f"⚠ Warning: No documents found in {cls.DOCUMENT_DIR}")
            print(f"  Please add PDFs or text files to the 'data/' folder")
    
    @classmethod
    def validate_api_key(cls):
        """Validate Google API key format"""
        if not cls.GOOGLE_API_KEY.startswith("AIza"):
            print("⚠ Warning: API key doesn't start with 'AIza'")
            print("  Make sure you're using a valid Google Gemini API key")
        return True

# Initialize and validate
config = Config()
Config.validate_paths()
Config.validate_api_key()