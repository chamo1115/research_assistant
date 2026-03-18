"""
Configuration for Intelligent Research Assistant
Agent-based RAG System with Google Gemini
"""

import os
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

class Config:
    """Central configuration for the Gemini RAG Agent"""
    
    # ========== API CONFIGURATION ==========
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    if not GOOGLE_API_KEY:
        raise ValueError("GOOGLE_API_KEY not found in .env file")
    
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
    if not TAVILY_API_KEY:
        print("⚠ Warning: TAVILY_API_KEY not found. Web search will be disabled.")
    
    # ========== PROJECT PATHS ==========
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    DOCUMENT_DIR = os.path.join(PROJECT_ROOT, "data")
    VECTOR_STORE_PATH = os.path.join(PROJECT_ROOT, "vector_store", "chroma_db")
    
    # ========== DOCUMENT PROCESSING ==========
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
    
    TEXT_SPLITTER = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    # ========== EMBEDDING CONFIGURATION ==========
    EMBEDDING_MODEL = "models/gemini-embedding-001"
    
    # ========== RETRIEVAL CONFIGURATION ==========
    RETRIEVER_K = 15
    
    # ========== GEMINI LLM CONFIGURATION ==========
    LLM_MODEL = "gemini-2.5-flash"
    LLM_TEMPERATURE = 0.1
    LLM_MAX_OUTPUT_TOKENS = 4096  # Increased for longer responses
    
    # ========== SAFETY SETTINGS ==========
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
    
    # ========== VALIDATION ==========
    @classmethod
    def validate_paths(cls):
        """Ensure required directories exist"""
        os.makedirs(cls.DOCUMENT_DIR, exist_ok=True)
        os.makedirs(os.path.dirname(cls.VECTOR_STORE_PATH), exist_ok=True)
        
        # Optional warning if no documents
        if os.path.exists(cls.DOCUMENT_DIR) and not os.listdir(cls.DOCUMENT_DIR):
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