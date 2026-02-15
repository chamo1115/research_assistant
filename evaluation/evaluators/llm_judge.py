#!/usr/bin/env python3
"""
LLM-as-Judge base class for RAG evaluation
Uses Gemini to evaluate faithfulness, relevance, and recall
"""
from langchain_google_genai import ChatGoogleGenerativeAI
from config import config

class LLMJudge:
    """Base class for LLM-based evaluation"""
    
    def __init__(self, model_name=config.LLM_MODEL):
        """Initialize the judge LLM"""
        self.llm = ChatGoogleGenerativeAI(
            model=model_name,
            temperature=0.0,  # Zero temperature for consistent scoring
            google_api_key=config.GOOGLE_API_KEY,
            max_output_tokens=1024
        )
    
    def _create_judge_prompt(self, system_prompt: str, user_prompt: str) -> str:
        """Create a structured prompt for the judge"""
        return f"""
{system_prompt}

{user_prompt}

IMPORTANT: Respond with ONLY the score and a brief explanation in this format:
SCORE: [number]
EXPLANATION: [one sentence explanation]
"""
    
    def _parse_score(self, response: str) -> tuple:
        """Parse score and explanation from LLM response"""
        lines = response.strip().split('\n')
        score = 0.0
        explanation = "No explanation provided"
        
        for line in lines:
            if line.startswith("SCORE:"):
                try:
                    score = float(line.replace("SCORE:", "").strip())
                except:
                    score = 0.0
            elif line.startswith("EXPLANATION:"):
                explanation = line.replace("EXPLANATION:", "").strip()
        
        return score, explanation