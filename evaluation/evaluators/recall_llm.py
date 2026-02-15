#!/usr/bin/env python3
"""
Context Recall Evaluator using LLM-as-Judge
Measures if the retrieved context contains ALL information needed
THIS REPLACES your broken string-matching recall
"""
from evaluation.evaluators.llm_judge import LLMJudge

class RecallLLMEvaluator(LLMJudge):
    """Evaluates context recall using an LLM judge"""
    
    def __init__(self):
        super().__init__()
        self.name = "recall_llm"
        self.description = "LLM-based recall evaluation (semantic, not source-based)"
    
    def evaluate(self, question: str, ground_truth: str, retrieved_docs: list) -> dict:
        """
        Evaluate if retrieved context contains ALL information needed
        
        This is the FIX for your recall problem. It uses semantic understanding,
        NOT source matching or page number checking.
        
        Scoring:
        1.0 - FULL: Context contains all information needed
        0.5 - PARTIAL: Context contains some but not all information
        0.0 - NONE: Context contains none of the needed information
        """
        
        # Combine retrieved documents
        retrieved_text = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        system_prompt = """You are an expert evaluator for RAG retrieval systems.
Your task is to judge whether the RETRIEVED CONTEXT contains ALL information needed to answer the question.

CRITICAL: This is a SEMANTIC evaluation. Ignore formatting, page numbers, citations, or exact wording. Focus on whether the MEANING and FACTS are present in the context.

RULES:
- Score 1.0 (FULL) if ALL information in the ground truth is present in the context (paraphrasing is fine)
- Score 0.5 (PARTIAL) if SOME but not all information is present
- Score 0.0 (NONE) if NONE of the required information is present

Do NOT penalize for:
- Missing page numbers
- Different phrasing
- Different document structure
- Citation formatting differences

Only penalize if the actual factual content is missing."""

        user_prompt = f"""GROUND TRUTH ANSWER (what the correct answer should contain):
{ground_truth}

RETRIEVED CONTEXT (what the system found):
{retrieved_text}

QUESTION (for reference):
{question}

Does the retrieved context contain ALL information from the ground truth?

Consider semantic meaning, not exact words. If the same facts are present in different words, that counts as FULL.

Respond with ONE of:
FULL
PARTIAL
NONE

Then explain briefly."""

        response = self.llm.invoke(user_prompt).content.strip().upper()
        
        # Parse the response
        if "FULL" in response:
            score = 1.0
        elif "PARTIAL" in response:
            score = 0.5
        else:
            score = 0.0
        
        # Extract explanation (everything after the first line)
        lines = response.split('\n')
        explanation = lines[1] if len(lines) > 1 else "No explanation provided"
        
        return {
            "score": score,
            "recall": score,
            "explanation": explanation,
            "raw_response": response
        }