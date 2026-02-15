#!/usr/bin/env python3
"""
Faithfulness Evaluator using LLM-as-Judge
Measures if the answer is grounded in the retrieved context
"""
from evaluation.evaluators.llm_judge import LLMJudge

class FaithfulnessLLMEvaluator(LLMJudge):
    """Evaluates answer faithfulness using an LLM judge"""
    
    def __init__(self):
        super().__init__()
        self.name = "faithfulness_llm"
        self.description = "LLM-based faithfulness evaluation"
    
    def evaluate(self, question: str, answer: str, retrieved_docs: list) -> dict:
        """
        Evaluate if the answer is faithful to the retrieved context
        
        Scoring:
        1.0 - Fully faithful (all statements supported by context)
        0.5 - Partially faithful (some statements supported, some not)
        0.0 - Unfaithful (answer contradicts or adds info not in context)
        """
        
        # Combine retrieved documents into a single context
        context = "\n\n".join([doc.page_content for doc in retrieved_docs])
        
        system_prompt = """You are an expert evaluator for RAG systems. 
Your task is to judge whether an answer is FAITHFUL to the provided context.

DEFINITION: A faithful answer contains ONLY information that can be directly supported by the context. 
It does NOT hallucinate, add external knowledge, or contradict the context.

RULES:
- Score 1.0 if ALL information in the answer is present in or directly inferable from the context
- Score 0.5 if the answer is mostly faithful but has minor unsupported details
- Score 0.0 if the answer contains significant unsupported information or hallucinations

Be strict but fair. If the answer says "I cannot find information" when the context actually contains it, score 0.0."""

        user_prompt = f"""CONTEXT:
{context}

QUESTION: {question}

ANSWER TO EVALUATE:
{answer}

Evaluate the faithfulness of this answer to the provided context.

Respond with:
SCORE: [1.0, 0.5, or 0.0]
EXPLANATION: [Brief explanation of your score]"""

        response = self.llm.invoke(user_prompt).content
        score, explanation = self._parse_score(response)
        
        return {
            "score": score,
            "explanation": explanation,
            "raw_response": response
        }