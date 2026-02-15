#!/usr/bin/env python3
"""
Answer Relevance Evaluator using LLM-as-Judge
Measures if the answer directly addresses the question
"""
from evaluation.evaluators.llm_judge import LLMJudge

class RelevanceLLMEvaluator(LLMJudge):
    """Evaluates answer relevance using an LLM judge"""
    
    def __init__(self):
        super().__init__()
        self.name = "relevance_llm"
        self.description = "LLM-based relevance evaluation"
    
    def evaluate(self, question: str, answer: str, ground_truth: str = None) -> dict:
        """
        Evaluate if the answer addresses the question
        
        Scoring:
        1.0 - Perfectly relevant (directly answers the question)
        0.66 - Mostly relevant (addresses the question but misses some aspects)
        0.33 - Partially relevant (touches on the topic but doesn't answer)
        0.0 - Irrelevant (doesn't address the question at all)
        """
        
        system_prompt = """You are an expert evaluator for RAG systems.
Your task is to judge how RELEVANT an answer is to the given question.

DEFINITION: A relevant answer directly addresses what was asked. It doesn't need to be correct (that's faithfulness), just on-topic.

RULES:
- Score 1.0 if the answer directly and completely addresses the question
- Score 0.66 if the answer addresses the question but misses minor aspects
- Score 0.33 if the answer is on-topic but doesn't really answer the question
- Score 0.0 if the answer is completely off-topic

Note: "I cannot find information" is a valid answer for out-of-scope questions."""

        user_prompt = f"""QUESTION: {question}

ANSWER TO EVALUATE:
{answer}

Evaluate how relevant this answer is to the question.

Respond with:
SCORE: [1.0, 0.66, 0.33, or 0.0]
EXPLANATION: [Brief explanation of your score]"""

        response = self.llm.invoke(user_prompt).content
        score, explanation = self._parse_score(response)
        
        return {
            "score": score,
            "explanation": explanation,
            "raw_response": response
        }