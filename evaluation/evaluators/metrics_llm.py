#!/usr/bin/env python3
"""
Metrics Aggregator using LLM-based evaluators
"""
from typing import Dict, Any, List
from langchain_core.documents import Document

from evaluation.evaluators.faithfulness_llm import FaithfulnessLLMEvaluator
from evaluation.evaluators.relevance_llm import RelevanceLLMEvaluator
from evaluation.evaluators.recall_llm import RecallLLMEvaluator

class LLMMetricsAggregator:
    """Aggregates all LLM-based evaluation metrics"""
    
    def __init__(self):
        self.faithfulness = FaithfulnessLLMEvaluator()
        self.relevance = RelevanceLLMEvaluator()
        self.recall = RecallLLMEvaluator()
    
    def evaluate_all(self,
                     question: str,
                     answer: str,
                     ground_truth: str,
                     retrieved_docs: List[Document]) -> Dict[str, Any]:
        """Run all LLM-based evaluations on a single query"""
        
        results = {
            "faithfulness": self.faithfulness.evaluate(question, answer, retrieved_docs),
            "relevance": self.relevance.evaluate(question, answer, ground_truth),
            "recall": self.recall.evaluate(question, ground_truth, retrieved_docs)
        }
        
        # Calculate overall score (simple average)
        overall = (
            results["faithfulness"]["score"] +
            results["relevance"]["score"] +
            results["recall"]["score"]
        ) / 3.0
        
        results["overall"] = round(overall, 3)
        
        return results
    
    def aggregate_results(self, all_results: List[Dict]) -> Dict[str, Any]:
        """Aggregate results across multiple test cases"""
        
        if not all_results:
            return {}
        
        aggregated = {
            "faithfulness": [],
            "relevance": [],
            "recall": [],
            "overall": []
        }
        
        for result in all_results:
            for metric in aggregated.keys():
                if metric in result:
                    value = result[metric]["score"] if isinstance(result[metric], dict) else result[metric]
                    aggregated[metric].append(value)
        
        summary = {
            "total_queries": len(all_results),
            "metrics": {}
        }
        
        for metric, scores in aggregated.items():
            if scores:
                summary["metrics"][metric] = {
                    "mean": round(sum(scores) / len(scores), 3),
                    "min": round(min(scores), 3),
                    "max": round(max(scores), 3)
                }
        
        return summary