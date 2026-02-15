#!/usr/bin/env python3
"""
RAG System Evaluation Dashboard - LLM-Based Evaluation
Supports both single test set and full suite evaluation with master report generation
"""
import json
import sys
from pathlib import Path
from datetime import datetime
import argparse
import time
import random

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from query import IntelligentResearchAssistant
from evaluation.evaluators.metrics_llm import LLMMetricsAggregator

class LLMEvaluationDashboard:
    """Main evaluation controller using LLM judges"""
    
    def __init__(self):
        self.assistant = IntelligentResearchAssistant(verbose=False)
        self.metrics = LLMMetricsAggregator()
        self.results_dir = Path("evaluation/results_llm")
        self.results_dir.mkdir(exist_ok=True)
        self.runs_dir = self.results_dir / "runs"
        self.runs_dir.mkdir(exist_ok=True)
    
    def load_test_set(self, filepath: Path) -> list:
        """Load test cases from JSON file"""
        with open(filepath, 'r') as f:
            return json.load(f)
    
    def run_evaluation(self, test_set_path: Path) -> dict:
        """Run LLM-based evaluation on a test set"""
        
        print(f"\n📊 Evaluating with LLM judges: {test_set_path.name}")
        print("=" * 60)
        
        test_cases = self.load_test_set(test_set_path)
        results = []
        
        for i, test_case in enumerate(test_cases, 1):
            print(f"\n🔍 [{i}/{len(test_cases)}] {test_case['question'][:60]}...")
            
            # Get response from RAG system
            response = self.assistant.query(test_case['question'])
            
            # LLM-based evaluation
            evaluation = self.metrics.evaluate_all(
                question=test_case['question'],
                answer=response['answer'],
                ground_truth=test_case['ground_truth'],
                retrieved_docs=response['retrieved_chunks']
            )
            
            # Add metadata
            evaluation['metadata'] = {
                'question': test_case['question'],
                'difficulty': test_case.get('difficulty', 'unknown'),
                'category': test_case.get('category', 'unknown')
            }
            
            results.append(evaluation)
            
            # Print progress
            print(f"   ✅ Faith: {evaluation['faithfulness']['score']:.2f} | "
                  f"Rel: {evaluation['relevance']['score']:.2f} | "
                  f"Recall: {evaluation['recall']['score']:.2f} | "
                  f"Overall: {evaluation['overall']:.2f}")
            print(f"   📝 {evaluation['recall']['explanation']}")

            time.sleep(random.uniform(1, 3))  # Random delay between 1-3 seconds
        
        # Aggregate results
        summary = self.metrics.aggregate_results(results)
        summary['test_set'] = test_set_path.name
        summary['timestamp'] = datetime.now().isoformat()
        summary['total_cases'] = len(test_cases)
        summary['successful_cases'] = len(results)
        
        evaluation_results = {
            'summary': summary,
            'detailed_results': results
        }
        
        # Save results
        self._save_results(test_set_path.stem, evaluation_results)
        
        # Print summary
        print("\n" + "=" * 60)
        print("📊 EVALUATION SUMMARY")
        print("=" * 60)
        for metric, stats in summary['metrics'].items():
            print(f"{metric.capitalize()}: mean={stats['mean']:.3f}, "
                  f"min={stats['min']:.3f}, max={stats['max']:.3f}")
        
        return evaluation_results
    
    def run_full_suite(self) -> dict:
        """Run evaluation on all test sets and generate master report"""
        
        test_sets_dir = Path("evaluation/test_sets")
        test_files = [f for f in test_sets_dir.glob("*.json") if f.name != "__init__.py"]
        
        print("=" * 60)
        print("🚀 RAG SYSTEM EVALUATION SUITE (LLM-BASED)")
        print("=" * 60)
        print(f"Found {len(test_files)} test sets")
        
        all_results = {}
        
        for test_file in test_files:
            results = self.run_evaluation(test_file)
            all_results[test_file.stem] = results
        
        # Generate master report
        self._generate_master_report(all_results)
        
        return all_results
    
    def _save_results(self, test_name: str, results: dict):
        """Save evaluation results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{test_name}_{timestamp}.json"
        filepath = self.runs_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n💾 Results saved to: {filepath}")
    
    def _generate_master_report(self, all_results: dict):
        """Generate comprehensive evaluation report in markdown format"""
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = self.results_dir / f"master_report_llm_{timestamp}.md"
        
        with open(report_path, 'w') as f:
            f.write("# RAG System Evaluation Report (LLM-Based)\n\n")
            f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            
            # Overall performance table
            f.write("## Overall Performance\n\n")
            f.write("| Test Set | Cases | Faithfulness | Relevance | Recall | Overall |\n")
            f.write("|----------|-------|--------------|-----------|--------|---------|\n")
            
            for test_name, results in all_results.items():
                summary = results['summary']
                metrics = summary['metrics']
                
                f.write(f"| {test_name} | ")
                f.write(f"{summary['successful_cases']}/{summary['total_cases']} | ")
                f.write(f"{metrics['faithfulness']['mean']:.3f} | ")
                f.write(f"{metrics['relevance']['mean']:.3f} | ")
                f.write(f"{metrics['recall']['mean']:.3f} | ")
                f.write(f"{metrics['overall']['mean']:.3f} |\n")
            
            # Detailed analysis for each test set
            for test_name, results in all_results.items():
                f.write(f"\n## {test_name} Detailed Analysis\n\n")
                
                summary = results['summary']
                metrics = summary['metrics']
                
                f.write("### Metrics Summary\n\n")
                for metric_name, metric_stats in metrics.items():
                    f.write(f"**{metric_name}:** ")
                    f.write(f"μ={metric_stats['mean']:.3f}, ")
                    f.write(f"min={metric_stats['min']:.3f}, ")
                    f.write(f"max={metric_stats['max']:.3f}")
                    if 'std' in metric_stats:
                        f.write(f", σ={metric_stats['std']:.3f}")
                    f.write("\n\n")
                
                # Performance by difficulty
                f.write("### Performance by Difficulty\n\n")
                f.write("| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |\n")
                f.write("|------------|-------|--------------|-----------|--------|---------|\n")
                
                # Group results by difficulty
                difficulties = {}
                for result in results['detailed_results']:
                    diff = result['metadata']['difficulty']
                    if diff not in difficulties:
                        difficulties[diff] = []
                    difficulties[diff].append(result)
                
                for diff in ['easy', 'medium', 'hard']:
                    if diff in difficulties:
                        diff_results = difficulties[diff]
                        avg_faith = sum(r['faithfulness']['score'] for r in diff_results) / len(diff_results)
                        avg_rel = sum(r['relevance']['score'] for r in diff_results) / len(diff_results)
                        avg_recall = sum(r['recall']['score'] for r in diff_results) / len(diff_results)
                        avg_overall = sum(r['overall'] for r in diff_results) / len(diff_results)
                        
                        f.write(f"| {diff} | {len(diff_results)} | ")
                        f.write(f"{avg_faith:.3f} | {avg_rel:.3f} | ")
                        f.write(f"{avg_recall:.3f} | {avg_overall:.3f} |\n")
        
        print(f"\n📋 Master report generated: {report_path}")

def main():
    parser = argparse.ArgumentParser(description='RAG System Evaluation Dashboard (LLM-Based)')
    parser.add_argument('--test-set', type=str, help='Run evaluation on specific test set')
    parser.add_argument('--full', action='store_true', help='Run on all test sets')
    
    args = parser.parse_args()
    
    dashboard = LLMEvaluationDashboard()
    
    if args.full:
        dashboard.run_full_suite()
    elif args.test_set:
        test_path = Path(f"evaluation/test_sets/{args.test_set}")
        if not test_path.exists():
            test_path = Path(f"evaluation/test_sets/{args.test_set}.json")
        
        if test_path.exists():
            dashboard.run_evaluation(test_path)
        else:
            print(f"❌ Test set not found: {args.test_set}")
    else:
        print("Please specify --test-set <name> or --full")
        parser.print_help()

if __name__ == "__main__":
    main()