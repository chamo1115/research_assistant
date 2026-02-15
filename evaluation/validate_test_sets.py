#!/usr/bin/env python3
"""
Validate test set JSON files for correct structure
"""

import json
import os
from pathlib import Path

def validate_test_set(filepath: Path) -> bool:
    """Validate a test set JSON file"""
    required_fields = {
        "question": str,
        "ground_truth": str,
        "context_required": list,
        "difficulty": str,
        "expected_metrics": dict,
        "category": str
    }
    
    required_metrics = ["faithfulness", "answer_relevance", "context_recall"]
    
    try:
        with open(filepath, 'r') as f:
            test_cases = json.load(f)
        
        if not isinstance(test_cases, list):
            print(f"❌ {filepath.name}: Root must be a list, got {type(test_cases)}")
            return False
        
        for i, test_case in enumerate(test_cases):
            # Check required fields
            for field, field_type in required_fields.items():
                if field not in test_case:
                    print(f"❌ {filepath.name}[{i}]: Missing field '{field}'")
                    return False
                if not isinstance(test_case[field], field_type):
                    print(f"❌ {filepath.name}[{i}]: Field '{field}' should be {field_type}, got {type(test_case[field])}")
                    return False
            
            # Check metrics
            metrics = test_case["expected_metrics"]
            for metric in required_metrics:
                if metric not in metrics:
                    print(f"❌ {filepath.name}[{i}]: Missing metric '{metric}'")
                    return False
                if not isinstance(metrics[metric], (int, float)):
                    print(f"❌ {filepath.name}[{i}]: Metric '{metric}' should be number, got {type(metrics[metric])}")
                    return False
            
            # Check difficulty values
            if test_case["difficulty"] not in ["easy", "medium", "hard"]:
                print(f"❌ {filepath.name}[{i}]: Invalid difficulty '{test_case['difficulty']}'")
                return False
        
        print(f"✅ {filepath.name}: Valid with {len(test_cases)} test cases")
        return True
        
    except json.JSONDecodeError as e:
        print(f"❌ {filepath.name}: Invalid JSON - {e}")
        return False
    except Exception as e:
        print(f"❌ {filepath.name}: Error - {e}")
        return False

def main():
    """Validate all test set files"""
    test_sets_dir = Path("evaluation/test_sets")
    
    if not test_sets_dir.exists():
        print("❌ Test sets directory not found")
        return
    
    print("🔍 Validating test sets...")
    print("=" * 50)
    
    valid_count = 0
    total_count = 0
    
    for filepath in test_sets_dir.glob("*.json"):
        if filepath.name == "__init__.py":
            continue
        
        total_count += 1
        if validate_test_set(filepath):
            valid_count += 1
    
    print("=" * 50)
    print(f"📊 Validation complete: {valid_count}/{total_count} files valid")
    
    if valid_count == total_count:
        print("🎉 All test sets are valid and ready for evaluation!")
    else:
        print("⚠ Some test sets need correction")

if __name__ == "__main__":
    main()