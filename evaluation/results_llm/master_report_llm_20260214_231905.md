# RAG System Evaluation Report (LLM-Based)

**Generated:** 2026-02-14 23:19:05

## Overall Performance

| Test Set | Cases | Faithfulness | Relevance | Recall | Overall |
|----------|-------|--------------|-----------|--------|---------|
| ross-llm | 14/14 | 0.893 | 1.000 | 0.964 | 0.952 |
| planSys2 | 14/14 | 0.964 | 0.976 | 1.000 | 0.980 |
| roco_paper | 15/15 | 0.967 | 0.888 | 0.967 | 0.940 |
| dart-llm | 13/13 | 1.000 | 1.000 | 0.962 | 0.987 |
| multi-robot-sys | 13/13 | 1.000 | 1.000 | 0.962 | 0.987 |

## ross-llm Detailed Analysis

### Metrics Summary

**faithfulness:** μ=0.893, min=0.500, max=1.000

**relevance:** μ=1.000, min=1.000, max=1.000

**recall:** μ=0.964, min=0.500, max=1.000

**overall:** μ=0.952, min=0.833, max=1.000

### Performance by Difficulty

| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |
|------------|-------|--------------|-----------|--------|---------|
| easy | 4 | 0.750 | 1.000 | 1.000 | 0.917 |
| medium | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard | 4 | 0.875 | 1.000 | 0.875 | 0.917 |

## planSys2 Detailed Analysis

### Metrics Summary

**faithfulness:** μ=0.964, min=0.500, max=1.000

**relevance:** μ=0.976, min=0.660, max=1.000

**recall:** μ=1.000, min=1.000, max=1.000

**overall:** μ=0.980, min=0.833, max=1.000

### Performance by Difficulty

| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |
|------------|-------|--------------|-----------|--------|---------|
| easy | 4 | 1.000 | 0.915 | 1.000 | 0.972 |
| medium | 6 | 0.917 | 1.000 | 1.000 | 0.972 |
| hard | 4 | 1.000 | 1.000 | 1.000 | 1.000 |

## roco_paper Detailed Analysis

### Metrics Summary

**faithfulness:** μ=0.967, min=0.500, max=1.000

**relevance:** μ=0.888, min=0.000, max=1.000

**recall:** μ=0.967, min=0.500, max=1.000

**overall:** μ=0.940, min=0.667, max=1.000

### Performance by Difficulty

| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |
|------------|-------|--------------|-----------|--------|---------|
| easy | 3 | 0.833 | 0.553 | 1.000 | 0.796 |
| medium | 7 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard | 5 | 1.000 | 0.932 | 0.900 | 0.944 |

## dart-llm Detailed Analysis

### Metrics Summary

**faithfulness:** μ=1.000, min=1.000, max=1.000

**relevance:** μ=1.000, min=1.000, max=1.000

**recall:** μ=0.962, min=0.500, max=1.000

**overall:** μ=0.987, min=0.833, max=1.000

### Performance by Difficulty

| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |
|------------|-------|--------------|-----------|--------|---------|
| easy | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| medium | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard | 3 | 1.000 | 1.000 | 0.833 | 0.944 |

## multi-robot-sys Detailed Analysis

### Metrics Summary

**faithfulness:** μ=1.000, min=1.000, max=1.000

**relevance:** μ=1.000, min=1.000, max=1.000

**recall:** μ=0.962, min=0.500, max=1.000

**overall:** μ=0.987, min=0.833, max=1.000

### Performance by Difficulty

| Difficulty | Count | Faithfulness | Relevance | Recall | Overall |
|------------|-------|--------------|-----------|--------|---------|
| easy | 4 | 1.000 | 1.000 | 1.000 | 1.000 |
| medium | 6 | 1.000 | 1.000 | 1.000 | 1.000 |
| hard | 3 | 1.000 | 1.000 | 0.833 | 0.944 |
