import json
from typing import List, Dict, Any
from pathlib import Path


def load_scores(scores_path: str) -> List[Dict[str, Any]]:
    """Load scores from JSON file."""
    with open(scores_path, 'r') as f:
        return json.load(f)


def calculate_mean_recall(scores: List[Dict[str, Any]]) -> float:
    """Calculate mean Recall@10 across all traces."""
    if not scores:
        return 0.0
    recall_scores = [s.get('recall_at_10', 0.0) for s in scores]
    return sum(recall_scores) / len(recall_scores)


def calculate_median_recall(scores: List[Dict[str, Any]]) -> float:
    """Calculate median Recall@10 across all traces."""
    if not scores:
        return 0.0
    recall_scores = sorted([s.get('recall_at_10', 0.0) for s in scores])
    n = len(recall_scores)
    if n % 2 == 0:
        return (recall_scores[n // 2 - 1] + recall_scores[n // 2]) / 2
    return recall_scores[n // 2]


def calculate_pass_rate(scores: List[Dict[str, Any]], threshold: float = 0.7) -> float:
    """Calculate pass rate (percentage of traces above threshold)."""
    if not scores:
        return 0.0
    passed = sum(1 for s in scores if s.get('recall_at_10', 0.0) >= threshold)
    return (passed / len(scores)) * 100


def generate_report(scores: List[Dict[str, Any]], output_path: str = None) -> str:
    """Generate a formatted score report."""
    if not scores:
        report = "No evaluation scores available.\n"
        if output_path:
            with open(output_path, 'w') as f:
                f.write(report)
        return report

    mean_recall = calculate_mean_recall(scores)
    median_recall = calculate_median_recall(scores)
    pass_rate = calculate_pass_rate(scores, 0.7)
    pass_rate_90 = calculate_pass_rate(scores, 0.9)

    total_traces = len(scores)
    passed_70 = sum(1 for s in scores if s.get('recall_at_10', 0.0) >= 0.7)
    passed_90 = sum(1 for s in scores if s.get('recall_at_10', 0.0) >= 0.9)

    report = f"""
╔══════════════════════════════════════════════════════════════════╗
║                    SHL RECOMMENDER EVALUATION                    ║
║                         SCORE REPORT                             ║
╚══════════════════════════════════════════════════════════════════╝

OVERALL METRICS
────────────────────────────────────────────────────────────────────
  Total Traces Evaluated:     {total_traces}
  Mean Recall@10:             {mean_recall:.3f}
  Median Recall@10:           {median_recall:.3f}

THRESHOLD PERFORMANCE
────────────────────────────────────────────────────────────────────
  Pass Rate (≥70%):           {pass_rate:.1f}% ({passed_70}/{total_traces})
  Pass Rate (≥90%):           {pass_rate_90:.1f}% ({passed_90}/{total_traces})

PER-TRACE BREAKDOWN
────────────────────────────────────────────────────────────────────
"""
    for i, score in enumerate(scores, 1):
        persona = score.get('persona', f'Trace {i}')
        recall = score.get('recall_at_10', 0.0)
        status = "✓ PASS" if recall >= 0.7 else "✗ FAIL"
        report += f"  {i:2d}. {persona[:30]:<30} {recall:.3f}  {status}\n"

    report += f"""
════════════════════════════════════════════════════════════════════
  Mean Recall@10:             {mean_recall:.3f}
  Median Recall@10:           {median_recall:.3f}
  Pass Rate (≥70%):           {pass_rate:.1f}%
════════════════════════════════════════════════════════════════════
"""

    if output_path:
        with open(output_path, 'w') as f:
            f.write(report)

    return report


def print_score_report(scores: dict):
    """Legacy function for backward compatibility."""
    print("\n" + "=" * 50)
    print("EVALUATION SCORE REPORT")
    print("=" * 50)
    
    print("\nPer-Trace Scores:")
    for trace_name, score in scores.items():
        status = "PASS" if score >= 0.7 else "FAIL"
        print(f"  {trace_name}: {score:.3f} [{status}]")
    
    mean = sum(scores.values()) / len(scores) if scores else 0
    print(f"\nMean Recall@10: {mean:.3f}")
    
    passed = sum(1 for s in scores.values() if s >= 0.7)
    print(f"Pass Rate: {passed}/{len(scores)} ({100*passed/len(scores):.1f}%)")
    print("=" * 50)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python score_report.py <scores_file> [output_file]")
        sys.exit(1)

    scores_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else None
    
    try:
        scores = load_scores(scores_path)
        print(generate_report(scores, output_path))
    except json.JSONDecodeError:
        with open(scores_path, 'r') as f:
            scores = json.load(f)
        print_score_report(scores)
