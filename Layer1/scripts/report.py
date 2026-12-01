"""Report formatting and scoring for protocol validation results.

Handles printing human-readable reports and computing evaluation metrics.

Usage:
    from report import print_report, compute_metrics

    print_report(result, "path/to/protocol.py")
    metrics = compute_metrics(all_results)
"""

import os
from typing import Optional


def print_report(result: dict, protocol_path: Optional[str] = None):
    """Print a human-readable validation report for a single protocol.

    Args:
        result: Validation result dict from ProtocolValidator.validate().
        protocol_path: Path to protocol file (for display). If None,
            uses result["_file"].
    """
    if protocol_path is None:
        protocol_path = result.get("_file", "unknown")
    filename = os.path.basename(protocol_path)
    summary = result.get("summary", {})
    verdict = summary.get("verdict", "UNKNOWN")

    print(f"\n{'='*70}")
    print(f"PROTOCOL: {filename}")
    print(f"{'='*70}")
    print(f"  Assay type: {result.get('assay_type', 'unknown')} "
          f"({result.get('assay_confidence', '?')} confidence)")
    print(f"  Reasoning: {result.get('assay_reasoning', '')}")
    print(f"  Verdict: {verdict}")
    print(f"  Total violations: {summary.get('total_violations', 0)}")
    print(f"  Critical: {summary.get('critical_violations', 0)}")

    if summary.get("explanation"):
        print(f"  Explanation: {summary['explanation']}")

    violations = [r for r in result.get("rules_checked", [])
                  if r.get("status") == "VIOLATED"]

    if violations:
        print(f"\n  VIOLATIONS:")
        print(f"  {'Rule':<8} {'Severity':<10} {'Wells':<15} {'Evidence'}")
        print(f"  {'-'*70}")
        for v in violations:
            evidence = v.get("evidence", "")
            if len(evidence) > 45:
                evidence = evidence[:45] + "..."
            print(f"  {v['rule_id']:<8} {v.get('severity','?'):<10} "
                  f"{v.get('affected_wells','?'):<15} {evidence}")
    else:
        print(f"\n  No violations found.")


def compute_metrics(results: list) -> dict:
    """Compute evaluation metrics from a list of validation results.

    Args:
        results: List of result dicts from ProtocolValidator.validate().
            Each must have "_is_buggy" metadata field.

    Returns:
        Dict with keys: tp, fn, tn, fp, precision, recall, f1,
        correct_count, buggy_count, error_count.
    """
    correct = [r for r in results if not r.get("_is_buggy") and "_error" not in r]
    buggy = [r for r in results if r.get("_is_buggy") and "_error" not in r]
    errors = [r for r in results if "_error" in r]

    tp = sum(1 for r in buggy
             if r.get("summary", {}).get("verdict") == "FAIL")
    fn = sum(1 for r in buggy
             if r.get("summary", {}).get("verdict") == "PASS")
    tn = sum(1 for r in correct
             if r.get("summary", {}).get("verdict") == "PASS")
    fp = sum(1 for r in correct
             if r.get("summary", {}).get("verdict") == "FAIL")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {
        "tp": tp,
        "fn": fn,
        "tn": tn,
        "fp": fp,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correct_count": len(correct),
        "buggy_count": len(buggy),
        "error_count": len(errors),
    }


def print_summary(results: list):
    """Print evaluation summary for a batch of validation results.

    Args:
        results: List of result dicts from ProtocolValidator.validate().
    """
    metrics = compute_metrics(results)

    print(f"\n{'='*70}")
    print(f"EVALUATION SUMMARY: {len(results)} protocols")
    print(f"{'='*70}")
    print(f"  Correct protocols: {metrics['correct_count']}")
    print(f"  Buggy protocols:   {metrics['buggy_count']}")
    print(f"  Errors:            {metrics['error_count']}")
    print()
    print(f"  True Positives  (buggy caught):    {metrics['tp']}/{metrics['buggy_count']}")
    print(f"  False Negatives (buggy missed):     {metrics['fn']}/{metrics['buggy_count']}")
    print(f"  True Negatives  (correct passed):   {metrics['tn']}/{metrics['correct_count']}")
    print(f"  False Positives (correct flagged):  {metrics['fp']}/{metrics['correct_count']}")
    print()
    print(f"  Precision: {metrics['precision']:.3f}")
    print(f"  Recall:    {metrics['recall']:.3f}")
    print(f"  F1:        {metrics['f1']:.3f}")
