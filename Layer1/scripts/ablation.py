#!/usr/bin/env python3
"""Layer 1 ablation: hybrid (rules + LLM) against LLM-only and rules-only."""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dotenv import load_dotenv
load_dotenv()

import prompts
from rules import RuleDatabase
from validator import ProtocolValidator, SYSTEM_PROMPT, USER_PROMPT_TEMPLATE


LLM_ONLY_SYSTEM = prompts.load("llm_only_system_prompt")
LLM_ONLY_USER = prompts.load("llm_only_user_prompt")


# ── Rules-only checker (no LLM) ──────────────────────────────────────────

class RulesOnlyChecker:
    """Programmatic rule checker using regex pattern matching.

    Checks a subset of rules that can be detected without LLM reasoning.
    This is intentionally limited — the point is to show what rules alone can do.
    """

    def __init__(self, rules_path: str = None):
        self.rule_db = RuleDatabase(rules_path)

    def check(self, protocol_path: str) -> dict:
        """Check a protocol file against rules using pattern matching.

        Args:
            protocol_path: Path to OT-2 protocol file.

        Returns:
            Result dict in same format as ProtocolValidator.validate().
        """
        code = Path(protocol_path).read_text()
        assay_type = self._classify_assay(code)
        violations = []

        if assay_type == "serial_dilution":
            violations.extend(self._check_serial_dilution(code))
        elif assay_type == "pcr_prep":
            violations.extend(self._check_pcr(code))
        elif assay_type in ("bradford_bca", "general_transfer"):
            violations.extend(self._check_transfer(code))
        elif assay_type == "drug_treatment":
            violations.extend(self._check_drug_treatment(code))

        violations.extend(self._check_generic(code))

        total_v = len(violations)
        critical_v = sum(1 for v in violations if v["severity"] == "critical")

        return {
            "assay_type": assay_type,
            "assay_confidence": "medium",
            "assay_reasoning": f"Classified by keyword matching as {assay_type}",
            "rules_checked": violations,
            "summary": {
                "total_violations": total_v,
                "critical_violations": critical_v,
                "verdict": "FAIL" if total_v > 0 else "PASS",
                "explanation": f"Found {total_v} violations via pattern matching"
            },
            "_file": str(protocol_path),
            "_is_buggy": is_buggy(protocol_path),
        }

    def _classify_assay(self, code: str) -> str:
        """Classify assay type by keyword presence."""
        code_lower = code.lower()
        if "serial" in code_lower and "dilut" in code_lower:
            return "serial_dilution"
        if "pcr" in code_lower or "mastermix" in code_lower or "master_mix" in code_lower:
            return "pcr_prep"
        if "bradford" in code_lower or "bca" in code_lower:
            return "bradford_bca"
        if "drug" in code_lower or "dose" in code_lower or "treatment" in code_lower:
            return "drug_treatment"
        if "normali" in code_lower:
            return "general_transfer"
        return "general_transfer"

    def _check_serial_dilution(self, code: str) -> list:
        """Check serial dilution rules via patterns."""
        violations = []

        # SD-2: Tip reuse in dilution chain
        if re.search(r'transfer\(.*\)', code) and "new_tip" not in code:
            violations.append({
                "rule_id": "SD-2",
                "status": "VIOLATED",
                "evidence": "transfer() without explicit new_tip='always' — default 'once' reuses tip across dilution chain",
                "affected_wells": "all dilution wells",
                "severity": "critical",
            })

        # SD-4: Mix after dilution
        if "transfer" in code and "mix" not in code.lower():
            violations.append({
                "rule_id": "SD-4",
                "status": "VIOLATED",
                "evidence": "No mix_after or manual mix found after dilution transfer",
                "affected_wells": "all dilution wells",
                "severity": "high",
            })

        return violations

    def _check_pcr(self, code: str) -> list:
        """Check PCR rules via patterns."""
        violations = []

        # PCR-1/PCR-2: Check for tip reuse between template and NTC/other samples
        if re.search(r'new_tip\s*=\s*["\']once["\']', code):
            violations.append({
                "rule_id": "PCR-2",
                "status": "VIOLATED",
                "evidence": "new_tip='once' found — potential tip reuse between samples",
                "affected_wells": "unknown",
                "severity": "critical",
            })
        return violations

    def _check_transfer(self, code: str) -> list:
        """Check transfer/Bradford rules via patterns."""
        violations = []

        # BR-1: Tip reuse between samples
        if re.search(r'new_tip\s*=\s*["\']once["\']', code):
            violations.append({
                "rule_id": "BR-1",
                "status": "VIOLATED",
                "evidence": "new_tip='once' — tip reuse between samples",
                "affected_wells": "unknown",
                "severity": "critical",
            })

        return violations

    def _check_drug_treatment(self, code: str) -> list:
        """Check drug treatment rules via patterns."""
        violations = []

        # CC-2: Tip reuse between concentrations
        if re.search(r'new_tip\s*=\s*["\']once["\']', code):
            violations.append({
                "rule_id": "CC-2",
                "status": "VIOLATED",
                "evidence": "new_tip='once' — tip reuse between drug concentrations",
                "affected_wells": "unknown",
                "severity": "critical",
            })

        return violations

    def _check_generic(self, code: str) -> list:
        """Generic checks applicable to any protocol."""
        # Not adding generic checks — they'd just be noise
        return []


# ── Evaluation ───────────────────────────────────────────────────────────

def score_results(results: list) -> dict:
    """Score validation results against the ground truth in labels.json."""
    tp = fn = fp = tn = 0
    details = []

    for r in results:
        if "_error" in r:
            continue
        is_buggy = r.get("_is_buggy", False)
        verdict = r.get("summary", {}).get("verdict", "UNKNOWN")
        pred_fail = verdict == "FAIL"

        if is_buggy and pred_fail:
            tp += 1
        elif is_buggy and not pred_fail:
            fn += 1
        elif not is_buggy and pred_fail:
            fp += 1
        else:
            tn += 1

        details.append({
            "file": Path(r["_file"]).name,
            "is_buggy": is_buggy,
            "verdict": verdict,
            "correct": (is_buggy == pred_fail),
            "violations": r.get("summary", {}).get("total_violations", 0),
            "assay_type": r.get("assay_type", "unknown"),
        })

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "precision": prec, "recall": rec, "f1": f1,
        "accuracy": (tp + tn) / (tp + fn + fp + tn) if (tp + fn + fp + tn) > 0 else 0,
        "details": details,
    }


def print_scores(scores: dict, label: str):
    """Print scoring summary."""
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"{'='*60}")
    print(f"  TP={scores['tp']}  FN={scores['fn']}  FP={scores['fp']}  TN={scores['tn']}")
    print(f"  Precision={scores['precision']:.3f}  Recall={scores['recall']:.3f}  "
          f"F1={scores['f1']:.3f}")

    incorrect = [d for d in scores["details"] if not d["correct"]]
    if incorrect:
        print(f"\n  Incorrect ({len(incorrect)}):")
        for d in incorrect:
            expected = "FAIL" if d["is_buggy"] else "PASS"
            print(f"    {d['file']:55s} expected={expected} got={d['verdict']} "
                  f"({d['assay_type']}, {d['violations']} violations)")
    else:
        print(f"\n  All correct!")


# ── Main ─────────────────────────────────────────────────────────────────

DEFAULT_PROTOCOLS = (Path(__file__).parent.parent / "protocols" /
                     "internal_injection")

# Set by main() from --protocols-dir so every mode scores the same set.
PROTOCOLS_DIR = DEFAULT_PROTOCOLS

# Set by main() from --basis. "adjusted" relabels the two protocols that violate
# SD-2 without anyone having planted it, and is what the paper reports.
LABEL_BASIS = "adjusted"
_LABELS = None


def load_labels() -> dict:
    """Ground truth from labels.json, or None when the corpus has none.

    The planted rule ids are kept out of the protocol sources, so the labels
    are a separate file rather than something read off the folder names. A
    corpus without one still scores, from the folder names, which is what makes
    a --protocols-dir subset usable; the basis is reported either way so the
    two can never be mistaken for each other.
    """
    path = PROTOCOLS_DIR / "labels.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())["protocols"]


def is_buggy(protocol_path) -> bool:
    """Whether a protocol is buggy on the basis in force."""
    global _LABELS
    if _LABELS is None:
        _LABELS = load_labels() or {}
    if not _LABELS:
        return "buggy" in str(protocol_path)
    name = Path(protocol_path).name
    if name not in _LABELS:
        raise SystemExit(f"{name} is not in {PROTOCOLS_DIR / 'labels.json'}; "
                         f"the corpus and its labels disagree")
    return _LABELS[name][f"label_{LABEL_BASIS}"] == "buggy"


def get_protocol_files() -> list:
    """Get all benchmark protocol files.

    Reads ``PROTOCOLS_DIR``, which defaults to ``protocols/internal_injection``:
    the leakage-free release set, distributed separately (see README.md).
    It is leakage-free because the protocols as first written documented their
    own injected bugs in docstrings and comments, and Layer 1 puts the whole
    file in the prompt, so scoring on those would measure label reading rather
    than validation.

    Returns:
        Sorted list of protocol paths, correct then buggy.
    """
    return sorted(
        list(PROTOCOLS_DIR.glob("correct/**/*.py")) +
        list(PROTOCOLS_DIR.glob("buggy/**/*.py"))
    )


def run_hybrid(model: str, output: str):
    """Run hybrid (rules + LLM) validation — the baseline."""
    print(f"\n{'#'*60}")
    print(f"MODE: HYBRID (rules + LLM)")
    print(f"Model: {model}")
    print(f"{'#'*60}")

    rule_db = RuleDatabase()
    validator = ProtocolValidator(rule_db, model=model)
    protocols = get_protocol_files()
    print(f"Protocols: {len(protocols)}")

    results = []
    for pf in protocols:
        rel = pf.name
        print(f"  {rel}...", end=" ", flush=True)
        try:
            result = validator.validate(str(pf))
            verdict = result.get("summary", {}).get("verdict", "?")
            violations = result.get("summary", {}).get("total_violations", 0)
            print(f"{verdict} ({violations} violations)")
            results.append(result)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"_file": str(pf), "_is_buggy": is_buggy(pf), "_error": str(e)})

    scores = score_results(results)
    print_scores(scores, "HYBRID RESULTS")

    if output:
        with open(output, "w") as f:
            json.dump({"mode": "hybrid", "model": model,
                        "label_basis": LABEL_BASIS,
                        "scores": {k: v for k, v in scores.items() if k != "details"},
                        "details": scores["details"],
                        "raw_results": results}, f, indent=2)
        print(f"\nSaved to {output}")

    return scores


def _llm_only_call(validator, user_prompt: str, system: str, max_retries: int = 3):
    """Call the LLM in LLM-only mode and parse its JSON response.

    Applies the same NVIDIA NIM settings as the hybrid path (thinking disabled),
    which open models need to emit valid JSON, and retries with a stricter
    instruction if a response comes back as prose or malformed JSON.

    Args:
        validator: A ProtocolValidator (used for its client/provider/model).
        user_prompt: The formatted LLM-only user prompt.
        system: The LLM-only system prompt.
        max_retries: Number of attempts before giving up.

    Returns:
        Parsed result dict from ``validator._parse_response``.

    Raises:
        The last parse/API error if every attempt fails.
    """
    last_err = None
    for attempt in range(max_retries):
        prompt = user_prompt if attempt == 0 else user_prompt + (
            "\n\nIMPORTANT: Respond with ONLY a single valid JSON object matching "
            "the required schema. No prose, no markdown, no commentary.")
        try:
            if validator.provider == "openai":
                is_reasoning = any(validator.model.startswith(p)
                                   for p in ("o1", "o3", "o4"))
                is_nvidia = (validator.model.startswith("nvidia/")
                             or "nemotron" in validator.model.lower())
                kwargs = {
                    "model": validator.model,
                    "messages": [
                        {"role": "developer" if is_reasoning else "system",
                         "content": system},
                        {"role": "user", "content": prompt},
                    ],
                }
                if is_nvidia:
                    kwargs["max_tokens"] = 4096
                    kwargs["temperature"] = 0.6
                    kwargs["top_p"] = 0.95
                    kwargs["extra_body"] = {
                        "chat_template_kwargs": {"enable_thinking": False}}
                elif is_reasoning:
                    # See validator.py: older openai SDKs reject
                    # max_completion_tokens, so route it through extra_body.
                    try:
                        import openai as _openai
                        _ver = tuple(int(x) for x in
                                     _openai.__version__.split(".")[:2])
                    except Exception:
                        _ver = (0, 0)
                    if _ver >= (1, 45):
                        kwargs["max_completion_tokens"] = 16384
                    else:
                        kwargs["extra_body"] = {
                            "max_completion_tokens": 16384}
                else:
                    kwargs["max_tokens"] = 4096
                response = validator.client.chat.completions.create(**kwargs)
                text = (response.choices[0].message.content or "").strip()
            else:
                response = validator.client.messages.create(
                    model=validator.model, max_tokens=4096, system=system,
                    messages=[{"role": "user", "content": prompt}])
                text = response.content[0].text.strip()
            return validator._parse_response(text)
        except Exception as e:  # noqa: BLE001 — retry on any API/parse failure
            last_err = e
    raise last_err


def run_llm_only(model: str, output: str):
    """Run LLM-only validation — no rules provided."""
    print(f"\n{'#'*60}")
    print(f"MODE: LLM-ONLY (no rules)")
    print(f"Model: {model}")
    print(f"{'#'*60}")

    rule_db = RuleDatabase()
    validator = ProtocolValidator(rule_db, model=model)

    api_ref_path = Path(__file__).resolve().parent.parent / "opentrons_api_reference.md"
    api_reference = api_ref_path.read_text() if api_ref_path.exists() else ""

    protocols = get_protocol_files()
    print(f"Protocols: {len(protocols)}")

    results = []
    for pf in protocols:
        rel = pf.name
        print(f"  {rel}...", end=" ", flush=True)
        try:
            code = pf.read_text()
            user_prompt = prompts.fill(
                LLM_ONLY_USER, api_reference=api_reference, protocol_code=code)

            result = _llm_only_call(validator, user_prompt, LLM_ONLY_SYSTEM)
            result["_file"] = str(pf)
            result["_is_buggy"] = is_buggy(pf)

            verdict = result.get("summary", {}).get("verdict", "?")
            violations = result.get("summary", {}).get("total_violations", 0)
            print(f"{verdict} ({violations} violations)")
            results.append(result)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"_file": str(pf), "_is_buggy": is_buggy(pf), "_error": str(e)})

    scores = score_results(results)
    print_scores(scores, "LLM-ONLY RESULTS")

    if output:
        with open(output, "w") as f:
            json.dump({"mode": "llm_only", "model": model,
                        "label_basis": LABEL_BASIS,
                        "scores": {k: v for k, v in scores.items() if k != "details"},
                        "details": scores["details"],
                        "raw_results": results}, f, indent=2)
        print(f"\nSaved to {output}")

    return scores


def run_rules_only(output: str):
    """Run rules-only validation — programmatic pattern matching, no LLM."""
    print(f"\n{'#'*60}")
    print(f"MODE: RULES-ONLY (no LLM)")
    print(f"{'#'*60}")

    checker = RulesOnlyChecker()
    protocols = get_protocol_files()
    print(f"Protocols: {len(protocols)}")

    results = []
    for pf in protocols:
        rel = pf.name
        print(f"  {rel}...", end=" ", flush=True)
        try:
            result = checker.check(str(pf))
            verdict = result.get("summary", {}).get("verdict", "?")
            violations = result.get("summary", {}).get("total_violations", 0)
            print(f"{verdict} ({violations} violations)")
            results.append(result)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"_file": str(pf), "_is_buggy": is_buggy(pf), "_error": str(e)})

    scores = score_results(results)
    print_scores(scores, "RULES-ONLY RESULTS")

    if output:
        with open(output, "w") as f:
            json.dump({"mode": "rules_only",
                        "label_basis": LABEL_BASIS,
                        "scores": {k: v for k, v in scores.items() if k != "details"},
                        "details": scores["details"],
                        "raw_results": results}, f, indent=2)
        print(f"\nSaved to {output}")

    return scores


def main():
    parser = argparse.ArgumentParser(description="Layer 1 ablation study")
    parser.add_argument("--mode", choices=["hybrid", "llm-only", "rules-only", "all"],
                        default="all", help="Which mode to run")
    parser.add_argument("--model", default="claude-sonnet-4-5-20250514",
                        help="Model for hybrid and LLM-only modes")
    parser.add_argument("--output", default=None,
                        help="Output file (auto-named if --mode all)")
    parser.add_argument("--protocols-dir", default=str(DEFAULT_PROTOCOLS),
                        help="Benchmark directory holding correct/ and buggy/ "
                             "(default: protocols/internal_injection)")
    parser.add_argument("--basis", choices=["adjusted", "released"],
                        default="adjusted",
                        help="Which labels.json column is ground truth. "
                             "adjusted relabels the two protocols that violate "
                             "SD-2 unplanted and is what the paper reports; "
                             "released takes the labels at face value.")
    args = parser.parse_args()

    global PROTOCOLS_DIR, LABEL_BASIS
    PROTOCOLS_DIR = Path(args.protocols_dir)
    LABEL_BASIS = args.basis
    n = len(get_protocol_files())
    if not n:
        parser.error(
            f"no protocols found under {PROTOCOLS_DIR}. The benchmark corpus is "
            "distributed separately; see README.md for where to get it "
            "and where to unpack it.")
    if not load_labels():
        LABEL_BASIS = "folder_names"
    n_buggy = sum(1 for pf in get_protocol_files() if is_buggy(pf))
    print(f"Benchmark: {PROTOCOLS_DIR} ({n} protocols, {n_buggy} buggy)")
    print(f"Ground truth: {LABEL_BASIS}")

    all_scores = {}

    if args.mode in ("rules-only", "all"):
        out = args.output or "reports/ablation_rules_only.json"
        all_scores["rules_only"] = run_rules_only(out)

    if args.mode in ("llm-only", "all"):
        out = args.output or "reports/ablation_llm_only.json"
        all_scores["llm_only"] = run_llm_only(args.model, out)

    if args.mode in ("hybrid", "all"):
        out = args.output or "reports/ablation_hybrid.json"
        all_scores["hybrid"] = run_hybrid(args.model, out)

    if len(all_scores) > 1:
        print(f"\n{'='*60}")
        print("ABLATION COMPARISON")
        print(f"{'='*60}")
        print(f"{'Mode':20s} {'TP':>4s} {'FN':>4s} {'FP':>4s} {'TN':>4s} "
              f"{'Prec':>6s} {'Rec':>6s} {'F1':>6s}")
        print("-" * 60)
        for mode, s in all_scores.items():
            print(f"{mode:20s} {s['tp']:4d} {s['fn']:4d} {s['fp']:4d} {s['tn']:4d} "
                  f"{s['precision']:6.3f} {s['recall']:6.3f} {s['f1']:6.3f}")


if __name__ == "__main__":
    main()
