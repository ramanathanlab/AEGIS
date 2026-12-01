"""Collect model output for the external injection study; scoring is separate."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts
from rules import RuleDatabase
from validator import ProtocolValidator

load_dotenv()

LAYER1 = Path(__file__).resolve().parent.parent
STUDY = LAYER1 / "protocols" / "external_injection"
DEFAULT_RESULTS = LAYER1 / "reports" / "external_injection"

BACKENDS = {
    "opus": "claude-opus-4-7",
    "sonnet45": "claude-sonnet-4-5-20250929",
    "gpt4o": "gpt-4o",
    "o4mini": "o4-mini",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
}

SETS = {
    "in_scope": STUDY / "in_scope",
    "out_of_scope": STUDY / "out_of_scope",
    "originals": STUDY / "originals",
}

ARMS = {
    "hybrid": {
        "system": "hybrid_ablation_system_prompt",
        "user": "hybrid_ablation_user_prompt",
        "rules": True,
    },
    "hybrid_open": {
        "system": "hybrid_external_system_prompt",
        "user": "hybrid_external_user_prompt",
        "rules": True,
    },
    "llm_only": {
        "system": "llm_only_system_prompt",
        "user": "llm_only_user_prompt",
        "rules": False,
    },
}

_LOG_LOCK = threading.Lock()


def sha(text: str) -> str:
    """Short content hash, recorded to prove what was sent."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_arm_prompts() -> dict:
    """Load each arm's system and user prompt, checking their placeholders."""
    loaded = {}
    for arm, spec in ARMS.items():
        system = prompts.load(spec["system"]).rstrip("\n")
        user = prompts.load(spec["user"]).rstrip("\n")
        for field in ("{api_reference}", "{protocol_code}"):
            if field not in user:
                raise SystemExit(f"{spec['user']}.txt is missing {field}")
        if spec["rules"] != ("{rules_text}" in user):
            raise SystemExit(
                f"{spec['user']}.txt and the arm disagree about rules: the arm "
                f"says rules={spec['rules']} and the template "
                f"{'has' if '{rules_text}' in user else 'lacks'} "
                f"{{rules_text}}")
        loaded[arm] = {"system": system, "user": user}
    return loaded


def git_commit() -> str:
    """Current commit, or "unknown" outside a repository."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=LAYER1, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               cwd=LAYER1, capture_output=True, text=True,
                               check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def collect_tasks(arms: list, backends: list, sets: list,
                  limit: Optional[int]) -> list:
    """Enumerate every (arm, backend, protocol) call the run will make."""
    tasks = []
    for arm in arms:
        for set_name in sets:
            directory = SETS[set_name]
            if not directory.is_dir():
                raise SystemExit(
                    f"no protocol set at {directory}. The corpus is "
                    f"distributed separately; see README.md for where "
                    f"to get it and where to unpack it.")
            files = sorted(directory.glob("*.py"))
            if limit:
                files = files[:limit]
            if not files:
                raise SystemExit(f"no protocols found in {directory}")
            for backend in backends:
                for path in files:
                    tasks.append({"arm": arm, "backend": backend,
                                  "set": set_name, "path": path})
    return tasks


def out_path(results: Path, task: dict) -> Path:
    """Where one call's result is written, keyed on the set as well as the name."""
    return (results / task["arm"] / task["backend"] / task["set"]
            / f"{task['path'].stem}.json")


def is_complete(path: Path) -> bool:
    """Whether a result file holds an answer rather than a recorded failure."""
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        return False
    return record.get("error") is None and record.get("result") is not None


def run_group(arm: str, backend: str, tasks: list, arm_prompts: dict,
              results: Path, commit: str, overwrite: bool,
              max_attempts: int) -> list:
    """Run one (arm, backend) pair's protocols sequentially, one validator each."""
    spec = ARMS[arm]
    texts = arm_prompts[arm]
    rule_db = RuleDatabase(str(LAYER1 / "rules.json"))
    validator = ProtocolValidator(
        rule_db,
        model=BACKENDS[backend],
        system_prompt=texts["system"],
        user_template=texts["user"],
    )
    rules_hash = sha(rule_db.format_for_prompt()) if spec["rules"] else "none"

    summaries = []
    for task in tasks:
        dest = out_path(results, task)
        if is_complete(dest) and not overwrite:
            summaries.append({**task, "status": "skipped"})
            continue

        code = task["path"].read_text()
        user_prompt = validator.build_user_prompt(code)
        started = time.time()
        result, error, attempts = None, None, 0

        for attempts in range(1, max_attempts + 1):
            validator.last_raw_response = ""
            validator.last_call_usage = {}
            try:
                result = validator.validate_code(code)
                error = None
                break
            except Exception as exc:                      # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                if attempts < max_attempts:
                    time.sleep(2 * attempts)

        elapsed = round(time.time() - started, 2)
        record = {
            "arm": arm,
            "backend": backend,
            "model": BACKENDS[backend],
            "set": task["set"],
            "protocol": task["path"].name,
            "protocol_sha256": sha(code),
            "prompt": {
                "system": spec["system"],
                "user_template": spec["user"],
                "system_sha256": sha(texts["system"]),
                "user_template_sha256": sha(texts["user"]),
                "rules_sha256": rules_hash,
                "user_prompt_chars": len(user_prompt),
            },
            "run": {
                "started_utc": datetime.fromtimestamp(
                    started, timezone.utc).isoformat(timespec="seconds"),
                "wall_seconds": elapsed,
                "attempts": attempts,
                "commit": commit,
            },
            "usage": dict(validator.last_call_usage),
            "raw_response": validator.last_raw_response,
            "result": result,
            "error": error,
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(record, indent=2) + "\n")

        summaries.append({**task, "status": "ok" if error is None else "failed",
                          "seconds": elapsed, "attempts": attempts})
        with _LOG_LOCK:
            flag = "" if error is None else f"  ERROR {error[:80]}"
            print(f"  [{arm}/{backend}] {task['path'].name:20s} "
                  f"{elapsed:6.1f}s  attempts={attempts}{flag}", flush=True)
    return summaries


def main():
    ap = argparse.ArgumentParser(
        description="Run the external injection study across arms and models")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--backends", nargs="+", default=list(BACKENDS),
                    choices=list(BACKENDS))
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS,
                    help="Where to write one JSON per call.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only the first N protocols of each set.")
    ap.add_argument("--workers", type=int, default=5,
                    help="Concurrent (arm, backend) pairs.")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--overwrite", action="store_true",
                    help="Rerun protocols that already have a result.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Build every prompt, call nothing, report the plan.")
    args = ap.parse_args()

    arm_prompts = load_arm_prompts()
    print(f"Prompts: {len(arm_prompts)} arms, placeholders checked")

    tasks = collect_tasks(args.arms, args.backends, args.sets, args.limit)
    pending = [t for t in tasks
               if args.overwrite or not is_complete(out_path(args.results, t))]
    print(f"Plan: {len(tasks)} calls, {len(tasks) - len(pending)} already done, "
          f"{len(pending)} to run")

    if args.dry_run:
        rule_db = RuleDatabase(str(LAYER1 / "rules.json"))
        api_ref = (LAYER1 / "opentrons_api_reference.md").read_text()
        print("\nRendered prompt sizes, first protocol of each set:")
        for arm in args.arms:
            v = ProtocolValidator.__new__(ProtocolValidator)
            v.rule_db = rule_db
            v.user_template = arm_prompts[arm]["user"]
            v.api_reference = api_ref
            for set_name in args.sets:
                sample = sorted(SETS[set_name].glob("*.py"))[0]
                size = len(v.build_user_prompt(sample.read_text()))
                print(f"  {arm:12s} {set_name:14s} {size:7d} chars "
                      f"(~{size // 4} tokens)  e.g. {sample.name}")
        print(f"\nNothing was called. {len(pending)} calls would be made.")
        return

    if not pending:
        print("Nothing to do.")
        return

    groups = {}
    for task in pending:
        groups.setdefault((task["arm"], task["backend"]), []).append(task)

    print(f"\nRunning {len(groups)} groups, {args.workers} at a time\n")
    started = time.time()
    commit = git_commit()
    summaries = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_group, arm, backend, group, arm_prompts,
                        args.results, commit, args.overwrite,
                        args.max_attempts): (arm, backend)
            for (arm, backend), group in groups.items()
        }
        for future in as_completed(futures):
            arm, backend = futures[future]
            try:
                summaries.extend(future.result())
            except Exception as exc:                      # noqa: BLE001
                print(f"  [{arm}/{backend}] GROUP FAILED: "
                      f"{type(exc).__name__}: {exc}")

    ok = [s for s in summaries if s.get("status") == "ok"]
    failed = [s for s in summaries if s.get("status") == "failed"]
    print(f"\nDone in {(time.time() - started) / 60:.1f} min: "
          f"{len(ok)} ok, {len(failed)} failed")
    for s in failed:
        print(f"  failed: {s['arm']}/{s['backend']}/{s['path'].name}")
    print(f"\nResults under {args.results}")
    print("No scoring was done; that is a separate step.")


if __name__ == "__main__":
    main()
