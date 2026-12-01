from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score, average_precision_score  # noqa: E402

from layer2 import reconstruction_error  # noqa: E402


def _run_id(sample_id: str) -> str:
    """Strip the trailing well (e.g. ``_A3``) to get the physical plate/run id."""
    return re.sub(r"_[A-H]\d+$", "", sample_id)


def _color(run: str) -> str:
    """Infer reagent fluid from the run name."""
    return next((c for c in ("red", "yellow", "water") if c in run), "unknown")


def lopo_scores(vectors: np.ndarray, labels: np.ndarray, runs: np.ndarray,
                n_components: int) -> np.ndarray:
    """Score every sample against a PCA fitted on the other plates' normals."""
    is_normal = labels == "NORMAL"
    scores = np.full(len(vectors), np.nan)
    for r in np.unique(runs):
        test = runs == r
        train = np.where(is_normal & ~test)[0]
        pca = PCA(n_components=min(n_components, len(train) - 1))
        pca.fit(vectors[train])
        for j in np.where(test)[0]:
            scores[j] = reconstruction_error(pca, vectors[j])
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path,
                    default=Path(__file__).resolve().parent.parent / "data"
                            / "layer2_traj_vectors_p1000.npz",
                    help="Trajectory vectors. Distributed separately; "
                         "see README.md.")
    ap.add_argument("--n-components", type=int, default=15)
    ap.add_argument("--threshold-mult", type=float, default=1.0,
                    help="Operating point. 1.0 is the calibration well's own "
                         "score, with no margin: a screen false positive costs "
                         "one VLM call, a false negative is unrecoverable.")
    ap.add_argument("--no-blank-guard", dest="blank_guard", action="store_false",
                    help="Keep wells with no tip detected in any keyframe.")
    ap.add_argument("--calibration-n", type=int, default=1)
    ap.add_argument("--out-json", type=Path,
                    default=Path("reports/lopo_eval_layer2.json"))
    args = ap.parse_args()

    if not args.cache.exists():
        sys.exit(f"Missing {args.cache}. The cached trajectory vectors are "
                 "distributed separately; see README.md for where to "
                 "get them and where to put them.")
    d = np.load(args.cache, allow_pickle=True)
    vectors, labels, ids = d["vectors"], d["labels"], d["ids"]

    if args.blank_guard:
        keep = np.array([vec.any() for vec in vectors])
        dropped = [str(i) for i, k in zip(ids, keep) if not k]
        if dropped:
            print(f"  Blank guard: dropped {len(dropped)} well(s) with no "
                  f"detection in any keyframe: {', '.join(dropped)}")
        vectors, labels, ids = vectors[keep], labels[keep], ids[keep]

    runs = np.array([_run_id(i) for i in ids])
    is_failure = labels != "NORMAL"

    scores = lopo_scores(vectors, labels, runs, args.n_components)

    y = is_failure.astype(int)
    auroc = float(roc_auc_score(y, scores))
    ap_score = float(average_precision_score(y, scores))

    rows = []
    tp = fp = fn = tn = 0
    per_mode = defaultdict(lambda: {"caught": 0, "total": 0})
    per_color = defaultdict(lambda: {"caught": 0, "total": 0})
    for r in np.unique(runs):
        test = runs == r
        rn = np.where(test & ~is_failure)[0]
        rf = np.where(test & is_failure)[0]
        if len(rn) < args.calibration_n:
            continue
        calib = rn[:args.calibration_n]
        holdout = rn[args.calibration_n:]
        thr = args.threshold_mult * max(scores[j] for j in calib)
        color = _color(r)

        for j in rf:
            pred = bool(scores[j] > thr)
            tp += pred; fn += (not pred)
            mode = str(labels[j])
            per_mode[mode]["total"] += 1
            per_mode[mode]["caught"] += pred
            per_color[color]["total"] += 1
            per_color[color]["caught"] += pred
            rows.append({"sample_id": str(ids[j]), "run": r, "color": color,
                         "label": mode, "is_failure": True,
                         "lopo_score": float(scores[j]), "threshold": float(thr),
                         "pred_fail": pred, "role": "test"})
        for j in holdout:
            pred = bool(scores[j] > thr)
            fp += pred; tn += (not pred)
            rows.append({"sample_id": str(ids[j]), "run": r, "color": color,
                         "label": "NORMAL", "is_failure": False,
                         "lopo_score": float(scores[j]), "threshold": float(thr),
                         "pred_fail": pred, "role": "test"})
        for j in calib:
            rows.append({"sample_id": str(ids[j]), "run": r, "color": color,
                         "label": "NORMAL", "is_failure": False,
                         "lopo_score": float(scores[j]), "threshold": float(thr),
                         "pred_fail": False, "role": "calibration"})

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    summary = {
        "protocol": "leave-one-plate-out manifold + per-plate calibration",
        "n_components": args.n_components,
        "threshold_mult": args.threshold_mult,
        "calibration_n": args.calibration_n,
        "n_samples_total": int(len(vectors)),
        "auroc": auroc, "average_precision": ap_score,
        "prevalence": float(y.mean()),
        "operating_point": {
            "f1": f1, "precision": precision, "recall": recall,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        },
        "per_failure_mode": {k: dict(v) for k, v in sorted(per_mode.items())},
        "per_color": {k: dict(v) for k, v in sorted(per_color.items())},
    }

    print(f"LOPO offline eval (n={len(vectors)}, "
          f"manifold from other plates, per-plate calibration)")
    print(f"  AUROC={auroc:.3f}  AveragePrecision={ap_score:.3f} "
          f"(prevalence {y.mean():.3f})")
    op = summary["operating_point"]
    print(f"  Operating point (mult={args.threshold_mult}): "
          f"F1={f1:.3f} P={precision:.3f} R={recall:.3f} "
          f"(TP={tp} FP={fp} FN={fn} TN={tn})")
    print("  Per failure mode (catch rate):")
    for mode, c in summary["per_failure_mode"].items():
        rate = c["caught"] / c["total"] if c["total"] else 0
        print(f"    {mode:32s} {c['caught']}/{c['total']} ({rate:.0%})")
    print("  Per fluid (catch rate):")
    for col, c in summary["per_color"].items():
        rate = c["caught"] / c["total"] if c["total"] else 0
        print(f"    {col:10s} {c['caught']}/{c['total']} ({rate:.0%})")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summary, "rows": rows}, open(args.out_json, "w"),
              indent=2)
    print(f"\nSaved {args.out_json}")


if __name__ == "__main__":
    main()
