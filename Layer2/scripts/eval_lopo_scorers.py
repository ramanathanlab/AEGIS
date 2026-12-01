from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402,F401

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.covariance import EmpiricalCovariance  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.svm import OneClassSVM  # noqa: E402

from layer2 import reconstruction_error  # noqa: E402

SEED = 0
IMG_PIXELS = 48 * 48


def _run_id(sample_id: str) -> str:
    """Strip the trailing well (e.g. ``_A3``) to get the physical plate id."""
    return re.sub(r"_[A-H]\d+$", "", sample_id)


def score_pca(train: np.ndarray, test: np.ndarray, k: int = 15) -> np.ndarray:
    """Reconstruction error of a PCA fitted on the fold's normals."""
    pca = PCA(n_components=min(k, len(train) - 1), random_state=SEED)
    pca.fit(train)
    return np.array([reconstruction_error(pca, v) for v in test])


def score_pca_retract_only(train: np.ndarray, test: np.ndarray,
                           k: int = 15) -> np.ndarray:
    """Same, on the retract keyframe alone: the vector's last 2304 dimensions."""
    return score_pca(train[:, -IMG_PIXELS:], test[:, -IMG_PIXELS:], k)


def score_autoencoder(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Autoencoder error on the fold's normals; more capacity learns identity."""
    from torch import nn

    torch.manual_seed(SEED)
    d = train.shape[1]
    net = nn.Sequential(
        nn.Linear(d, 64), nn.ReLU(),
        nn.Linear(64, 4), nn.ReLU(),
        nn.Linear(4, 64), nn.ReLU(),
        nn.Linear(64, d),
    )
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    x = torch.tensor(train, dtype=torch.float32)
    for _ in range(400):
        opt.zero_grad()
        loss = ((net(x) - x) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        t = torch.tensor(test, dtype=torch.float32)
        return ((net(t) - t) ** 2).mean(dim=1).numpy()


def score_mahalanobis_pca15(train: np.ndarray, test: np.ndarray,
                            k: int = 15) -> np.ndarray:
    """Mahalanobis distance in the 15-dim PCA projection of the fold's normals."""
    pca = PCA(n_components=min(k, len(train) - 1), random_state=SEED)
    z_train = pca.fit_transform(train)
    cov = EmpiricalCovariance().fit(z_train)
    return cov.mahalanobis(pca.transform(test))


def score_iforest_raw(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Isolation Forest on the raw 9216-dim vectors. Signed score."""
    f = IsolationForest(n_estimators=200, random_state=SEED).fit(train)
    return -f.score_samples(test)


def score_iforest_pca(train: np.ndarray, test: np.ndarray,
                      k: int = 15) -> np.ndarray:
    """Isolation Forest on the 15-dim PCA projection. Signed score."""
    pca = PCA(n_components=min(k, len(train) - 1), random_state=SEED)
    z_train = pca.fit_transform(train)
    f = IsolationForest(n_estimators=200, random_state=SEED).fit(z_train)
    return -f.score_samples(pca.transform(test))


def score_ocsvm(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    """One-class SVM, best nu swept per fold. Signed, and an optimistic bound."""
    best = None
    for nu in (0.05, 0.1, 0.2, 0.5):
        svm = OneClassSVM(kernel="rbf", nu=nu, gamma="scale").fit(train)
        margin = float(np.mean(svm.decision_function(train)))
        if best is None or margin > best[0]:
            best = (margin, svm)
    return -best[1].decision_function(test)


def make_ocsvm_fixed(nu: float):
    """One-class SVM at a single nu held fixed across every fold."""
    def scorer(train: np.ndarray, test: np.ndarray) -> np.ndarray:
        svm = OneClassSVM(kernel="rbf", nu=nu, gamma="scale").fit(train)
        return -svm.decision_function(test)
    return scorer


SCORERS = {
    "pca15": (score_pca, "PCA-15 reconstruction error (deployed)"),
    "pca15_retract_only": (score_pca_retract_only,
                           "PCA-15 on the retract keyframe alone"),
    "autoencoder": (score_autoencoder,
                    "Dense autoencoder, 4-unit bottleneck"),
    "mahalanobis_pca15": (score_mahalanobis_pca15,
                          "Mahalanobis distance in the 15-dim PCA projection"),
    "iforest_raw": (score_iforest_raw, "Isolation Forest, raw 9216-dim"),
    "iforest_pca15": (score_iforest_pca,
                      "Isolation Forest, 15-dim PCA projection"),
    "ocsvm": (score_ocsvm, "One-class SVM, RBF, best nu per fold (optimistic)"),
    "ocsvm_nu0.05": (make_ocsvm_fixed(0.05), "One-class SVM, RBF, nu=0.05 fixed"),
    "ocsvm_nu0.10": (make_ocsvm_fixed(0.10), "One-class SVM, RBF, nu=0.10 fixed"),
    "ocsvm_nu0.20": (make_ocsvm_fixed(0.20), "One-class SVM, RBF, nu=0.20 fixed"),
    "ocsvm_nu0.50": (make_ocsvm_fixed(0.50), "One-class SVM, RBF, nu=0.50 fixed"),
}


def lopo_scores(scorer, vectors: np.ndarray, labels: np.ndarray,
                runs: np.ndarray, in_sample: bool = False) -> np.ndarray:
    """Score each sample on the other plates' normals; in_sample is leaky."""
    is_normal = labels == "NORMAL"
    scores = np.full(len(vectors), np.nan)
    if in_sample:
        train = np.where(is_normal)[0]
        return scorer(vectors[train], vectors)
    for r in np.unique(runs):
        test = runs == r
        train = np.where(is_normal & ~test)[0]
        idx = np.where(test)[0]
        scores[idx] = scorer(vectors[train], vectors[idx])
    return scores


def operating_point(scores: np.ndarray, is_failure: np.ndarray,
                    runs: np.ndarray, mult: float, calib_n: int) -> dict:
    """Precision, recall and F1 at a per-plate calibrated threshold."""
    tp = fp = fn = tn = 0
    bad_calib = 0
    for r in np.unique(runs):
        test = runs == r
        rn = np.where(test & ~is_failure)[0]
        rf = np.where(test & is_failure)[0]
        if len(rn) < calib_n:
            continue
        calib_max = max(scores[j] for j in rn[:calib_n])
        if calib_max <= 0:
            bad_calib += 1
        thr = mult * calib_max
        for j in rf:
            pred = bool(scores[j] > thr)
            tp += pred
            fn += not pred
        for j in rn[calib_n:]:
            pred = bool(scores[j] > thr)
            fp += pred
            tn += not pred
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"f1": f1, "precision": prec, "recall": rec,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "folds_nonpositive_calibration": bad_calib}


def scored_well_arrays(scores: np.ndarray, is_failure: np.ndarray,
                       runs: np.ndarray, mult: float,
                       calib_n: int) -> tuple[np.ndarray, np.ndarray]:
    """(y_true, y_pred) over the scored wells, excluding the calibration wells."""
    y_true, y_pred = [], []
    for r in np.unique(runs):
        test = runs == r
        rn = np.where(test & ~is_failure)[0]
        rf = np.where(test & is_failure)[0]
        if len(rn) < calib_n:
            continue
        thr = mult * max(scores[j] for j in rn[:calib_n])
        for j in list(rf) + list(rn[calib_n:]):
            y_true.append(bool(is_failure[j]))
            y_pred.append(bool(scores[j] > thr))
    return np.array(y_true), np.array(y_pred)


def bootstrap_f1(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int,
                 rng: np.random.Generator) -> dict:
    """Percentile bootstrap CI for F1, precision and recall, resampling wells."""
    n = len(y_true)
    idx = rng.integers(0, n, size=(n_boot, n))
    t = y_true[idx]
    p = y_pred[idx]
    tp = (t & p).sum(axis=1).astype(float)
    fp = (~t & p).sum(axis=1).astype(float)
    fn = (t & ~p).sum(axis=1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)

    def block(arr: np.ndarray) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {"f1_ci95": block(f1), "precision_ci95": block(prec),
            "recall_ci95": block(rec)}


def bootstrap_auc(y: np.ndarray, scores: np.ndarray, n_boot: int,
                  rng: np.random.Generator) -> dict:
    """Percentile bootstrap CI for AUROC and AP, skipping one-class resamples."""
    n = len(y)
    aurocs, aps = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        aurocs.append(roc_auc_score(yb, scores[idx]))
        aps.append(average_precision_score(yb, scores[idx]))

    def block(arr: list) -> list[float]:
        return [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]

    return {"auroc_ci95": block(aurocs), "average_precision_ci95": block(aps),
            "n_usable_resamples": len(aurocs)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path,
                    default=Path(__file__).resolve().parent.parent / "data"
                            / "layer2_traj_vectors_p1000.npz",
                    help="Trajectory vectors. Distributed separately; "
                         "see README.md.")
    ap.add_argument("--threshold-mult", type=float, default=1.0,
                    help="Operating point. 1.0 is the calibration well's own "
                         "score, with no margin.")
    ap.add_argument("--no-blank-guard", dest="blank_guard", action="store_false",
                    help="Keep wells with no tip detected in any keyframe.")
    ap.add_argument("--calibration-n", type=int, default=1)
    ap.add_argument("--in-sample", action="store_true",
                    help="Control: fit on every normal and score everything, "
                         "which is leaky by construction. No scorer can "
                         "legitimately beat its LOPO score here.")
    ap.add_argument("--n-boot", type=int, default=20000)
    ap.add_argument("--auc-boot", type=int, default=2000,
                    help="Resamples for the AUROC/AP intervals, which are "
                         "looped rather than vectorised and so cost more.")
    ap.add_argument("--out-json", type=Path,
                    default=Path("reports/lopo_scorer_comparison.json"))
    ap.add_argument("--out-scores", type=Path,
                    default=Path("reports/lopo_scorer_scores.npz"),
                    help="Cache of each scorer's LOPO scores, so re-analysis "
                         "never has to refit the autoencoder folds again.")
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
            print(f"Blank guard: dropped {len(dropped)} well(s): "
                  f"{', '.join(dropped)}")
        vectors, labels, ids = vectors[keep], labels[keep], ids[keep]

    runs = np.array([_run_id(i) for i in ids])
    is_failure = labels != "NORMAL"
    y = is_failure.astype(int)

    n_normal = int((~is_failure).sum())
    print(f"LOPO scorer comparison: {len(vectors)} wells, {n_normal} normal, "
          f"{len(np.unique(runs))} plates, {vectors.shape[1]} dims")
    print(f"Prevalence {y.mean():.3f}. Operating point at "
          f"{args.threshold_mult}x max of {args.calibration_n} calibration "
          f"well(s) per plate.\n")

    mults = [round(m, 2) for m in np.arange(1.0, 3.01, 0.1)]
    results = {}
    score_cache = {}
    for name, (scorer, desc) in SCORERS.items():
        rng = np.random.default_rng(SEED)
        scores = lopo_scores(scorer, vectors, labels, runs, args.in_sample)
        score_cache[name] = scores
        row = {
            "description": desc,
            "auroc": float(roc_auc_score(y, scores)),
            "average_precision": float(average_precision_score(y, scores)),
            **bootstrap_auc(y, scores, args.auc_boot, rng),
            "operating_point": operating_point(
                scores, is_failure, runs, args.threshold_mult,
                args.calibration_n),
        }
        sweep = []
        for m in mults:
            op = operating_point(scores, is_failure, runs, m,
                                 args.calibration_n)
            yt, yp = scored_well_arrays(scores, is_failure, runs, m,
                                        args.calibration_n)
            sweep.append({"mult": m, **op,
                          **bootstrap_f1(yt, yp, args.n_boot, rng)})
        row["threshold_sweep"] = sweep
        deployed = min(sweep, key=lambda r: abs(r["mult"] -
                                                args.threshold_mult))
        row["operating_point"].update(
            {k: deployed[k] for k in
             ("f1_ci95", "precision_ci95", "recall_ci95")})
        results[name] = row

        op = row["operating_point"]
        flag = (f"  [{op['folds_nonpositive_calibration']} folds with "
                "non-positive calibration: threshold rule inverted]"
                if op["folds_nonpositive_calibration"] else "")
        ap_ci = row["average_precision_ci95"]
        f1_ci = op["f1_ci95"]
        best = max(sweep, key=lambda r: r["f1"])
        print(f"{name:22s} AP={row['average_precision']:.3f} "
              f"[{ap_ci[0]:.3f}, {ap_ci[1]:.3f}]  "
              f"AUROC={row['auroc']:.3f}  "
              f"F1@{args.threshold_mult}={op['f1']:.3f} "
              f"[{f1_ci[0]:.3f}, {f1_ci[1]:.3f}]  "
              f"bestF1={best['f1']:.3f}@{best['mult']}{flag}")

    payload = {
        "protocol": ("in-sample control, fit on every normal"
                     if args.in_sample else
                     "leave-one-plate-out, fit on other plates' normals, "
                     "per-plate threshold calibration"),
        "cache": str(args.cache),
        "n_samples": int(len(vectors)),
        "n_normal": n_normal,
        "n_plates": int(len(np.unique(runs))),
        "prevalence": float(y.mean()),
        "threshold_mult": args.threshold_mult,
        "calibration_n": args.calibration_n,
        "seed": SEED,
        "n_boot": args.n_boot,
        "auc_boot": args.auc_boot,
        "resampling_unit": "well (plate-level not used: failure mode is "
                           "confounded with plate)",
        "scorers": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    json.dump(payload, open(args.out_json, "w"), indent=2)
    np.savez_compressed(args.out_scores, ids=ids, labels=labels, runs=runs,
                        **score_cache)
    print(f"\nSaved {args.out_json}")
    print(f"Saved {args.out_scores}")


if __name__ == "__main__":
    main()
