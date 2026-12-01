import argparse
import json
import pickle
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer2 import (
    DEFAULT_YOLO_PATH,
    DEFAULT_PCA_ARTIFACT,
    get_key_frame_nums,
    trajectory_vector,
    reconstruction_error,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-components", type=int, default=15)
    ap.add_argument("--threshold-mult", type=float, default=1.5)
    ap.add_argument("--dataset-dir", default="datasets/eval_v2")
    ap.add_argument("--yolo-path", default=DEFAULT_YOLO_PATH)
    ap.add_argument("--output", default=DEFAULT_PCA_ARTIFACT)
    ap.add_argument(
        "--pipette", default="p1000",
        help="Filter dataset to one pipette (p1000 / p20). Empty string = no filter.",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    with open(dataset_dir / "labels.json") as f:
        data = json.load(f)
    all_samples = data["samples"]
    print(f"Dataset: {len(all_samples)} samples, label counts: {data['label_counts']}")

    pipette_filter = args.pipette or None
    if pipette_filter:
        samples = [s for s in all_samples if s.get("pipette") == pipette_filter]
        print(f"Filtered to pipette={pipette_filter}: {len(samples)} samples")
    else:
        samples = all_samples

    print(f"\nLoading YOLO from {args.yolo_path}")
    from ultralytics import YOLO
    yolo = YOLO(args.yolo_path)

    print("\nExtracting 4-frame trajectories...")
    loaded = []
    for s in samples:
        kf = get_key_frame_nums(s)
        if kf is None:
            print(f"  skip (no key frames): {s['sample_id']}")
            continue
        sample_dir = dataset_dir / s["sample_id"]
        vec = trajectory_vector(yolo, sample_dir, kf)
        if vec is None:
            print(f"  skip (missing frames): {s['sample_id']}")
            continue
        loaded.append({"sample": s, "vector": vec})
    print(f"  Loaded {len(loaded)}/{len(samples)}")

    normal_vecs = [d["vector"] for d in loaded if d["sample"]["label"] == "NORMAL"]
    print(f"\nFitting PCA on {len(normal_vecs)} NORMAL trajectories")
    pca = PCA(n_components=min(args.n_components, len(normal_vecs) - 1))
    pca.fit(np.array(normal_vecs))
    print(f"  Components: {pca.n_components_}")
    print(f"  Explained variance: {pca.explained_variance_ratio_.sum():.1%}")

    normal_scores = [reconstruction_error(pca, v) for v in normal_vecs]
    max_normal = max(normal_scores)
    threshold = max_normal * args.threshold_mult
    print(f"  Normal score range: [{min(normal_scores):.6f}, {max_normal:.6f}]")
    print(f"  Threshold ({args.threshold_mult}x max): {threshold:.6f}")

    print("\nScoring all loaded trajectories (sanity check):")
    tp = fp = tn = fn = 0
    for d in loaded:
        score = reconstruction_error(pca, d["vector"])
        gt_fail = d["sample"]["label"] != "NORMAL"
        pred_fail = score > threshold
        if pred_fail and gt_fail:
            tp += 1
        elif pred_fail and not gt_fail:
            fp += 1
        elif not pred_fail and gt_fail:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    print(f"  TP={tp} FN={fn} FP={fp} TN={tn}")
    print(f"  Precision={prec:.3f}  Recall={rec:.3f}  F1={f1:.3f}")

    artifact = {
        "pca": pca,
        "threshold": threshold,
        "yolo_path": args.yolo_path,
        "pipette_filter": pipette_filter,
        "config": {
            "n_components": args.n_components,
            "threshold_mult": args.threshold_mult,
            "img_size": 48,
            "pipette_filter": pipette_filter,
            "n_normal_train": len(normal_vecs),
            "n_loaded": len(loaded),
            "fit_date": datetime.now().isoformat(),
            "f1_on_train_set": f1,
        },
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(artifact, f)
    print(f"\nSaved artifact: {out}")


if __name__ == "__main__":
    main()
