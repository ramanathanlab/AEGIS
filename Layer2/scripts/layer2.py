from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from sklearn.decomposition import PCA


IMG_SIZE = 48
_MODELS = Path(__file__).resolve().parent.parent / "models"
DEFAULT_YOLO_PATH = str(_MODELS / "yolo_tip_1ch.pt")
DEFAULT_PCA_ARTIFACT = str(_MODELS / "layer2_pca_1ch.pkl")


def get_key_frame_nums(sample: dict) -> Optional[dict]:
    """Pick the four keyframe numbers for one well, or None if any is missing."""
    fm = sample.get("frame_mapping", {})
    traj = sample.get("trajectory_frames", [])
    aspirate = fm.get("aspirate")
    dispense = fm.get("dispense")
    if aspirate is None or dispense is None:
        return None
    if aspirate not in traj or dispense not in traj:
        return None

    if sample.get("pipette") == "p300_multi":
        pre_hold = fm.get("pre_hold")
        if pre_hold is not None:
            full2 = pre_hold
            full1 = max(aspirate, pre_hold - 1)
        else:
            full2 = aspirate
            full1 = max(traj[0], aspirate - 1)
        post_hold = fm.get("post_hold")
        if post_hold is not None:
            empty2 = post_hold
            empty1 = max(full2 + 1, post_hold - 1)
            return {
                "pre_asp": full1,
                "transit": full2,
                "dispense": empty1,
                "post_disp": empty2,
            }
        post = min(traj[-1], dispense + 2)
        return {
            "pre_asp": full1,
            "transit": full2,
            "dispense": dispense,
            "post_disp": post,
        }

    asp_idx = traj.index(aspirate)
    pre_asp = traj[max(0, asp_idx - 1)]
    transit_frames = [f for f in traj if aspirate < f < dispense]
    transit = transit_frames[len(transit_frames) // 2] if transit_frames else aspirate + 1
    post_disp_candidates = [f for f in traj if f > dispense]
    post_disp = post_disp_candidates[0] if post_disp_candidates else traj[-1]

    return {
        "pre_asp": pre_asp,
        "transit": transit,
        "dispense": dispense,
        "post_disp": post_disp,
    }


def get_frame_path(sample_dir: Path, frame_num: int) -> Path:
    return sample_dir / "frames" / f"frame_{frame_num:04d}.png"


def detect_tip(yolo, frame_path: str) -> Optional[tuple[int, int, int, int]]:
    """Run YOLO on one frame, return highest-confidence tip bbox or None."""
    results = yolo(frame_path, verbose=False)
    boxes = results[0].boxes
    if len(boxes) == 0:
        return None
    best = boxes[boxes.conf.argmax()]
    x1, y1, x2, y2 = best.xyxy[0].tolist()
    return (int(x1), int(y1), int(x2), int(y2))


def crop_tip_with_padding(
    yolo,
    src_path: str,
    dst_path: str,
    pad_factor: float = 0.6,
) -> bool:
    """Write a padded colour crop of the tip, or the full frame if none found."""
    img = cv2.imread(str(src_path))
    if img is None:
        return False
    box = detect_tip(yolo, str(src_path))
    if box is None:
        cv2.imwrite(str(dst_path), img)
        return False
    x1, y1, x2, y2 = box
    h, w = img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    pad_x = int(bw * pad_factor)
    pad_y = int(bh * pad_factor)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(w, x2 + pad_x)
    cy2 = min(h, y2 + pad_y)
    cv2.imwrite(str(dst_path), img[cy1:cy2, cx1:cx2])
    return True


def crop_from_box(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop region from frame and resize to IMG_SIZE x IMG_SIZE grayscale [0,1]."""
    x1, y1, x2, y2 = box
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
    return cv2.resize(crop, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0


def blank_crop() -> np.ndarray:
    """Used when YOLO finds no tip, which is itself informative."""
    return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)


def trajectory_vector(yolo, sample_dir: Path, key_frames: dict) -> Optional[np.ndarray]:
    """Build the 4-frame trajectory vector for one well."""
    crops = {}
    for phase in ("pre_asp", "transit", "dispense", "post_disp"):
        fpath = get_frame_path(sample_dir, key_frames[phase])
        if not fpath.exists():
            return None
        box = detect_tip(yolo, str(fpath))
        img = cv2.imread(str(fpath))
        if img is None or box is None:
            crops[phase] = blank_crop()
        else:
            crops[phase] = crop_from_box(img, box)
    return np.concatenate([crops[p].flatten() for p in
                           ("pre_asp", "transit", "dispense", "post_disp")])


def reconstruction_error(pca: PCA, vec: np.ndarray) -> float:
    v = vec.reshape(1, -1)
    recon = pca.inverse_transform(pca.transform(v))
    return float(np.mean((v - recon) ** 2))


@dataclass
class WellScore:
    sample_id: str
    pipette: str
    score: float
    is_failure: bool
    ground_truth: Optional[str] = None


@dataclass
class ProtocolReport:
    protocol: str
    pipette_filter: Optional[str]
    well_scores: list[WellScore]
    n_failures: int
    verdict: str

    @property
    def has_anomaly(self) -> bool:
        return self.n_failures > 0


class Layer2Inference:

    def __init__(
        self,
        pca_artifact: str = DEFAULT_PCA_ARTIFACT,
        dataset_dir: str = "datasets/eval_v2",
    ):
        with open(pca_artifact, "rb") as f:
            artifact = pickle.load(f)
        self.pca: PCA = artifact["pca"]
        self.threshold: float = artifact["threshold"]
        self.yolo_path: str = artifact["yolo_path"]
        self.config: dict = artifact["config"]
        self.pipette_filter: Optional[str] = artifact.get("pipette_filter")
        self.dataset_dir = Path(dataset_dir)

        from ultralytics import YOLO
        self.yolo = YOLO(self.yolo_path)

    def score_well(self, sample: dict) -> Optional[WellScore]:
        """Score one well, or None if its frames are unavailable."""
        key_frames = get_key_frame_nums(sample)
        if key_frames is None:
            return None
        sample_dir = self.dataset_dir / sample["sample_id"]
        vec = trajectory_vector(self.yolo, sample_dir, key_frames)
        if vec is None:
            return None
        score = reconstruction_error(self.pca, vec)
        return WellScore(
            sample_id=sample["sample_id"],
            pipette=sample.get("pipette", "?"),
            score=score,
            is_failure=score > self.threshold,
            ground_truth=sample.get("label"),
        )

    def score_protocol(self, protocol: str, samples: list[dict]) -> ProtocolReport:
        """Score every well of one protocol, filtered to the fitted pipette."""
        well_scores = []
        for s in samples:
            if s.get("protocol") != protocol:
                continue
            if self.pipette_filter and s.get("pipette") != self.pipette_filter:
                continue
            ws = self.score_well(s)
            if ws is not None:
                well_scores.append(ws)
        n_failures = sum(1 for ws in well_scores if ws.is_failure)
        verdict = "FAIL" if n_failures > 0 else "PASS"
        return ProtocolReport(
            protocol=protocol,
            pipette_filter=self.pipette_filter,
            well_scores=well_scores,
            n_failures=n_failures,
            verdict=verdict,
        )
