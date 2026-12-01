# AEGIS: assay-aware protocol validation and runtime execution monitoring for the Opentrons OT-2

Existing tools check that a protocol runs, not that it implements the assay
correctly, and the robot reports that a command completed, not that it worked.
**Layer 1** checks a protocol's Python source against 22 rules before the robot
moves. **Layer 2** scores each well from four keyframes of a USB camera during
the run, routing only uncertain wells to a vision language model, which is the
sole arbiter of a pause. The two layers catch different errors and share no
state in this release.

## Installing

Python 3.10 or newer. The layers install separately, because Layer 1 needs only
an API client while Layer 2 pulls in PyTorch:

```bash
pip install -r Layer1/requirements.txt
pip install -r Layer2/requirements.txt
```

Each layer also has a conda environment file pinning the interpreter its
published runs used. Create them from inside the layer's folder, since each
reads its `requirements.txt` by a relative path:

```bash
cd Layer1 && conda env create -f environment.yml    # aegis-layer1, Python 3.12
cd Layer2 && conda env create -f environment.yml    # aegis-layer2, Python 3.10
```

Keys are read from a `.env` at the repository root. Only `ANTHROPIC_API_KEY` is
needed to run either layer on its default backend; `OPENAI_API_KEY` and
`NVIDIA_API_KEY` cover the other Layer 1 ablation backends.

## Getting the data

The protocols, camera captures, labelled training images and fitted models are
archived on Zenodo at
[10.5281/zenodo.24703322](https://doi.org/10.5281/zenodo.24703322). 
Every script that needs one of them fails immediately and says which file is missing.

```bash
# from the repository root

# Layer 1: both protocol studies
unzip aegis-protocols.zip -d Layer1/

# Layer 2: the cached trajectory vectors the evaluations read
mkdir -p Layer2/data Layer2/models
cp layer2_traj_vectors_p1000.npz Layer2/data/

# Layer 2, only to refit from frames or run the detector
cp yolo_tip_1ch.pt layer2_pca_1ch.pkl Layer2/models/
unzip aegis-layer2-keyframes.zip -d Layer2/data/
```

## Running Layer 1

```bash
cd Layer1

# the ablation over 24 protocols
python scripts/ablation.py --mode rules-only  --output reports/ablation_rules_only.json
python scripts/ablation.py --mode hybrid      --output reports/ablation_hybrid.json
python scripts/ablation.py --mode llm-only    --output reports/ablation_llm_only.json
python scripts/ablation.py --mode all

# the blind external injection study, 3 arms x 5 backends x 35 protocols
python scripts/run_external_injection.py --dry-run
python scripts/run_external_injection.py
```

`--mode rules-only` needs no API key and is the quickest check that the corpus
unpacked correctly. `--dry-run` builds every prompt and calls nothing.

Ground truth comes from `labels.json`, on the adjusted basis by default: two
protocols violate SD-2 without anyone having planted it, and the adjusted
labels count them as buggy. `--basis released` takes the labels at face value
instead. Each result file records which basis produced it.

`run_external_injection.py` writes one JSON per call under
`reports/external_injection/` and does no scoring, so the adjudication stays
frozen ahead of the run. The arm named `hybrid_open` in the results is the one
whose prompt files are `hybrid_external_`.

## Running Layer 2

```bash
cd Layer2

python scripts/eval_lopo_scorers.py    # six scorers under the same protocol
python scripts/eval_lopo_layer2.py     # the detector, per well
```

Both read the cached vectors and need no model artefacts, because each
leave-one-plate-out fold fits its own normative model on the training plates'
normal wells and calibrates a threshold from the held-out plate's own first
normal well.

## Retraining the tip detectors

`Layer2/train/` holds the Ultralytics configuration of each training run, so the
recipes are here even though the weights and images are not. Neither detector
has a training script, since neither was trained by one.

```bash
cd Layer2

unzip aegis-yolo-tip-1ch.zip       -d datasets/
unzip aegis-yolo-tip-8ch-tight.zip -d datasets/

yolo cfg=train/yolo_tip_1ch.yaml
yolo cfg=train/yolo_tip_8ch.yaml
```

The 8-channel recipe forces `optimizer: AdamW` and `lr0: 0.001`, because under
the single-channel recipe's `optimizer: auto` that detector diverged. The
single-channel weights cannot be reproduced exactly: the released export has no
validation split, and the local split the run used was not retained.

## Refitting the normative model

From frames rather than from the cached vectors, which needs the detector and
the keyframes:

```bash
cd Layer2
python scripts/fit_layer2_pca.py --dataset-dir data/eval_v2 \
    --yolo-path models/yolo_tip_1ch.pt
```

It prints an in-sample F1 as a self-consistency check, fitting on normal wells
and then scoring those same wells. That is not a result; the
leave-one-plate-out evaluation above is.

## Licence

MIT at the root, covering everything except a directory carrying its own licence
file. `Layer2/` is the single exception. Since `Layer2/scripts/layer2.py` imports
Ultralytics YOLO, which is AGPL-3.0, and Ultralytics treats both the code that
calls it and the weights its training produces as covered, `Layer2/` and the two
detector checkpoints on Zenodo are AGPL-3.0. The fitted normative models are
scikit-learn artefacts, BSD-3-Clause.

See `LICENSE` and `Layer2/LICENSE`.
