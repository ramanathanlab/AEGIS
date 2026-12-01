# AEGIS

Assay-aware protocol validation and runtime execution monitoring for the
Opentrons OT-2.

A liquid handler checks that a protocol is executable. It does not check that
the protocol is correct for the assay, and it does not check that the liquid
went where the protocol said. AEGIS is two detectors for those two gaps.

Layer 1 reads a protocol's Python source before the run and reports violations
of assay-level rules. The bugs it looks for leave a protocol perfectly
executable and the data wrong: one tip shared between template and negative
control, a dilution series built in the wrong direction, a reagent never added.

Layer 2 watches the pipette through a USB camera while the run proceeds and
returns one verdict per well. The failures it looks for have no trace in the
protocol at all, because the code was right and the liquid still did not arrive:
a tip that never picked up, an air gap aspirated instead of reagent, a dispense
that left half its volume behind.

The two layers are independent. Layer 1 runs before the robot moves and Layer 2
runs while it does, and in this release they share no state. Nothing Layer 1
finds changes what Layer 2 scores, and nothing Layer 2 observes is fed back into
validation. They are released together because they address the same gap from
two ends, not because they form one pipeline.

## Layout

| Path | What it is | Licence |
|---|---|---|
| `Layer1/rules.json` | The 22 applied rules, across five assay families | MIT |
| `Layer1/opentrons_api_reference.md` | Substituted into every prompt as `{api_reference}`; an input, not documentation | MIT |
| `Layer1/prompts/` | The system and user prompt for each arm, as sent | MIT |
| `Layer1/scripts/` | The validator, the ablation and the external injection runner | MIT |
| `Layer2/prompts/` | The prompt sent to the vision language model, as sent | AGPL-3.0 |
| `Layer2/scripts/` | Tip detection, the trajectory model, the arbiter and the offline evaluation | AGPL-3.0 |
| `Layer2/train/` | The Ultralytics configuration of each tip detector's training run | AGPL-3.0 |

## Installing

Python 3.10 or newer. The two layers install separately, because Layer 1 needs
only an API client while Layer 2 pulls in PyTorch:

```bash
pip install -r Layer1/requirements.txt
pip install -r Layer2/requirements.txt
```

Each layer also has a conda environment file, which pins the interpreter to the
version its published runs used. Create them from inside the layer's folder,
since each reads its `requirements.txt` by a relative path:

```bash
cd Layer1 && conda env create -f environment.yml    # aegis-layer1, Python 3.12
cd Layer2 && conda env create -f environment.yml    # aegis-layer2, Python 3.10
```

Both layers reach their language and vision language models over a hosted API.
The only model that runs locally is the tip detector. Keys are read from a
`.env` at the repository root:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...      # the GPT-4o and o4-mini backends of the Layer 1 ablation
NVIDIA_API_KEY=...      # the open-weight backend, reached through NVIDIA NIM
```

Only `ANTHROPIC_API_KEY` is needed to run either layer on its default backend.

## Getting the data

Nothing below runs until the Zenodo record is unpacked, and every script that
needs something from it fails immediately and says which file is missing.
Download from [10.5281/zenodo.24703322](https://doi.org/10.5281/zenodo.24703322), then from the repository root:

```bash
# Layer 1: both protocol studies
unzip aegis-protocols.zip -d Layer1/

# Layer 2: the cached trajectory vectors the evaluations read
mkdir -p Layer2/data Layer2/models
cp layer2_traj_vectors_p1000.npz Layer2/data/

# Layer 2, only to refit from frames or run the detector
cp yolo_tip_1ch.pt layer2_pca_1ch.pkl Layer2/models/
unzip aegis-layer2-keyframes.zip -d Layer2/data/
```

That gives `Layer1/protocols/internal_injection/`, the ablation corpus, and
`Layer1/protocols/external_injection/`, the blind injection study. The two
Layer 2 evaluations need only the `.npz`.

The record also carries the camera captures every run was collected from, the
labelled images both detectors were trained on, and the fitted normative model
for each pipette head.

# Layer 1: pre-flight validation

## The prompts

Three arms carry a prompt. Rules-only uses no model and so has none.

| File prefix | Arm | Where it is used |
|---|---|---|
| `hybrid_ablation_` | rules in the prompt, LLM reasons over them | the ablation study |
| `hybrid_external_` | the same 22 rules plus the off-rule reporting channel | the external injection study |
| `llm_only_` | no rules supplied | both studies, identical text in each |

The paper calls the first two both "hybrid" and distinguishes them in prose, so
`hybrid_external_` is the one behind the external injection results. The result
records and result directories name that arm `hybrid_open`.

Three placeholders are filled at call time and never reach the model as
literals:

- `{api_reference}` is `opentrons_api_reference.md` in full.
- `{rules_text}` is `RuleDatabase.format_for_prompt()` called with no assay
  type, so all 22 rules across all five families go into every call and the
  model classifies the assay itself. Rules are not pre-selected per protocol.
- `{protocol_code}` is the protocol source.

`llm_only_user_prompt.txt` has no `{rules_text}`, which is the whole point of
that arm.

The prompt text lives in the `.txt` files and nowhere else, so there is one copy
of each and it is the one the models were sent. Placeholders are filled by name
rather than through `str.format`, which would read the literal braces of the
JSON schema as fields. `scripts/prompts.py` does the loading and raises if a
named placeholder is absent, so an arm cannot be handed a field it does not
take.

## The corpus

The released set is leakage-free. The protocols as first written carried
docstrings naming the planted bug, the rule it broke, its severity and the
affected wells, and Layer 1 puts the whole file in the prompt, so scoring on
those would have measured label reading rather than validation. The planted rule
ids live in a separate `labels.json` rather than inside the protocols, so the
corpus stays usable as a benchmark for other models.

`internal_injection/` holds 11 correct protocols, 13 with one planted bug each,
and 3 carrying several bugs that are released but not scored. The 24 that are
scored are what `ablation.py` finds by default; point it elsewhere with
`--protocols-dir`.

## Running the ablation

Three arms, five backends. Hybrid and LLM-only call a model; rules-only does
not.

```bash
cd Layer1

python scripts/ablation.py --mode rules-only  --output reports/ablation_rules_only.json
python scripts/ablation.py --mode hybrid      --output reports/ablation_hybrid.json
python scripts/ablation.py --mode llm-only    --output reports/ablation_llm_only.json
python scripts/ablation.py --mode all
```

`--mode rules-only` needs no API key and is the quickest way to check the corpus
unpacked correctly.

Only 5 of the 22 rules can be checked by pattern matching, which is what that
arm measures. The rest turn on what a liquid or a well is for, which the
Opentrons API does not express: one tip shared across many wells is
contamination when each well gets a different template and correct practice when
they all get the same master mix. The comments in `RulesOnlyChecker` record which
rules were left out and why.

## Running the external injection study

`scripts/run_external_injection.py` covers the blind injection study: three arms
across five backends over all 35 protocols, 525 calls.

```bash
cd Layer1

python scripts/run_external_injection.py --dry-run
python scripts/run_external_injection.py --arms hybrid --backends opus --limit 2
python scripts/run_external_injection.py
```

It writes one JSON per call under `reports/external_injection/`, each holding
the raw reply, the parsed result, token usage, and hashes of the protocol, the
rules and both prompts. Re-invoking it skips the calls that succeeded and
retries the ones that failed, so an interrupted run resumes. `--dry-run` builds
every prompt and calls nothing.

What it does not do is score. It reads no answer key and computes no metric,
which is what lets the adjudication stay frozen ahead of the run rather than
being something the collection could have been tuned against.

# Layer 2: runtime monitoring

Four keyframes are cropped to the tip by a fine-tuned YOLOv8 detector, flattened
into a trajectory vector, and scored against a normative model fitted on normal
wells. Anything the model does not place inside the calibration band goes to a
vision language model, which is the sole arbiter of a pause.

This release holds the inference code, the prompt as sent, and the offline
evaluation. The live monitoring loop, the camera capture and the OT-2 pause
client are not included.

## The prompt

One prompt, one API call, four frames in time order: aspirate, transit,
dispense, lift-out. All four go together because a failure like `no_dispense` is
invisible in any single frame; the tip looks empty both before the aspirate and
after a successful dispense, and only the sequence separates the two.

Placeholders are filled at call time: `{reagent_desc}`, `{fluid_column_phrase}`
and `{fluid_visible_phrase}` carry the fluid's visual signature, which differs
between dye and water; `{dispensed_volume}`, `{well}`, `{pipette_type}` and
`{multi_note}` carry the expected action.

Two things in the prompt are decisions rather than description. It is
deliberately asymmetric, telling the model it is worse to miss a real failure
than to over-report, so an unclear frame resolves to a failure. And it tells the
model that for transparent water it should return a low-confidence pass rather
than invent a verdict from a signal it cannot see, which is where the
clear-liquid limitation lives.

## Running the evaluation

```bash
cd Layer2

python scripts/eval_lopo_scorers.py    # six scorers under the same protocol
python scripts/eval_lopo_layer2.py     # the detector, per well
```

Both read the cached vectors and need no model artefacts, because each
leave-one-plate-out fold fits its own normative model on the training plates'
normal wells and calibrates a threshold from the held-out plate's own first
normal well. Running without the cached vectors fails immediately and says so.

`data/layer2_traj_vectors_p1000.npz` holds 62 scored trajectories, each 9216
numbers: four keyframes cropped to the tip, greyscaled, resized to 48 by 48 and
concatenated, with labels and well ids. Greyscale is deliberate, so the same
failure reads the same way in red dye, yellow dye and water.

Fitting a fresh normative model from frames, rather than from the cached
vectors, needs the detector and the keyframes:

```bash
python scripts/fit_layer2_pca.py --dataset-dir data/eval_v2 \
    --yolo-path models/yolo_tip_1ch.pt
```

## Retraining either detector

`Layer2/train/` holds the Ultralytics configuration of each training run, so the
recipes are in the repository even though the weights and the images are not:

```bash
cd Layer2

unzip aegis-yolo-tip-1ch.zip       -d datasets/
unzip aegis-yolo-tip-8ch-tight.zip -d datasets/

yolo cfg=train/yolo_tip_1ch.yaml
yolo cfg=train/yolo_tip_8ch.yaml
```

Each file records the run that produced the released checkpoint rather than a
recommendation written afterwards, and its header names the few keys changed for
release and why. Neither detector has a training script here, since neither was
trained by one.

Two things are worth reading before trusting a re-run. The 8-channel recipe
forces `optimizer: AdamW` and `lr0: 0.001`, because under the single-channel
recipe's `optimizer: auto` that detector diverged. And the single-channel
weights cannot be reproduced exactly: the released export has no validation
split, and the local split the run used was not retained.

# Licence

MIT at the root, covering everything except a directory that carries its own
licence file. `Layer2/` is the single exception. Since `Layer2/scripts/layer2.py`
imports Ultralytics YOLO, which is AGPL-3.0, and Ultralytics treats both the
code that calls it and the weights its training produces as covered, `Layer2/`
and the two detector checkpoints on Zenodo are AGPL-3.0. The fitted normative
models are scikit-learn artefacts, BSD-3-Clause, and add no further condition.

See `LICENSE` and `Layer2/LICENSE`.

# Citing

```bibtex
@article{setty2026aegis,
  title  = {AEGIS: Assay-Aware Protocol Validation and Runtime Monitoring
            for an Open-Source Liquid Handler},
  author = {Setty, Priyanka V. and Foster, Ian and Ramanathan, Arvind},
  year   = {2026},
  note   = {TODO: venue, volume and DOI}
}
```
