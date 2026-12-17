# Ukrainian Court-Decision Pseudonymizer

A local, CPU-only pseudonymizer for Ukrainian court decisions. It finds personal data of natural persons and
replaces every mention of the same entity within a decision with one deterministic code: `ОСОБА_1`, `АДРЕСА_1`,
`НОМЕР_1` or `ІНФОРМАЦІЯ_1`.

The system is an XLM-RoBERTa token classifier trained on synthetic labelled court decisions. A rule-based hybrid
layer sits on top of it, and a person-mention linker makes sure that `Петренко О.О.` and `Петренка Олега Олеговича`
get the same pseudonym.

**Model on the Hugging Face Hub:** [`ua-court-pseudonymizer/xlm-roberta-base-ua-pseudonymizer`](https://huggingface.co/ua-court-pseudonymizer/xlm-roberta-base-ua-pseudonymizer).
This is the round-1 checkpoint (trained on synthetic v1 data, relaxed F1 0.748), not the final system. The final v2
checkpoint is not published yet.

**Presentation:** [`docs/presentation.pdf`](docs/presentation.pdf) (Ukrainian).

| Category | What it covers |
|---|---|
| `ОСОБА` | names of natural persons, in any case and surface form (`Прізвище І.П.`, `Ім'я Прізвище`, …) |
| `АДРЕСА` | residential or registration addresses |
| `НОМЕР` | РНОКПП / ІПН, passport and ID-card numbers, phones, IBANs, licence plates, military-unit numbers |
| `ІНФОРМАЦІЯ` | birth / death dates, e-mails, URLs, nicknames, unit and institution names |

Judges, public officials, court numbers, case numbers and legal-entity identifiers are **not** personal data and are
kept.

## Results

On the 240-document annotated test set (`data/test/court_cases.jsonl`), scored once with `data/evaluate.py` after
all modelling choices were fixed:

| System | Relaxed macro F1 | Strict macro F1 | Deanonymization risk ↓ | Consistency B³ F1 |
|---|---:|---:|---:|---:|
| Regex baseline | 0.485* | – | – | – |
| XLM-R trained on synthetic v1 | 0.748 | 0.663 | 0.154 | 0.819 |
| **XLM-R trained on v2 + hybrid layer + linking (final)** | **0.815** | **0.715** | **0.116** | **0.993** |

\* exploratory: the regex rules were compared on this test set.

Final system per category (relaxed F1): ОСОБА 0.976, АДРЕСА 0.758, НОМЕР 0.873, ІНФОРМАЦІЯ 0.654.
CPU inference on all 240 documents: 2.4 min and 1.54 GB peak RSS, well inside the 2-hour / 8 GB budget.

The table below compares against existing PII models on our internal synthetic test (`test_a`, relaxed macro F1).
Thresholds and category mappings were chosen on dev:

| System | test_a |
|---|---:|
| **Ours: XLM-R v2 + hybrid** | **0.964** |
| knowledgator GLiNER-PII base, fine-tuned on our data | 0.775 |
| `illia-dagil/pii-ua` | 0.666 |
| knowledgator GLiNER-PII large, zero-shot | 0.280 |
| OpenAI Privacy Filter, zero-shot | 0.257 |

Full tables: [`docs/results/`](docs/results/). They include the atypical-name evaluation (double surnames, Latin
script, uppercase, surname-only, … with 95% CIs), the hybrid-layer ablation, the linking ablation and cosine
similarity ([`cosine.md`](docs/results/cosine.md): 0.836 for the gold pseudonymization; the final system's cosine
has not been measured).

## How it works

```text
2024 court corpus (44,758 decisions; PII already replaced by placeholders ОСОБА_1, АДРЕСА_2, …)
   │  notebooks/generate_data.ipynb: fill placeholders with fictional values, inflect names by case
   │  and gender (pymorphy3 + context rules), generate valid IBANs / РНОКПП, write character offsets
   ▼
synthetic labelled data: train 4,895 · dev 300 · test_a 526 · test_b 377 · test_c 1,482 docs
   │  scripts/ner_baseline.py train: FacebookAI/xlm-roberta-base + BIO head, 256-token windows, stride 128
   ▼
model spans
   │  scripts/hybrid.py: span-boundary repair + high-precision rules (IBAN mod-97, РНОКПП checksum,
   │  phones, passports, plates, e-mails, birth dates, …)
   ▼
final spans
   │  scripts/pseudonyms.py: link mentions of the same person, assign ОСОБА_1, АДРЕСА_1, …
   ▼
JSONL: {"id": ..., "annotations": [{"start": 19, "end": 42, "pseudonym": "ОСОБА_1"}, ...]}
```

## Repository structure

| Path | Purpose |
|---|---|
| **Data** | |
| `notebooks/generate_data.ipynb` | Synthetic data pipeline: splits → generation → checks (`DATA_VERSION` 1 / 2) |
| `notebooks/synth_utils.py` | Generation logic: case and gender rules, name inflection, value generators |
| `notebooks/resources/name_declensions.csv` | Manually reviewed Ukrainian name forms |
| `scripts/build_resources.py` | Builds the v2 generator resources (name lexicon, streets, settlements) |
| `scripts/verify_synthetic_data.py` | Offset, overlap, split-separation and name-pool anti-leakage checks |
| `scripts/build_atypical.py` | Builds `test_c`: minimal pairs with `test_a`, one atypical name per document |
| `scripts/build_train_hard.py` | Builds train v3 (v2 + 15% atypical names) |
| `notebooks/data_stats.ipynb`, `notebooks/enhanced_eda.ipynb` | Exploratory data analysis |
| **Models** | |
| `scripts/ner_baseline.py` | XLM-R training, inference and evaluation (CLI: `train` / `infer` / `evaluate`) |
| `scripts/hybrid.py` | Hybrid layer: boundary repair, rules and merging |
| `scripts/pseudonyms.py` | Pseudonym assignment and person-mention linking, shared by all systems |
| `scripts/regex_baseline.py` | Regex + dictionary baseline |
| `scripts/external_models.py`, `gliner_finetune.py`, `opf_data.py` | Existing PII models, zero-shot and fine-tuned |
| **Evaluation** | |
| `scripts/hybrid_eval.py`, `hybrid_ablation.py`, `link_eval.py` | Rule precision, hybrid ablation, linking ablation |
| `scripts/slice_eval.py`, `compare_methods.py`, `ext_table.py` | Per-slice / paired atypical-name evaluation and result tables |
| `scripts/vast_experiments.sh`, `vast_sync.sh` | Runs all GPU experiments on one rented machine |
| `tests/` | Unit tests (pytest) |
| **Documentation** | |
| [`docs/README.md`](docs/README.md), [`scripts/README.md`](scripts/README.md) | Indexes of the documentation and of all scripts |
| `docs/data/` | Synthetic-data decisions (`DECISION_LOG.md`), quality report (v1), manual review of 20 documents |
| `docs/round2/` | Round-2 experiment questions, systems and protocol |
| `docs/results/`, `docs/baselines/` | Result tables (final system first) and round-1 baseline reports |
| `docs/overview/`, `docs/presentation.pdf` | Project status, presentation notes and the final presentation |

## Installation

Requires Python 3.12. GPU is optional: it is needed for training in reasonable time, while inference runs on CPU.

```bash
git clone https://github.com/Ovkubiky/ua-court-pseudonymizer.git
cd ua-court-pseudonymizer
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q tests                             # sanity check, no data needed
```

The notebooks use a kernel named `nlp-anonymization`; register it once with
`python -m ipykernel install --user --name nlp-anonymization --display-name "Python (nlp-anonymization)"`.
The external-model baselines need a separate environment because they require `transformers>=5`:
`python -m venv .venv-ext && .venv-ext/bin/pip install -r requirements-external.txt`.

## Data

Datasets are not stored in git. All files go under `data/`, which is ignored by git.

| Data | Source | Location |
|---|---|---|
| Test set (240 annotated decisions), evaluator, 2024 court corpus | [Google Drive folder](https://drive.google.com/drive/folders/1T7Ub_6xuS5zwP5LioX745dnfQ5JrGkEg) | `data/test/court_cases.jsonl`, `data/evaluate.py`, `data/train/2024-court-decisions.parquet` |
| Ukrainian name frequency dictionary (GPL-3.0) | [lang-uk/name_freq_dict_uk](https://github.com/lang-uk/name_freq_dict_uk) | `data/external/name_freq_dict_uk/` |
| Generated synthetic splits and generator resources | [HF dataset `ua-court-pseudonymizer-artifacts`](https://huggingface.co/datasets/ua-court-pseudonymizer/ua-court-pseudonymizer-artifacts), or regenerate (see below) | `data/synthetic/`, `notebooks/resources/` |

```bash
pip install gdown huggingface_hub
gdown --folder "https://drive.google.com/drive/folders/1T7Ub_6xuS5zwP5LioX745dnfQ5JrGkEg" -O data
git clone --depth 1 https://github.com/lang-uk/name_freq_dict_uk data/external/name_freq_dict_uk

# optional: pre-built synthetic data instead of regenerating it
hf download ua-court-pseudonymizer/ua-court-pseudonymizer-artifacts --repo-type dataset --local-dir artifacts
mkdir -p data/synthetic data/synthetic_v1
cp artifacts/synthetic/v2/* data/synthetic/ && cp artifacts/synthetic/v1/* data/synthetic_v1/
cp artifacts/resources/*.csv notebooks/resources/
```

Input format: one JSON object per line with `id` and `original` (the decision text). Synthetic and test files also
carry `annotations` (`start`, `end`, `entity`, `pseudonym`, character offsets into `original`).

## How to run

### Pseudonymize documents with the trained model

```bash
# any JSONL with `id` and `original`
python scripts/ner_baseline.py infer --input my_docs.jsonl --output preds/my_docs.jsonl --cpu \
  --checkpoint baselines/ner_xlm_roberta_v2/selected
```

`--checkpoint` accepts a local directory (default: `baselines/ner_xlm_roberta_v2/selected`, produced by step 2
below) or a Hugging Face model ID such as `ua-court-pseudonymizer/xlm-roberta-base-ua-pseudonymizer`.
`--no-hybrid` switches off the rule layer. `--offline` uses only locally cached files.

### Full pipeline

**1. Preprocessing: synthetic training data.** Generation is deterministic: each document is seeded by its ID, and
splits are fixed by `data/synthetic/splits.csv`.

```bash
python scripts/build_resources.py                     # name lexicon, streets, settlements (v2 resources)
(cd notebooks && jupyter nbconvert --to notebook --execute generate_data.ipynb --inplace)
python scripts/build_atypical.py                      # test_c (atypical names)
python scripts/build_train_hard.py                    # train v3 (optional)
python scripts/verify_synthetic_data.py               # offsets, self-check = 1.0, split / name-pool separation
```

**2. Training** (GPU; about 26 min on an RTX 4090; `--device mps` works on Apple Silicon):

```bash
python scripts/ner_baseline.py train --data-dir data/synthetic --output-dir baselines/ner_xlm_roberta_v2 \
  --seed 42 --epochs 3 --batch-size 8 --gradient-accumulation 2 --learning-rate 2e-5 \
  --max-length 256 --stride 128
```

The epoch with the best dev relaxed macro F1 is copied to `baselines/ner_xlm_roberta_v2/selected/`. Add
`--max-train-docs 16 --max-dev-docs 4 --epochs 1` for a quick smoke run.

**3. Evaluation on internal splits** (`dev`, `test_a`, `test_b`, `test_c`):

```bash
python scripts/ner_baseline.py infer --split test_a --checkpoint baselines/ner_xlm_roberta_v2/selected \
  --output preds/test_a.jsonl --raw-output preds/test_a.raw.jsonl
python scripts/ner_baseline.py evaluate --split test_a --predictions preds/test_a.jsonl --output preds/test_a.metrics.json
python scripts/hybrid_eval.py ablation --truth data/synthetic/test_a.jsonl --raw preds/test_a.raw.jsonl
python scripts/slice_eval.py --truth data/synthetic/test_c.jsonl --base-truth data/synthetic/test_a.jsonl \
  --pred ours=preds/test_c.jsonl --base-pred ours=preds/test_a.jsonl --out preds/pairs.json
```

**4. Final evaluation on the annotated test set** (once, after every choice is fixed):

```bash
python scripts/ner_baseline.py infer --split official --cpu --offline \
  --checkpoint baselines/ner_xlm_roberta_v2/selected --output preds/official.jsonl
python data/evaluate.py data/test/court_cases.jsonl preds/official.jsonl
```

**5. Baselines and comparisons:**

```bash
python scripts/regex_baseline.py                      # regex baseline; rewrites docs/baselines/regex.md (committed report: v1 data)
python scripts/hybrid_eval.py rules --truth data/synthetic/dev.jsonl   # precision of each rule
.venv-ext/bin/python scripts/external_models.py --help                 # GLiNER-PII, OpenAI Privacy Filter, pii-ua
STAGES="xlmr xlmr_v3 external gliner_ft" bash scripts/vast_experiments.sh   # all GPU experiments in one run
```

## Evaluation protocol

`data/evaluate.py` reports relaxed and strict NER macro F1 over the four categories (relaxed F1 is the main metric),
deanonymization risk by name, and consistency B³ F1. To prevent leakage:

- the test set's `annotations` and `pseudonymized` fields are never used for training, rule design or tuning;
  epochs, thresholds and rules are chosen on the synthetic dev split only;
- splits are disjoint by document ID, and synthetic test names never appear in the training name pool
  (`verify_synthetic_data.py`); no `test_c` surname reaches train v3;
- `hybrid_eval.py`, `slice_eval.py` and `external_models.py` refuse the test set unless `--final` is passed.

## Limitations

- `ІНФОРМАЦІЯ` and `АДРЕСА` recall on the real test set (0.50 and 0.69) stays well below `ОСОБА` (0.96). The
  synthetic data does not cover every way these appear in Supreme Court decisions.
- Atypical names hurt the v2 model: names in Latin script, fully uppercase surnames and double first names are
  often missed (`docs/results/compare_methods.md`). Training on v3 closes most of this gap on synthetic data.
- The data quality report (`docs/data/data-quality.md`) was written for synthetic v1.
- The final v2 checkpoint is not published, and the Hub model is the round-1 checkpoint. Reproducing the final
  numbers requires retraining (step 2).

## Authors

- Oleksandra Ostafiichuk ([@Ovkubiky](https://github.com/Ovkubiky))
- Sofiia Sampara ([@sofiasampara76](https://github.com/sofiasampara76))
- Vladyslav Sydorak ([@Vladick102](https://github.com/Vladick102))
- Ostap Pavlyshyn ([@Ostik24](https://github.com/Ostik24))

## License

Code: [MIT](LICENSE). The name dictionary `lang-uk/name_freq_dict_uk` used to build the generator resources is
GPL-3.0. The court corpus and the annotated test set come from the source dataset linked above and are not
redistributed here.
