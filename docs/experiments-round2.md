# Round 2 experiments: atypical cases and existing models

## Feedback from the interim presentation

1. Add an evaluation of **atypical cases**, e.g. double first names and double surnames.
2. Add a **comparison with existing models**: knowledgator and OpenAI Privacy Filter
   (overview: [MINTSYFRAGOVUA/pii-ukr-efforts](https://huggingface.co/spaces/MINTSYFRAGOVUA/pii-ukr-efforts)).
3. Organise the presentation better (−1 point).

## Questions

| # | Question | Experiment |
|---|---|---|
| Q1 | Does training on v2 data (large name lexicon, mined addresses) beat v1? | XLM-R v1 vs v2, both evaluated on v1 and v2 internal tests |
| Q2 | How do existing PII models do on Ukrainian court text out of the box? | zero-shot: Privacy Filter, GLiNER-PII ×3, pii-ua |
| Q3 | Is a gap caused by the data or by the architecture? | Privacy Filter and GLiNER-PII fine-tuned on our v2 train |
| Q4 | Which atypical names break which system? | minimal pairs `test_a` → `test_c` (one person rewritten), case × gender slices of `test_a` |
| Q5 | Does our hybrid layer help other models too? | every external system with and without `--hybrid` |

## Systems

| System | Source | Licence | Size | How it is used |
|---|---|---|---|---|
| XLM-R + hybrid (ours) | `FacebookAI/xlm-roberta-base` fine-tuned on synthetic v1 / v2 | MIT | 278M | `scripts/ner_baseline.py` |
| OpenAI Privacy Filter | [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter), [code](https://github.com/openai/privacy-filter) | Apache-2.0 | 1.5B total / 50M active (MoE) | official `opf` package: BIOES + constrained Viterbi; zero-shot and fine-tuned (`opf train`) |
| GLiNER-PII base | [`knowledgator/gliner-pii-base-v1.0`](https://huggingface.co/knowledgator/gliner-pii-base-v1.0) | Apache-2.0 | not stated (ONNX fp16 330 MB) | zero-shot label prompts; fine-tuned (`scripts/gliner_finetune.py`) |
| GLiNER-PII large | [`knowledgator/gliner-pii-large-v1.0`](https://huggingface.co/knowledgator/gliner-pii-large-v1.0) | Apache-2.0 | not stated | zero-shot |
| GLiNER stream PII | [`knowledgator/gliner-stream-pii-v1.0`](https://huggingface.co/knowledgator/gliner-stream-pii-v1.0) | Apache-2.0 | Qwen3-0.6B backbone | zero-shot (stateless calls) |
| pii-ua | [`illia-dagil/pii-ua`](https://huggingface.co/illia-dagil/pii-ua) (listed in the overview) | none declared | LiBERTa-large, 368M | as is: it was trained for this very task (same 4 labels + ОРГАНІЗАЦІЯ) |

Notes for the comparison:
- Privacy Filter and GLiNER-PII are mostly English; none of their cards mention Ukrainian. GLiNER stream reports its
  weakest scores on multilingual legal text (mapa-eur-lex masking F1 0.31).
- Their label sets differ from ours. Each system's mapping to our four categories (and its score threshold) is chosen
  from a small fixed grid on **dev only** (`external_models.py select`); the frozen choice is then applied to every test.
  Example: whether Privacy Filter's `private_date` counts as `ІНФОРМАЦІЯ` (only birth / death dates are PII for us).
- Span-based GLiNER cannot output spans longer than `max_width` = 12 words; 6% of our train entities are longer (mostly
  addresses), so GLiNER's АДРЕСА recall has a ceiling.
- pii-ua reports macro F1 0.904 on the official test on its card. Its training set
  ([`illia-dagil/pii-ua`](https://huggingface.co/datasets/illia-dagil/pii-ua)) is probably built from the same organizer
  corpus, so our internal test documents may overlap with its training documents (with different fillers): its
  internal-test numbers are an upper bound.
- Pseudonyms are assigned by the same function for every system (`scripts/pseudonyms.py`), so consistency and
  deanonymization risk differ only by the detected spans.

## Atypical-name test set (`test_c`): minimal pairs

Question: does a system lose a person *because of how the name is written*? To answer only that, `test_c` is built
as minimal pairs with `test_a` (`scripts/build_atypical.py`):

- take a `test_a` document and its *target* person (the one with the most mentions);
- rewrite only that person with one phenomenon, in the same case, gender and surface template (`Петренка О.І.` →
  `Петренка-Коваля О.І.`); the rest of the document, including every other entity, stays byte-for-byte the same;
- every `test_a` document gives 3 variants with different phenomena (round-robin, so phenomena get equal numbers of
  documents): 1,482 documents from 494 `test_a` documents (32 have no generated persons).

Scoring is paired (`slice_eval.py --base-truth`): the same mentions are scored in `test_a` and in `test_c`, and the
report is the change in recall and in "hidden" (no name leak) per phenomenon, with a 95% bootstrap interval over
documents. The `typical` control replaces the target by another ordinary name: it measures the effect of the swap
itself, so a phenomenon matters only if its change differs from the control. Only mentions that actually show the
phenomenon count (e.g. under `surname_only`, the first full mention of the person is excluded).

| Phenomenon | Example (test_a → test_c) | Docs | Mentions |
|---|---|---:|---:|
| typical (control) | `Демчак Ангеліни Вікентіївни` → `Гринів Василини Якимівни` | 141 | 1,125 |
| double_surname | → `Оніщенко-Шарко Аеліти Михайлівни` | 141 | 1,066 |
| double_first_name | → `Ковбасенко Любові-Серафими Євстратіївни`, `А.-М.` | 139 | 1,022 |
| apostrophe (`'`, `’`, `ʼ`) | `Гавришкевича Ф.А.` → `Хім’яка Ф.А.` | 139 | 989 |
| homonym_surname | → `Гончара В.С.` | 139 | 978 |
| indeclinable_surname | → `Сивих Т.Т.` | 139 | 901 |
| foreign_name | `Б. Л. Смоляка` → `Г. Мюллера`; `Алієв Рашад Ільгар огли`, `Нгуєн Ван Тхань` | 139 | 925 |
| uppercase_surname | → `О. Й. МАЛАШЕНКА` | 139 | 936 |
| surname_only | `Б.Л. Смоляк` → `Карпенко` | 122 | 618 |
| name_patronymic | `Лесика Альберта Леонтійовича` → `Нестора Тихоновича` | 122 | 585 |
| latin_script | `Лесик А. Л.` → `Fedyshyn Vadym Feodosiiovych` | 122 | 432 |

Every set scores 1.0 against itself with `data/evaluate.py`; the build is deterministic (same md5 on re-run).
Homonym and apostrophe surnames are few, so they come from both name pools (all other phenomena: eval pool only).
`test_c` is deliberately unrealistic (every document has one hard person) and its overall F1 is not reported.

Sanity run with the regex baseline (no model, CPU, 4 s): the control changes recall by −0.01 [−0.03, 0.00];
foreign names −0.39, Latin −0.56, surname-only −0.53, name + patronymic −0.52; homonym surnames +0.17 (its name
inventory contains them). So the design separates the effects clearly.

Other slices (`slice_eval.py` without `--base-truth`, any data set): surface shape, case × gender (`test_a`: the
feminine accusative is the known weak case of the generator), НОМЕР / ІНФОРМАЦІЯ subtype, and surface features
(hyphen, apostrophe, uppercase, Latin), which also work on the official test to show atypical names in the real
distribution.

## How to run

```bash
# local (needs notebooks/resources/name_lexicon.csv): build test_c from test_a
python scripts/build_atypical.py

# GPU (Vast.ai, see ../VAST_HOWTO.md): copy code + data and start; copy results back until the run ends
bash scripts/vast_sync.sh push IP PORT
caffeinate -dimsu bash scripts/vast_sync.sh pull IP PORT     # results -> runs/<date>/; destroy the machine by hand after FINAL COPY DONE

# local, after download: paired table (test_a -> test_c) per phenomenon, one column per system
ln -sfn runs/<date> artifacts   # the copied run
python scripts/slice_eval.py --truth data/synthetic/test_c.jsonl --base-truth data/synthetic/test_a.jsonl \
  --metrics recall hidden --out reports/pairs_test_c.json \
  --pred xlmr_v2=artifacts/preds/train_v2/eval_v2/test_c.jsonl \
    opf=artifacts/preds/ext/opf_zeroshot/test_c.jsonl \
    opf_ft=artifacts/preds/ext/opf_ft/test_c.jsonl \
    gliner_base=artifacts/preds/ext/gliner_pii_base/test_c.jsonl \
    gliner_ft=artifacts/preds/ext/gliner_pii_base_ft/test_c.jsonl \
    gliner_large=artifacts/preds/ext/gliner_pii_large/test_c.jsonl \
    gliner_stream=artifacts/preds/ext/gliner_stream_pii/test_c.jsonl \
    pii_ua=artifacts/preds/ext/pii_ua/test_c.jsonl \
  --base-pred xlmr_v2=artifacts/preds/train_v2/eval_v2/test_a.jsonl \
    opf=artifacts/preds/ext/opf_zeroshot/test_a.jsonl \
    opf_ft=artifacts/preds/ext/opf_ft/test_a.jsonl \
    gliner_base=artifacts/preds/ext/gliner_pii_base/test_a.jsonl \
    gliner_ft=artifacts/preds/ext/gliner_pii_base_ft/test_a.jsonl \
    gliner_large=artifacts/preds/ext/gliner_pii_large/test_a.jsonl \
    gliner_stream=artifacts/preds/ext/gliner_stream_pii/test_a.jsonl \
    pii_ua=artifacts/preds/ext/pii_ua/test_a.jsonl
```

The environment for the external models is separate (`requirements-external.txt`, `.venv-ext/`), because the XLM-R
pipeline pins `transformers<5`.

## Anti-leakage protocol

- Mappings, thresholds, checkpoints: chosen on dev only (`select` refuses any file that is not dev).
- The official test gets raw predictions on the GPU machine, but is scored once, locally, with `--final`
  (`external_models.py apply`, `slice_eval.py` and `hybrid_eval.py` refuse it otherwise).
- `test_c` is a test set: nothing in the generator, rules or models may be tuned on it. Fixes motivated by its results
  (e.g. hyphenated names in the boundary repair) must be designed on dev / train and re-measured.

## Results

- Methods 1 / 2 / 2B on dev, test_a, test_b and test_c (per phenomenon, with 95% CIs): [`results/compare_methods.md`](results/compare_methods.md)
- External models, zero-shot and fine-tuned: [`results/external_models.md`](results/external_models.md)
- Hybrid-layer ablation: [`results/hybrid_ablation.md`](results/hybrid_ablation.md)
- Person-mention linking: [`results/linking.md`](results/linking.md)
- Final system on the official test (single run, CPU time and RAM): [`results/final_official.md`](results/final_official.md)
