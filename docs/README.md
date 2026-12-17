# Documentation

Start with the main [README](../README.md) for the task, data, models and how to reproduce them.

| Folder / file | What is there |
|---|---|
| [`presentation.pdf`](presentation.pdf) | Final presentation (Ukrainian) |
| [`overview/helicopter-view.md`](overview/helicopter-view.md) | Project status from above: what is done, what is not, results in one place (Ukrainian) |
| [`overview/presentation-notes.md`](overview/presentation-notes.md) | Facts and slide outline for the interim (round 1) presentation |
| [`data/DECISION_LOG.md`](data/DECISION_LOG.md) | How the synthetic training data was built and why: splits, name cases, data v2 |
| [`data/data-quality.md`](data/data-quality.md) | Synthetic data quality report (data v1) |
| [`data/manual-review.md`](data/manual-review.md) | Manual review of 20 dev documents |
| [`baselines/`](baselines/) | Round 1 reports: regex baseline, XLM-R baseline |
| [`round2/experiments-round2.md`](round2/experiments-round2.md) | Round 2 plan, systems and evaluation protocol |
| [`round2/round2-walkthrough.md`](round2/round2-walkthrough.md) | Round 2 changes explained step by step (Ukrainian) |
| [`round2/handoff-extra-model.md`](round2/handoff-extra-model.md) | Brief for training one more model for the comparison (Ukrainian) |
| [`results/`](results/) | Result tables; start with [`final_official.md`](results/final_official.md) |

`results/`:

| File | What is there |
|---|---|
| `final_official.md`, `final_official_eval.txt` | Final system on the official test (single run) and CPU / RAM |
| `compare_methods.md` | Methods 1 / 2 / 2B on dev, test_a, test_b, test_c |
| `compare_methods_v2_only.md` | Method 2 alone, the first round 2 table |
| `external_models.md` | GLiNER-PII, OpenAI Privacy Filter, pii-ua vs our system |
| `hybrid_ablation.md` | XLM-R v2 with and without the hybrid layer |
| `linking.md` | Person-mention linking off vs on |
| `cosine.md` | Cosine similarity on the official test |
