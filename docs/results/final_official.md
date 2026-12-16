# Фінальна система на офіційному тесті (один запуск)

Система: XLM-R base, натренований на синтетиці v2 + гібридний шар (`scripts/hybrid.py`) + зв'язування згадок
(`scripts/pseudonyms.py`, рішення прийнято за dev, `docs/results/linking.md`). Вибір зафіксовано до запуску.

```bash
python scripts/ner_baseline.py infer --split official --cpu --offline \
  --checkpoint baselines/ner_xlm_roberta_v2/selected --output preds/final/official.jsonl
python data/evaluate.py data/test/court_cases.jsonl preds/final/official.jsonl
```

Повний вивід оцінювача: `docs/results/final_official_eval.txt`.

| | Метод 1 (XLM-R v1, раунд 1) | Фінальна система |
|---|---:|---:|
| Relaxed macro F1 | 0.748 | 0.815 |
| Strict macro F1 | 0.663 | 0.715 |
| Ризик деанонімізації | 0.154 | 0.116 (100 з 862 осіб) |
| Узгодженість B³ F1 | 0.819 | 0.993 |
| ОСОБА F1 (relaxed) | 0.960 | 0.976 |
| АДРЕСА F1 (relaxed) | 0.611 | 0.758 |
| НОМЕР F1 (relaxed) | 0.843 | 0.873 |
| ІНФОРМАЦІЯ F1 (relaxed) | 0.579 | 0.654 |

Recall за категоріями (фінальна система): ОСОБА 0.959, АДРЕСА 0.691, НОМЕР 0.792, ІНФОРМАЦІЯ 0.500.

## Ресурси (CPU, `--cpu --offline`)

| | Метод 1 | Фінальна система |
|---|---|---|
| Машина | Linux (див. `docs/baselines/ner.md`) | MacBook (Apple Silicon), CPU |
| Час на 240 документів | 1 248 с (20.8 хв) | 142.6 с (2.4 хв), `/usr/bin/time -l` |
| Пікова RSS | 1.69 ГБ | 1.54 ГБ |
| Обмеження задачі | ≤ 2 год, ≤ 8 ГБ | ≤ 2 год, ≤ 8 ГБ |

Заміри зроблено на різних машинах; час між ними не порівнюваний.
