# Контекст для агента: ще одна модель на тренування

Гілка `data-v2-hybrid`. Загальний огляд проєкту: `docs/overview/helicopter-view.md`. Презентація — 17.12, вранці.

## Задача

NER для псевдонімізації українських судових рішень. Модель знаходить символьні спани чотирьох категорій: `ОСОБА`, `АДРЕСА`, `НОМЕР`, `ІНФОРМАЦІЯ`. Код (`ОСОБА_1`, …) призначає `scripts/pseudonyms.py` поверх спанів.

Обмеження фінальної системи:
- відкриті моделі;
- **інференс на CPU**, ≤ 8 ГБ RAM, офіційний тест (240 документів) за ≤ 2 год;
- офлайн.

Метрика: `data/evaluate.py`, головна — relaxed macro F1.

## Що вже є

| Система | Де | Стан |
|---|---|---|
| Regex | `scripts/regex_baseline.py` | готово |
| XLM-R base (BIO), синтетика v1 | `scripts/ner_baseline.py` | офіційний relaxed 0.748 (раунд 1) |
| **Фінальна:** XLM-R base на v2 + гібридний шар + зв'язування згадок | `ner_baseline.py`, `hybrid.py`, `pseudonyms.py` | офіційний relaxed 0.815, strict 0.715; CPU 2.4 хв, 1.54 ГБ |
| XLM-R base на v3 (v2 + 15% складних імен) | `scripts/build_train_hard.py` | тренується на Vast зараз |
| GLiNER-PII (base / large / stream), OpenAI Privacy Filter, `illia-dagil/pii-ua` без дотренування | `scripts/external_models.py` | у черзі на Vast |
| GLiNER-PII base, дотренований на v2 | `scripts/gliner_finetune.py` | у черзі на Vast |
| OpenAI Privacy Filter, дотренований | `scripts/opf_data.py` | не запускається: потрібен GPU ≥ 48–96 ГБ |

Гібридний шар (`scripts/hybrid.py`) не тренується. Це правила (IBAN, РНОКПП, телефони, паспорти, номери, e-mail, дати народження) і ремонт меж спанів поверх будь-якої моделі. Його можна накласти на нову модель через `hybrid.combine(text, spans)`.

## Чого ще не пробували

Це факти з README («Next»), без оцінки:
- інший енкодер у `ner_baseline.py`: там зашито `MODEL_ID = "FacebookAI/xlm-roberta-base"` (рядок 27). Large-версій і українських енкодерів не пробували;
- `uk_ner_web_trf_13class`, spaCy, Stanza;
- публічні NER-датасети (NER-UK 2.0, Ukr-Synth, WikiAnn) як додаткові тренувальні дані;
- правила для адрес та ІНФОРМАЦІЇ (назви військових частин, ТЦК, ТОВ «…»).

## Дані

| Набір | Шлях | Документів |
|---|---|---:|
| train v2 | `data/synthetic/train.jsonl` | 4 895 |
| dev (лише для вибору епохи і порогів) | `data/synthetic/dev.jsonl` | 300 |
| test_a / test_b | `data/synthetic/test_{a,b}.jsonl` | 526 / 377 |
| test_c (нетипові імена, мінімальні пари з test_a) | `data/synthetic/test_c.jsonl` | 1 482 |
| офіційний | `data/test/court_cases.jsonl` | 240 |

`data/` у git немає. Синтетику v1/v2 можна завантажити з HF-репо артефактів (README, «Getting the Data»). test_c будує `python scripts/build_atypical.py`. Решта лежить на ноутбуці Олександри.

Формат: JSONL, кожен рядок `{"id", "original", "annotations": [{"start", "end", "entity", "pseudonym"}]}`. Категорія — це префікс `pseudonym` до `_`.

## Правила (обов'язкові)

- **Офіційний тест уже використано** для фінальної системи. Нову модель на ньому **не оцінювати**. Порівнювати лише на dev / test_a / test_b / test_c.
- Пороги, епохи й маппінги вибирати лише на dev.
- Імена train і eval не перетинаються. Нові тренувальні дані не повинні містити імен із test_c. Перевірка: `scripts/verify_synthetic_data.py`.

## GPU

- Машина Vast (RTX 5090, 32 ГБ VRAM, 30 ГБ RAM, 16 CPU) **зайнята** нічним прогоном у tmux-сесії `exp`. Зараз зайнято 7 ГБ VRAM, GPU завантажений на 97%. Цей прогін не чіпати.
- Друга модель на тій самій GPU сповільнить обидва прогони і може впасти за пам'яттю. Варіанти: окрема машина у Влада або запуск після `ALL DONE` (оцінка: через ~3–4 год від 21:13).
- Завантаження з ноутбука на Vast йде ~0.3 МБ/с. Код і дані треба пересилати з `rsync -z`.
- Порядок роботи з Vast: `VAST_HOWTO.md`, `scripts/vast_sync.sh`. Машину ніхто не знищує автоматично.

## Як оцінити нову модель так само, як решту

1. Передбачення у форматі `{"id", "annotations": [{"start", "end", "pseudonym"}]}`. Псевдоніми дає `pseudonyms.assign_pseudonyms(text, spans)`, де `spans` — це `[(start, end, "ОСОБА"), …]`.
2. Метрики: `python data/evaluate.py data/synthetic/test_a.jsonl preds.jsonl` (те саме для dev і test_b).
3. Нетипові імена: `python scripts/slice_eval.py --truth data/synthetic/test_c.jsonl --base-truth data/synthetic/test_a.jsonl …` (приклад у `docs/round2/experiments-round2.md`).
4. Для таблиці поруч із методами 1 / 2 / 2B: додати запис `"назва": ("preds/<name>/eval_v2", True)` у `METHODS` у `scripts/compare_methods.py` (`True` означає накласти гібридний шар). Скрипт очікує сирі спани `<run>/preds/<name>/eval_v2/<split>.raw.jsonl` для dev, test_a, test_b і test_c у форматі `{"id", "spans": [[start, end, "КАТЕГОРІЯ"], …]}`.

## Числа для порівняння (метод 2 = фінальна модель, на синтетиці)

- test_a: relaxed 0.964, strict 0.957;
- test_b: relaxed 0.963, strict 0.957;
- test_c за явищами: `docs/results/compare_methods_v2_only.md`.
