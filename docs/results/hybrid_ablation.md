# XLM-R v2: без гібридного шару vs з ним (зв'язування згадок увімкнене в обох)

| Набір | Метрика | v2 без hybrid | v2 + hybrid |
|---|---|---:|---:|
| dev | Relaxed macro F1 | 0.976 | 0.906 |
| dev | Strict macro F1 | 0.974 | 0.904 |
| dev | ОСОБА F1 (relaxed) | 0.978 | 0.975 |
| dev | АДРЕСА F1 (relaxed) | 0.975 | 0.750 |
| dev | НОМЕР F1 (relaxed) | 0.971 | 0.930 |
| dev | ІНФОРМАЦІЯ F1 (relaxed) | 0.981 | 0.967 |
| dev | Ризик деанонімізації | 0.017 | 0.017 |
| dev | B³ F1 | 0.990 | 0.990 |
| test_a | Relaxed macro F1 | 0.969 | 0.964 |
| test_a | Strict macro F1 | 0.966 | 0.957 |
| test_a | ОСОБА F1 (relaxed) | 0.975 | 0.971 |
| test_a | АДРЕСА F1 (relaxed) | 0.954 | 0.962 |
| test_a | НОМЕР F1 (relaxed) | 0.958 | 0.956 |
| test_a | ІНФОРМАЦІЯ F1 (relaxed) | 0.988 | 0.969 |
| test_a | Ризик деанонімізації | 0.014 | 0.014 |
| test_a | B³ F1 | 0.987 | 0.986 |
| test_b | Relaxed macro F1 | 0.976 | 0.963 |
| test_b | Strict macro F1 | 0.972 | 0.957 |
| test_b | ОСОБА F1 (relaxed) | 0.988 | 0.988 |
| test_b | АДРЕСА F1 (relaxed) | 0.959 | 0.911 |
| test_b | НОМЕР F1 (relaxed) | 0.979 | 0.977 |
| test_b | ІНФОРМАЦІЯ F1 (relaxed) | 0.981 | 0.975 |
| test_b | Ризик деанонімізації | 0.004 | 0.004 |
| test_b | B³ F1 | 0.980 | 0.979 |
| test_c | Relaxed macro F1 | 0.955 | 0.952 |
| test_c | Strict macro F1 | 0.926 | 0.920 |
| test_c | ОСОБА F1 (relaxed) | 0.920 | 0.923 |
| test_c | АДРЕСА F1 (relaxed) | 0.952 | 0.960 |
| test_c | НОМЕР F1 (relaxed) | 0.968 | 0.964 |
| test_c | ІНФОРМАЦІЯ F1 (relaxed) | 0.979 | 0.962 |
| test_c | Ризик деанонімізації | 0.086 | 0.084 |
| test_c | B³ F1 | 0.951 | 0.951 |
| official | Relaxed macro F1 | 0.760 | 0.815 |
| official | Strict macro F1 | 0.663 | 0.715 |
| official | ОСОБА F1 (relaxed) | 0.971 | 0.976 |
| official | АДРЕСА F1 (relaxed) | 0.704 | 0.758 |
| official | НОМЕР F1 (relaxed) | 0.849 | 0.873 |
| official | ІНФОРМАЦІЯ F1 (relaxed) | 0.517 | 0.654 |
| official | Ризик деанонімізації | 0.118 | 0.116 |
| official | B³ F1 | 0.993 | 0.993 |

Відтворення: `python scripts/hybrid_ablation.py --final --out docs/results/hybrid_ablation.md`.
Офіційний рядок — абляція вже зафіксованої фінальної системи (v2 + hybrid + зв'язування); на його основі нічого не обирається.

Примітки:
- dev, АДРЕСА: з hybrid 152 FN замість 0; 149 з них — один документ (117911349), де `join_pieces` склеює список
  адрес, розділених `, `, у 4 спани (найдовший 2 974 символи). Без цього документа (299 docs): relaxed 0.973 без
  hybrid, 0.960 з hybrid; strict 0.971 / 0.958.
- Для моделі v2 гібридний шар до вибору фінальної системи на dev не перевірявся.
