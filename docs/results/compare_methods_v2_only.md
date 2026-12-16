# Old vs new method

### test_a (526 docs)

| Metric | new: XLM-R v2 + hybrid |
|---|---:|
| Relaxed macro F1 | 0.964 |
| Strict macro F1 | 0.957 |
| Deanonymization risk | 0.014 |
| ОСОБА F1 (relaxed) | 0.971 |
| АДРЕСА F1 (relaxed) | 0.962 |
| НОМЕР F1 (relaxed) | 0.956 |
| ІНФОРМАЦІЯ F1 (relaxed) | 0.969 |

### test_b (377 docs)

| Metric | new: XLM-R v2 + hybrid |
|---|---:|
| Relaxed macro F1 | 0.963 |
| Strict macro F1 | 0.957 |
| Deanonymization risk | 0.004 |
| ОСОБА F1 (relaxed) | 0.988 |
| АДРЕСА F1 (relaxed) | 0.911 |
| НОМЕР F1 (relaxed) | 0.977 |
| ІНФОРМАЦІЯ F1 (relaxed) | 0.975 |

### Atypical names, recall: test_a → test_c on the same mentions (Δ, 95% CI)

| Phenomenon | n | new: XLM-R v2 + hybrid |
|---|---:|---|
| typical | 1125 | 0.996 → 0.996 (+0.000 [+0.000, +0.000]) |
| apostrophe | 989 | 1.000 → 0.941 (-0.059 [-0.093, -0.030]) |
| double_first_name | 1022 | 0.999 → 0.765 (-0.234 [-0.283, -0.191]) |
| double_surname | 1066 | 0.998 → 0.976 (-0.023 [-0.033, -0.013]) |
| foreign_name | 925 | 1.000 → 0.983 (-0.017 [-0.032, -0.007]) |
| homonym_surname | 978 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| indeclinable_surname | 901 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| latin_script | 432 | 0.995 → 0.363 (-0.632 [-0.713, -0.555]) |
| name_patronymic | 585 | 0.997 → 0.997 (+0.000 [+0.000, +0.000]) |
| surname_only | 618 | 0.998 → 0.819 (-0.180 [-0.236, -0.129]) |
| uppercase_surname | 936 | 0.999 → 0.544 (-0.455 [-0.483, -0.427]) |

### Atypical names, hidden: test_a → test_c on the same mentions (Δ, 95% CI)

| Phenomenon | n | new: XLM-R v2 + hybrid |
|---|---:|---|
| typical | 1125 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| apostrophe | 989 | 1.000 → 0.924 (-0.076 [-0.116, -0.043]) |
| double_first_name | 1022 | 1.000 → 0.517 (-0.483 [-0.543, -0.425]) |
| double_surname | 1066 | 1.000 → 0.477 (-0.523 [-0.612, -0.433]) |
| foreign_name | 925 | 1.000 → 0.922 (-0.078 [-0.119, -0.043]) |
| homonym_surname | 978 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| indeclinable_surname | 901 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| latin_script | 432 | 1.000 → 0.352 (-0.648 [-0.734, -0.568]) |
| name_patronymic | 585 | 1.000 → 1.000 (+0.000 [+0.000, +0.000]) |
| surname_only | 618 | 1.000 → 0.827 (-0.173 [-0.223, -0.122]) |
| uppercase_surname | 936 | 1.000 → 0.007 (-0.993 [-0.997, -0.987]) |
