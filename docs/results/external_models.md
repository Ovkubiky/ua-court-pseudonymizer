# External models vs XLM-R v2 + hybrid (internal sets only)

Relaxed macro F1 (strict in brackets).

| System | dev | test_a | test_b | test_c | risk test_a |
|---|---:|---:|---:|---:|---:|
| XLM-R v2 + hybrid (ours) | 0.906 (0.904) | 0.964 (0.957) | 0.963 (0.957) | 0.952 (0.920) | 0.014 |
| gliner_pii_base | 0.257 (0.172) | 0.265 (0.182) | 0.401 (0.297) | 0.260 (0.177) | 0.590 |
| gliner_pii_base + our hybrid | 0.294 (0.235) | 0.294 (0.238) | 0.432 (0.357) | 0.293 (0.237) | 0.590 |
| gliner_pii_base_ft | 0.710 (0.694) | 0.775 (0.762) | 0.787 (0.775) | 0.767 (0.743) | 0.031 |
| gliner_pii_base_ft + our hybrid | 0.702 (0.695) | 0.770 (0.760) | 0.786 (0.779) | 0.762 (0.743) | 0.031 |
| gliner_pii_large | 0.303 (0.272) | 0.280 (0.249) | 0.423 (0.384) | 0.279 (0.248) | 0.181 |
| gliner_pii_large + our hybrid | 0.447 (0.425) | 0.454 (0.433) | 0.497 (0.474) | 0.457 (0.437) | 0.181 |
| gliner_stream_pii | 0.295 (0.228) | 0.319 (0.238) | 0.459 (0.336) | 0.318 (0.230) | 0.380 |
| gliner_stream_pii + our hybrid | 0.362 (0.300) | 0.376 (0.299) | 0.520 (0.407) | 0.375 (0.296) | 0.380 |
| opf_zeroshot | 0.271 (0.180) | 0.257 (0.170) | 0.423 (0.297) | 0.256 (0.167) | 0.565 |
| opf_zeroshot + our hybrid | 0.303 (0.238) | 0.275 (0.209) | 0.441 (0.340) | 0.276 (0.209) | 0.562 |
| pii_ua | 0.656 (0.612) | 0.666 (0.622) | 0.725 (0.688) | 0.678 (0.629) | 0.014 |
| pii_ua + our hybrid | 0.654 (0.640) | 0.666 (0.651) | 0.723 (0.706) | 0.676 (0.660) | 0.014 |

## test_a, relaxed F1 by category

| System | ОСОБА | АДРЕСА | НОМЕР | ІНФОРМАЦІЯ |
|---|---:|---:|---:|---:|
| XLM-R v2 + hybrid (ours) | 0.971 | 0.962 | 0.956 | 0.969 |
| gliner_pii_base | 0.630 | 0.048 | 0.228 | 0.153 |
| gliner_pii_base + our hybrid | 0.657 | 0.053 | 0.290 | 0.178 |
| gliner_pii_base_ft | 0.973 | 0.421 | 0.872 | 0.832 |
| gliner_pii_base_ft + our hybrid | 0.968 | 0.421 | 0.870 | 0.820 |
| gliner_pii_large | 0.749 | 0.032 | 0.274 | 0.063 |
| gliner_pii_large + our hybrid | 0.752 | 0.032 | 0.503 | 0.530 |
| gliner_stream_pii | 0.773 | 0.255 | 0.132 | 0.118 |
| gliner_stream_pii + our hybrid | 0.778 | 0.290 | 0.271 | 0.166 |
| opf_zeroshot | 0.568 | 0.198 | 0.164 | 0.098 |
| opf_zeroshot + our hybrid | 0.574 | 0.202 | 0.217 | 0.106 |
| pii_ua | 0.933 | 0.675 | 0.219 | 0.839 |
| pii_ua + our hybrid | 0.928 | 0.675 | 0.221 | 0.838 |

## Mapping / threshold (chosen on dev)

- gliner_pii_base: threshold 0.3, dev relaxed at selection 0.2571
- gliner_pii_base_ft: threshold 0.7, dev relaxed at selection 0.7096
- gliner_pii_large: threshold 0.2, dev relaxed at selection 0.3025
- gliner_stream_pii: threshold 0.3, dev relaxed at selection 0.2946
- opf_zeroshot: threshold 0.0, dev relaxed at selection 0.2713
- pii_ua: threshold 0.0, dev relaxed at selection 0.6565
