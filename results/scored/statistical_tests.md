# Statistical Significance & 95% Wilson Confidence Intervals

All primary accuracy estimates use strict automatic scoring (`src/scorer.py`), keeping invalid/truncated outputs in the denominator as incorrect. Confidence intervals are two-sided **95% Wilson score intervals** ($z = 1.9600$). Paired comparisons use the **exact two-sided McNemar test** computed from discordant counts (`C->I` vs. `I->C`): `***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$, `ns` $p \ge 0.05$.

## 1. 95% Wilson Score Confidence Intervals

| mode | model_key | condition | correct/total | accuracy_pct | 95% Wilson CI |
|---|---|---|---:|---:|---|
| direct | qwen25_7b | EN-Ordered | 29/60 | 48.3% | [36.2%, 60.7%] |
| direct | qwen25_7b | TR-Ordered | 28/60 | 46.7% | [34.6%, 59.1%] |
| direct | qwen25_7b | TR-Distractor | 29/60 | 48.3% | [36.2%, 60.7%] |
| direct | trendyol_7b | EN-Ordered | 19/60 | 31.7% | [21.3%, 44.2%] |
| direct | trendyol_7b | TR-Ordered | 27/60 | 45.0% | [33.1%, 57.5%] |
| direct | trendyol_7b | TR-Distractor | 22/60 | 36.7% | [25.6%, 49.3%] |
| direct | qwen3_4b | EN-Ordered | 24/60 | 40.0% | [28.6%, 52.6%] |
| direct | qwen3_4b | TR-Ordered | 7/60 | 11.7% | [5.8%, 22.2%] |
| direct | qwen3_4b | TR-Distractor | 8/60 | 13.3% | [6.9%, 24.2%] |
| direct | cosmos_gemma_9b | EN-Ordered | 31/60 | 51.7% | [39.3%, 63.8%] |
| direct | cosmos_gemma_9b | TR-Ordered | 32/60 | 53.3% | [40.9%, 65.4%] |
| direct | cosmos_gemma_9b | TR-Distractor | 29/60 | 48.3% | [36.2%, 60.7%] |
| cot | qwen25_7b | EN-Ordered | 30/60 | 50.0% | [37.7%, 62.3%] |
| cot | qwen25_7b | TR-Ordered | 31/60 | 51.7% | [39.3%, 63.8%] |
| cot | qwen25_7b | TR-Distractor | 28/60 | 46.7% | [34.6%, 59.1%] |
| cot | trendyol_7b | EN-Ordered | 11/60 | 18.3% | [10.6%, 29.9%] |
| cot | trendyol_7b | TR-Ordered | 0/60 | 0.0% | [0.0%, 6.0%] |
| cot | trendyol_7b | TR-Distractor | 1/60 | 1.7% | [0.3%, 8.9%] |
| cot | qwen3_4b | EN-Ordered | 24/60 | 40.0% | [28.6%, 52.6%] |
| cot | qwen3_4b | TR-Ordered | 36/60 | 60.0% | [47.4%, 71.4%] |
| cot | qwen3_4b | TR-Distractor | 33/60 | 55.0% | [42.5%, 66.9%] |
| cot | cosmos_gemma_9b | EN-Ordered | 59/60 | 98.3% | [91.1%, 99.7%] |
| cot | cosmos_gemma_9b | TR-Ordered | 47/60 | 78.3% | [66.4%, 86.9%] |
| cot | cosmos_gemma_9b | TR-Distractor | 44/60 | 73.3% | [61.0%, 82.9%] |

## 2. Paired Exact McNemar Tests — Direct Condition Shifts

| model_key | pair_label | acc_from | acc_to | delta_pp | C->C | C->I | I->C | I->I | discordant_n | exact_mcnemar_p | sig |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen25_7b | EN-Ordered -> TR-Ordered | 48.3% | 46.7% | -1.7 | 19 | 10 | 9 | 22 | 19 | 1.000000 | `ns` |
| qwen25_7b | TR-Ordered -> TR-Distractor | 46.7% | 48.3% | +1.7 | 27 | 1 | 2 | 30 | 3 | 1.000000 | `ns` |
| trendyol_7b | EN-Ordered -> TR-Ordered | 31.7% | 45.0% | +13.3 | 4 | 15 | 23 | 18 | 38 | 0.255875 | `ns` |
| trendyol_7b | TR-Ordered -> TR-Distractor | 45.0% | 36.7% | -8.3 | 21 | 6 | 1 | 32 | 7 | 0.125000 | `ns` |
| qwen3_4b | EN-Ordered -> TR-Ordered | 40.0% | 11.7% | -28.3 | 5 | 19 | 2 | 34 | 21 | 0.000221 | `***` |
| qwen3_4b | TR-Ordered -> TR-Distractor | 11.7% | 13.3% | +1.7 | 3 | 4 | 5 | 48 | 9 | 1.000000 | `ns` |
| cosmos_gemma_9b | EN-Ordered -> TR-Ordered | 51.7% | 53.3% | +1.7 | 23 | 8 | 9 | 20 | 17 | 1.000000 | `ns` |
| cosmos_gemma_9b | TR-Ordered -> TR-Distractor | 53.3% | 48.3% | -5.0 | 22 | 10 | 7 | 21 | 17 | 0.629059 | `ns` |

## 3. Paired Exact McNemar Tests — CoT Condition Shifts

| model_key | pair_label | acc_from | acc_to | delta_pp | C->C | C->I | I->C | I->I | discordant_n | exact_mcnemar_p | sig |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen25_7b | EN-Ordered -> TR-Ordered | 50.0% | 51.7% | +1.7 | 19 | 11 | 12 | 18 | 23 | 1.000000 | `ns` |
| qwen25_7b | TR-Ordered -> TR-Distractor | 51.7% | 46.7% | -5.0 | 22 | 9 | 6 | 23 | 15 | 0.607239 | `ns` |
| trendyol_7b | EN-Ordered -> TR-Ordered | 18.3% | 0.0% | -18.3 | 0 | 11 | 0 | 49 | 11 | 0.000977 | `***` |
| trendyol_7b | TR-Ordered -> TR-Distractor | 0.0% | 1.7% | +1.7 | 0 | 0 | 1 | 59 | 1 | 1.000000 | `ns` |
| qwen3_4b | EN-Ordered -> TR-Ordered | 40.0% | 60.0% | +20.0 | 19 | 5 | 17 | 19 | 22 | 0.016901 | `*` |
| qwen3_4b | TR-Ordered -> TR-Distractor | 60.0% | 55.0% | -5.0 | 25 | 11 | 8 | 16 | 19 | 0.647606 | `ns` |
| cosmos_gemma_9b | EN-Ordered -> TR-Ordered | 98.3% | 78.3% | -20.0 | 46 | 13 | 1 | 0 | 14 | 0.001831 | `**` |
| cosmos_gemma_9b | TR-Ordered -> TR-Distractor | 78.3% | 73.3% | -5.0 | 36 | 11 | 8 | 5 | 19 | 0.647606 | `ns` |

## 4. Paired Exact McNemar Tests — Direct -> CoT Prompt Shifts

| model_key | pair_label | acc_from | acc_to | delta_pp | C->C | C->I | I->C | I->I | discordant_n | exact_mcnemar_p | sig |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen25_7b | EN-Ordered: direct -> cot | 48.3% | 50.0% | +1.7 | 19 | 10 | 11 | 20 | 21 | 1.000000 | `ns` |
| qwen25_7b | TR-Ordered: direct -> cot | 46.7% | 51.7% | +5.0 | 21 | 7 | 10 | 22 | 17 | 0.629059 | `ns` |
| qwen25_7b | TR-Distractor: direct -> cot | 48.3% | 46.7% | -1.7 | 22 | 7 | 6 | 25 | 13 | 1.000000 | `ns` |
| trendyol_7b | EN-Ordered: direct -> cot | 31.7% | 18.3% | -13.3 | 5 | 14 | 6 | 35 | 20 | 0.115318 | `ns` |
| trendyol_7b | TR-Ordered: direct -> cot | 45.0% | 0.0% | -45.0 | 0 | 27 | 0 | 33 | 27 | <0.000001 | `***` |
| trendyol_7b | TR-Distractor: direct -> cot | 36.7% | 1.7% | -35.0 | 1 | 21 | 0 | 38 | 21 | 0.000001 | `***` |
| qwen3_4b | EN-Ordered: direct -> cot | 40.0% | 40.0% | +0.0 | 18 | 6 | 6 | 30 | 12 | 1.000000 | `ns` |
| qwen3_4b | TR-Ordered: direct -> cot | 11.7% | 60.0% | +48.3 | 6 | 1 | 30 | 23 | 31 | <0.000001 | `***` |
| qwen3_4b | TR-Distractor: direct -> cot | 13.3% | 55.0% | +41.7 | 5 | 3 | 28 | 24 | 31 | 0.000005 | `***` |
| cosmos_gemma_9b | EN-Ordered: direct -> cot | 51.7% | 98.3% | +46.7 | 31 | 0 | 28 | 1 | 28 | <0.000001 | `***` |
| cosmos_gemma_9b | TR-Ordered: direct -> cot | 53.3% | 78.3% | +25.0 | 30 | 2 | 17 | 11 | 19 | 0.000729 | `***` |
| cosmos_gemma_9b | TR-Distractor: direct -> cot | 48.3% | 73.3% | +25.0 | 23 | 6 | 21 | 10 | 27 | 0.005925 | `**` |
