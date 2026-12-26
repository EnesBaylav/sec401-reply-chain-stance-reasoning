# SEC 401.2 Main Summary Metrics

**Primary score:** `accuracy_pct = 100 * correct / total`. Invalid, missing, truncated, wrong-language, and conflicting outputs stay in the denominator and count as incorrect.

`valid_only_accuracy_pct` is a **secondary diagnostic** (correct / valid) and is **not** the primary score. `majority_baseline_pct` is computed from the dataset's true label counts per condition.

## Per-model x condition summary

| model_key | condition | total | valid | invalid | correct | accuracy_pct | majority_baseline_pct | valid_only_accuracy_pct | pred_positive_count | pred_negative_count | mean_output_tokens | truncated_count | mean_latency_sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen25_7b | EN-Ordered | 60 | 60 | 0 | 29 | 48.3% | 50.0% | 48.3% | 15 | 45 | 6.0 | 0 | 1.417 |
| qwen25_7b | TR-Ordered | 60 | 60 | 0 | 28 | 46.7% | 50.0% | 46.7% | 4 | 56 | 8.9 | 0 | 2.162 |
| qwen25_7b | TR-Distractor | 60 | 60 | 0 | 29 | 48.3% | 50.0% | 48.3% | 7 | 53 | 8.9 | 0 | 2.207 |
| trendyol_7b | EN-Ordered | 60 | 40 | 20 | 19 | 31.7% | 50.0% | 47.5% | 32 | 8 | 6.5 | 0 | 1.485 |
| trendyol_7b | TR-Ordered | 60 | 50 | 10 | 27 | 45.0% | 50.0% | 54.0% | 7 | 43 | 14.1 | 0 | 3.130 |
| trendyol_7b | TR-Distractor | 60 | 48 | 12 | 22 | 36.7% | 50.0% | 45.8% | 5 | 43 | 16.4 | 1 | 3.665 |
| qwen3_4b | EN-Ordered | 60 | 49 | 11 | 24 | 40.0% | 50.0% | 49.0% | 3 | 46 | 6.1 | 0 | 1.739 |
| qwen3_4b | TR-Ordered | 60 | 14 | 46 | 7 | 11.7% | 50.0% | 50.0% | 3 | 11 | 53.4 | 46 | 13.146 |
| qwen3_4b | TR-Distractor | 60 | 12 | 48 | 8 | 13.3% | 50.0% | 66.7% | 2 | 10 | 53.0 | 48 | 13.083 |
| cosmos_gemma_9b | EN-Ordered | 60 | 60 | 0 | 31 | 51.7% | 50.0% | 51.7% | 39 | 21 | 4.0 | 0 | 1.379 |
| cosmos_gemma_9b | TR-Ordered | 60 | 60 | 0 | 32 | 53.3% | 50.0% | 53.3% | 40 | 20 | 7.3 | 0 | 2.527 |
| cosmos_gemma_9b | TR-Distractor | 60 | 60 | 0 | 29 | 48.3% | 50.0% | 48.3% | 33 | 27 | 7.5 | 0 | 2.608 |

Notes:
- `pred_positive_count` counts predicted FAVOR/DESTEK; `pred_negative_count` counts predicted AGAINST/KARŞI.
- `mean_output_tokens` and `mean_latency_sec` average non-missing numeric record fields.
- `truncated_count` counts records with `output_tokens >= max_new_tokens`.

## Ground-truth label balance

| condition | label | count | pct |
|---|---|---|---|
| EN-Ordered | FAVOR | 30 | 50.0% |
| EN-Ordered | AGAINST | 30 | 50.0% |
| TR-Ordered | DESTEK | 30 | 50.0% |
| TR-Ordered | KARŞI | 30 | 50.0% |
| TR-Distractor | DESTEK | 30 | 50.0% |
| TR-Distractor | KARŞI | 30 | 50.0% |
