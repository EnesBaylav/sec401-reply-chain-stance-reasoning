# Step-Level CoT Trace Audit (Secondary Diagnostic)

Every incorrect CoT prediction (`is_correct == False` under strict `src/scorer.py`) is assigned to exactly one mutually exclusive diagnostic category. Category sums equal `total_incorrect` for every `model_key x condition`. Raw outputs are shown unedited.

## Category Counts per Model x Condition

| model_key | condition | format_or_typo_only_correct_label | incomplete_or_single_line_trace | root_polarity_error | intermediate_sign_propagation_error | other_cot_error | total_incorrect |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen25_7b | EN-Ordered | 5 | 7 | 5 | 11 | 2 | 30 |
| qwen25_7b | TR-Ordered | 0 | 0 | 6 | 23 | 0 | 29 |
| qwen25_7b | TR-Distractor | 0 | 0 | 9 | 23 | 0 | 32 |
| trendyol_7b | EN-Ordered | 0 | 37 | 4 | 7 | 1 | 49 |
| trendyol_7b | TR-Ordered | 24 | 21 | 2 | 5 | 8 | 60 |
| trendyol_7b | TR-Distractor | 21 | 19 | 2 | 10 | 7 | 59 |
| qwen3_4b | EN-Ordered | 26 | 0 | 0 | 10 | 0 | 36 |
| qwen3_4b | TR-Ordered | 0 | 0 | 4 | 20 | 0 | 24 |
| qwen3_4b | TR-Distractor | 0 | 0 | 0 | 27 | 0 | 27 |
| cosmos_gemma_9b | EN-Ordered | 0 | 0 | 0 | 1 | 0 | 1 |
| cosmos_gemma_9b | TR-Ordered | 0 | 0 | 0 | 13 | 0 | 13 |
| cosmos_gemma_9b | TR-Distractor | 0 | 0 | 0 | 16 | 0 | 16 |
| **Total** | **All cells** | **76** | **84** | **32** | **166** | **18** | **376** |

## Representative Unedited CoT Examples per Category

### `format_or_typo_only_correct_label` (n=76)

#### Example 1: `qwen25_7b | EN-Ordered | final_001`
- ground_truth: `FAVOR`; strict pred_label: `None`; is_valid: `False`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Burak -> Selin -> -1 -> Against
Selin -> Mert -> +1 -> For
Mert -> Deniz -> +1 -> For

ANSWER: FOR
```

#### Example 2: `trendyol_7b | TR-Ordered | final_001`
- ground_truth: `DESTEK`; strict pred_label: `None`; is_valid: `False`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Deniz -> Mert -> (+1) -> Destek
```

### `incomplete_or_single_line_trace` (n=84)

#### Example 1: `qwen25_7b | EN-Ordered | final_007`
- ground_truth: `FAVOR`; strict pred_label: `None`; is_valid: `False`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Mert -> Can -> -1 -> Against
Can -> Deniz -> +1 -> For
Deniz -> Kerem -> +1 -> For

ANSWER: FOR AGAINST
```

#### Example 2: `trendyol_7b | EN-Ordered | final_001`
- ground_truth: `FAVOR`; strict pred_label: `None`; is_valid: `False`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Burak -> Selin -> (-1) -> Disagree
Selin -> Mert -> (+1) -> Agree
Mert -> Deniz -> (+1) -> Agree

Final Stance: FAVOR
```

### `root_polarity_error` (n=32)

#### Example 1: `qwen25_7b | EN-Ordered | final_003`
- ground_truth: `FAVOR`; strict pred_label: `AGAINST`; is_valid: `True`; hops: `3`; negation_count: `2`
- `raw_output` (unedited):

```text
Mert -> Selin -> -1 -> Against
Selin -> Zeynep -> +1 -> Favor
Zeynep -> Burak -> -1 -> Against

ANSWER: AGAINST
```

#### Example 2: `trendyol_7b | EN-Ordered | final_013`
- ground_truth: `FAVOR`; strict pred_label: `AGAINST`; is_valid: `True`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Burak -> Mert -> (+1) -> FAVOR
Mert -> Furkan -> (+1) -> FAVOR
Furkan -> Deniz -> (-1) -> AGAINST

ANSWER: AGAINST
```

### `intermediate_sign_propagation_error` (n=166)

#### Example 1: `qwen25_7b | EN-Ordered | final_005`
- ground_truth: `FAVOR`; strict pred_label: `AGAINST`; is_valid: `True`; hops: `3`; negation_count: `3`
- `raw_output` (unedited):

```text
Selin -> Mert -> -1 -> AGAINST
Mert -> Burak -> +1 -> FOR
Burak -> Furkan -> -1 -> AGAINST

ANSWER: AGAINST
```

#### Example 2: `trendyol_7b | EN-Ordered | final_017`
- ground_truth: `FAVOR`; strict pred_label: `AGAINST`; is_valid: `True`; hops: `3`; negation_count: `3`
- `raw_output` (unedited):

```text
Kerem -> Deniz -> -1 -> Disagree
Deniz -> Mert -> -1 -> Disagree
Mert -> Zeynep -> -1 -> Disagree

ANSWER: AGAINST
```

### `other_cot_error` (n=18)

#### Example 1: `qwen25_7b | EN-Ordered | final_049`
- ground_truth: `FAVOR`; strict pred_label: `None`; is_valid: `False`; hops: `5`; negation_count: `5`
- `raw_output` (unedited):

```text
Zeynep -> None -> -1 -> AGAINST
Ali -> Zeynep -> +1 -> FOR
Deniz -> Ali -> -1 -> AGAINST
Furkan -> Deniz -> +1 -> FOR
Selin -> Furkan -> -1 -> AGAINST
Mert -> Selin -> +1 -> FOR

ANSWER: FOR AGAINST
```

#### Example 2: `trendyol_7b | EN-Ordered | final_018`
- ground_truth: `AGAINST`; strict pred_label: `None`; is_valid: `False`; hops: `3`; negation_count: `1`
- `raw_output` (unedited):

```text
Ece -> +1 -> FAVOR
Furkan -> -1 -> AGAINST
Kerem -> +1 -> FAVOR
Zeynep -> +1 -> FAVOR

Zeynep's final stance is against the campus observatory open evening.
```
