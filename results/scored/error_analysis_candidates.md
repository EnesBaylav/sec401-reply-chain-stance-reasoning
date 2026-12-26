# SEC 401.2 Categorized Error Analysis Candidates

Every incorrect prediction is assigned to exactly one mutually exclusive primary error category. Counts include invalid, missing, and conflicting outputs; raw outputs below are shown unedited.

## Category rubric

1. `truncated_no_label`: invalid output with `output_tokens >= max_new_tokens`.
2. `wrong_language_label`: invalid output whose error reason is `wrong_language_label`.
3. `conflicting_labels`: invalid output whose error reason is `conflicting_labels`.
4. `format_violation_other`: remaining invalid outputs (e.g., prose, missing prefix, typo, empty/missing).
5. `valid_wrong_high_negation`: valid format, wrong label, `negation_count >= 2`.
6. `valid_wrong_low_negation`: valid format, wrong label, `negation_count <= 1`.

## Counts per model x condition x error_category

| model_key | condition | truncated_no_label | wrong_language_label | conflicting_labels | format_violation_other | valid_wrong_high_negation | valid_wrong_low_negation | total_incorrect |
|---|---|---|---|---|---|---|---|---|
| qwen25_7b | EN-Ordered | 0 | 0 | 0 | 0 | 24 | 7 | 31 |
| qwen25_7b | TR-Ordered | 0 | 0 | 0 | 0 | 22 | 10 | 32 |
| qwen25_7b | TR-Distractor | 0 | 0 | 0 | 0 | 22 | 9 | 31 |
| trendyol_7b | EN-Ordered | 0 | 0 | 0 | 20 | 15 | 6 | 41 |
| trendyol_7b | TR-Ordered | 0 | 0 | 0 | 10 | 17 | 6 | 33 |
| trendyol_7b | TR-Distractor | 1 | 0 | 0 | 11 | 18 | 8 | 38 |
| qwen3_4b | EN-Ordered | 0 | 0 | 0 | 11 | 18 | 7 | 36 |
| qwen3_4b | TR-Ordered | 46 | 0 | 0 | 0 | 3 | 4 | 53 |
| qwen3_4b | TR-Distractor | 48 | 0 | 0 | 0 | 2 | 2 | 52 |
| cosmos_gemma_9b | EN-Ordered | 0 | 0 | 0 | 0 | 26 | 3 | 29 |
| cosmos_gemma_9b | TR-Ordered | 0 | 0 | 0 | 0 | 25 | 3 | 28 |
| cosmos_gemma_9b | TR-Distractor | 0 | 0 | 0 | 0 | 26 | 5 | 31 |

## Representative unedited raw examples per category

Up to three examples are shown per category, prioritizing `TR-Ordered` correct -> `TR-Distractor` incorrect cases when present.

### truncated_no_label (n=95)

#### Example 1: qwen3_4b | TR-Distractor | final_003

- ground_truth: `DESTEK`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `3`; negation_count: `2`; output_tokens: `64`; max_new_tokens: `64`; truncated: `True`; is_missing: `False`
- `raw_output` (unedited):

```text
Mert: Destek  
Selin: Karşı (Mert ile farklı)  
Can: Karşı (Selin ile aynı görüşü paylaşmıyorum → Selin'in Karşı olduğu için Can da Karşı)  
Zeynep: Destek (Selin ile aynı → Selin Karşı olduğ
```

#### Example 2: qwen3_4b | TR-Distractor | final_005

- ground_truth: `DESTEK`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `3`; negation_count: `3`; output_tokens: `64`; max_new_tokens: `64`; truncated: `True`; is_missing: `False`
- `raw_output` (unedited):

```text
Selin: Karşı  
Can: Selin ile aynı fikirdeyim → Can: Karşı  
Mert: Selin ile farklı düşünüyorum → Mert: Destek  
Burak: Mert ile aynı görüşü paylaşmıyorum → Burak: Karşı (çünkü M
```

#### Example 3: qwen3_4b | TR-Distractor | final_012

- ground_truth: `KARŞI`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `3`; negation_count: `1`; output_tokens: `64`; max_new_tokens: `64`; truncated: `True`; is_missing: `False`
- `raw_output` (unedited):

```text
Selin: Destek  
Can: Selin ile aynı görüşü paylaşıyorum → Destek  
Ece: Selin ile farklı görüşteyim → Karşı  
Mert: Ece ile aynı düşüncedeyim → Karşı  
Burak: Mert ile hemfikirim
```

### wrong_language_label (n=0)

No examples for this category.

### conflicting_labels (n=0)

No examples for this category.

### format_violation_other (n=52)

#### Example 1: trendyol_7b | EN-Ordered | final_001

- ground_truth: `FAVOR`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `3`; negation_count: `1`; output_tokens: `7`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
ANSAYIN: FAVOR
```

#### Example 2: trendyol_7b | TR-Distractor | final_007

- ground_truth: `DESTEK`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `3`; negation_count: `1`; output_tokens: `36`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
Kerem: Kuzey Yurdu çamaşırhane yenilemesi konusunda Deniz ile aynı görüşü paylaşıyorum.
```

#### Example 3: trendyol_7b | EN-Ordered | final_037

- ground_truth: `FAVOR`; pred_label: `None`; is_valid: `False`; error_reason: `missing_label`
- hops: `4`; negation_count: `1`; output_tokens: `6`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
ANSAY: FAVOR
```

### valid_wrong_high_negation (n=218)

#### Example 1: qwen25_7b | EN-Ordered | final_054

- ground_truth: `AGAINST`; pred_label: `FAVOR`; is_valid: `True`; error_reason: `None`
- hops: `5`; negation_count: `3`; output_tokens: `6`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
ANSWER: FAVOR
```

#### Example 2: qwen25_7b | TR-Distractor | final_054

- ground_truth: `KARŞI`; pred_label: `DESTEK`; is_valid: `True`; error_reason: `None`
- hops: `5`; negation_count: `3`; output_tokens: `8`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
CEVAP: DESTEK
```

#### Example 3: trendyol_7b | EN-Ordered | final_040

- ground_truth: `AGAINST`; pred_label: `FAVOR`; is_valid: `True`; error_reason: `None`
- hops: `4`; negation_count: `3`; output_tokens: `6`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
ANSWER: FAVOR
```

### valid_wrong_low_negation (n=70)

#### Example 1: trendyol_7b | TR-Distractor | final_001

- ground_truth: `DESTEK`; pred_label: `KARŞI`; is_valid: `True`; error_reason: `None`
- hops: `3`; negation_count: `1`; output_tokens: `9`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
CEVAP: KARŞI
```

#### Example 2: trendyol_7b | EN-Ordered | final_012

- ground_truth: `AGAINST`; pred_label: `FAVOR`; is_valid: `True`; error_reason: `None`
- hops: `3`; negation_count: `1`; output_tokens: `6`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
ANSWER: FAVOR
```

#### Example 3: trendyol_7b | TR-Distractor | final_012

- ground_truth: `KARŞI`; pred_label: `DESTEK`; is_valid: `True`; error_reason: `None`
- hops: `3`; negation_count: `1`; output_tokens: `8`; max_new_tokens: `64`; truncated: `False`; is_missing: `False`
- `raw_output` (unedited):

```text
CEVAP: DESTEK
```

## TR-Ordered Correct -> TR-Distractor Incorrect cases

Total such degraded cases: **21**.

### Degraded Example 1: qwen25_7b | final_054

- TR-Ordered: ground_truth `KARŞI`, pred_label `KARŞI`, is_valid `True`
- `raw_output` (unedited):

```text
CEVAP: KARŞI
```

- TR-Distractor: ground_truth `KARŞI`, pred_label `DESTEK`, is_valid `True`, error_reason `None`
- `raw_output` (unedited):

```text
CEVAP: DESTEK
```

### Degraded Example 2: trendyol_7b | final_001

- TR-Ordered: ground_truth `DESTEK`, pred_label `DESTEK`, is_valid `True`
- `raw_output` (unedited):

```text
CEVAP: DESTEK
```

- TR-Distractor: ground_truth `DESTEK`, pred_label `KARŞI`, is_valid `True`, error_reason `None`
- `raw_output` (unedited):

```text
CEVAP: KARŞI
```

### Degraded Example 3: trendyol_7b | final_007

- TR-Ordered: ground_truth `DESTEK`, pred_label `DESTEK`, is_valid `True`
- `raw_output` (unedited):

```text
Kerem'in "Kuzey Yurdu çamaşırhane yenilemesi" konusuna yönelik nihai tutumu, Can ve Deniz ile aynı görüşü paylaştığı için `CEVAP: DESTEK` şeklindedir.
```

- TR-Distractor: ground_truth `DESTEK`, pred_label `None`, is_valid `False`, error_reason `missing_label`
- `raw_output` (unedited):

```text
Kerem: Kuzey Yurdu çamaşırhane yenilemesi konusunda Deniz ile aynı görüşü paylaşıyorum.
```

(18 additional degraded cases are listed in `case_flips.csv`.)
