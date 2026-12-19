# SEC 401.2 Artificial Intelligence — Option 4 Project Plan

## Project Title

**Multi-Hop Target-Stance Reasoning in Reply Chains: A Controlled Turkish-English LLM Evaluation**

| Item | Detail |
|---|---|
| Course | SEC 401.2 Artificial Intelligence, ALKU Computer Engineering |
| Project option | Option 4: Propose your own project |
| Group members | Enes Baylav; Ertuğrul Kızıl (2 students) |
| Status | Starter plan — no dataset, model outputs, or results generated yet |

## 1. Option 4 Justification

This project proposes a controlled diagnostic benchmark rather than an application built on an existing dataset. Multi-hop stance reasoning in discussion threads is a concrete, testable LLM capability: the answer depends on tracing who replies to whom and propagating agreement/disagreement signs to a target reply. Using synthetic signed reply graphs on neutral fictional local topics isolates two variables—prompt language and irrelevant side-branch replies—while avoiding world-knowledge and political bias. Deterministic ground truth, strict automatic scoring, open models, and a small locked test set make the study reproducible on a Google Colab T4 GPU and feasible within the course timeline.

## 2. Research Question and Sub-questions

**Main research question:** How do language (English vs. Turkish) and irrelevant side-branch replies (distractors) affect LLM accuracy in 3-to-5-hop target-stance reasoning?

- **SQ1 — Language:** On identical underlying reply graphs, how does accuracy change between `EN-Ordered` and `TR-Ordered`?
- **SQ2 — Distractors:** In Turkish, how does adding two irrelevant side-branch replies change accuracy between `TR-Ordered` and `TR-Distractor`, and which individual cases flip?

All comparisons use the same base cases, deterministic ground truth, and locked prompts.

## 3. Deterministic Task and Fixed-Rule Solver

A **base case** is a signed directed reply graph on a **neutral fictional local topic** (no real politicians, parties, countries, or factual controversies). This keeps the task self-contained: the correct stance must follow from the displayed reply relations, not from world knowledge or political priors.

The **main chain** is an ordered sequence of users u_1 → u_2 → … → u_n, where u_1 is the root post and each u_k (k ≥ 2) replies directly to u_{k-1}. The target is always u_n, the final node of the main chain. **Hop depth** is h = n − 1, the number of reply edges from root to target.

- The root states stance s_1 ∈ {+1, −1} toward the topic.
- Each reply u_k has relation r_k ∈ {+1, −1} to its parent u_{k-1}: +1 = agrees, −1 = disagrees.
- Stance propagates as s_k = s_{k-1} · r_k. The target stance is

  **s_n = s_1 · ∏(r_k for k = 2…n) = s_1 · (−1)^d,**

  where d is the number of disagreement edges in the main chain.
- The fixed mapping is +1 → `FAVOR` (English) / `DESTEK` (Turkish), and −1 → `AGAINST` (English) / `KARŞI` (Turkish).

The deterministic solver computes the label from the graph alone and is the single source of truth. Unit tests will verify the sign-product rule against hand-computed cases.

**Illustrative 3-hop example (not a dataset item):** u_1 supports (+1); u_2 disagrees with u_1 (r_2 = −1, s_2 = −1); u_3 agrees with u_2 (r_3 = +1, s_3 = −1); u_4 disagrees with u_3 (r_4 = −1, s_4 = +1). The target u_4 is therefore `FAVOR` / `DESTEK`. In `TR-Distractor`, two extra replies may attach to earlier nodes, but they are not on the u_1 → … → u_n path and do not change this ground truth.

## 4. Controlled Conditions

Each base case produces exactly three prompts:

| Condition | Language | Main chain | Extra replies | Purpose |
|---|---|---|---|---|
| `EN-Ordered` | English | Complete u_1 → … → u_n in chain order | None | Baseline |
| `TR-Ordered` | Turkish | Equivalent translation of the same chain | None | Language effect (SQ1 vs. `EN-Ordered`) |
| `TR-Distractor` | Turkish | Same Turkish main chain | 2 irrelevant side-branch replies | Distractor effect (SQ2 vs. `TR-Ordered`) |

- Translations preserve speaker meaning, reply links, and agreement/disagreement polarity, and add no hints.
- Every extra reply is an explicit side branch (its reply-to target is shown) and is never an ancestor of u_n; side-branch content does not enter the main-chain sign product.
- Every prompt asks only for the target's final stance in the required answer format. Exact prompt templates, ordering, and distractor placement rules are finalized during the pilot and frozen afterward.

## 5. Dataset Size, Balance, and Locking

### 5.1 Pilot (8 base cases)

The 8-case pilot is built first and kept separate from the final test set. It contains 4 `FAVOR`/`DESTEK` and 4 `AGAINST`/`KARŞI` cases spanning 3-, 4-, and 5-hop chains. The pilot validates:

- English/Turkish templates and translation equivalence;
- the deterministic solver and expected labels;
- prompt clarity and answer-format compliance;
- 4-bit loading, VRAM use, and generation speed on a Colab T4;
- the strict regex scorer and invalid-output handling.

Prompt wording and generation rules may be corrected during the pilot. Once finalized, the test set is generated and locked, and prompts are not changed again. Pilot cases never enter the 60-case test set.

### Pilot Adjustments (Pre-Lock Log)

- **Quantization (4-bit NF4 → 8-bit):** The first pilot run used 4-bit NF4 quantization, but its outputs showed precision-related spelling corruption. The refined pilot therefore switches to uniform **8-bit** loading (`--quantization 8bit`) across all three models on the T4; `4bit` remains selectable only to reproduce the original pilot, and `fp16` is available (and fits on a T4 for `qwen3_4b`). The original `pilot/` outputs are preserved as an audit trail, and refined runs write to separate output folders (`pilot_v2/`, `final/`, `final_cot/`).
- **Tightened `direct` prompt:** The main experiment now explicitly requires a single immediate final line (`ANSWER: FAVOR` / `ANSWER: AGAINST` in English; `CEVAP: DESTEK` / `CEVAP: KARŞI` in Turkish, with the mandatory `CEVAP:` prefix) and forbids explanations, reasoning steps, or extra sentences. This removes the pilot's unfair asymmetry between English chain-of-thought and Turkish direct answering.
- **Planned `cot` extension:** The optional Further Investigation is implemented as an opt-in structured signed-chain trace (`User -> Target -> (+1/-1) -> Stance` / `Kullanıcı -> Hedef -> (+1/-1) -> Tutum`) followed by a single final label line on the same locked 60 cases. The strict scorer is unchanged.

### 5.2 Locked test set (60 base cases; 180 prompts per model)

The test set has 20 cases at each hop depth and is strictly 50% / 50% by final label. Each hop-depth bucket is also balanced 10/10 so that hop depth is not confounded with label.

| Hop depth | FAVOR / DESTEK | AGAINST / KARŞI | Total |
|---:|---:|---:|---:|
| 3 | 10 | 10 | 20 |
| 4 | 10 | 10 | 20 |
| 5 | 10 | 10 | 20 |
| **Total** | **30** | **30** | **60** |

The majority-class baseline is therefore **50.0%** overall and at every hop depth. Each base case yields three condition prompts: 180 prompts per model and 540 core generations across three models. After the pilot, case IDs, graphs, labels, prompt templates, and generation settings are frozen; the test set is not used for tuning. A checksum of the locked test files is recorded before test inference.

## 6. Models and Fixed Inference Settings

All core experiments run on a **Google Colab T4 GPU** with uniform **8-bit quantization** (`bitsandbytes`) by default after the pre-lock pilot adjustment (4-bit NF4 and `fp16` remain selectable; see *Pilot Adjustments* above).

| Role | Model (Hugging Face ID) | Rationale |
|---|---|---|
| Multilingual 7B baseline | `Qwen/Qwen2.5-7B-Instruct` | General multilingual baseline |
| Turkish-adapted 7B | `Trendyol/Trendyol-LLM-7B-chat-v4.1.0` | Turkish-adapted 7B built on Qwen2.5-7B; this matched-size comparison isolates the language-adaptation effect, while differences in training data and chat templates remain a caveat |
| Newer compact model | `Qwen/Qwen3-4B-Instruct-2507` | Newer, smaller multilingual model; tests whether findings hold beyond 7B Qwen2.5-family models |

Fixed protocol:

- Same locked prompts, label protocol, and decoding settings for every model; no task-specific fine-tuning.
- Deterministic decoding: `do_sample=False`; fixed `max_new_tokens=64` for `direct` (`512` for the optional `cot` extension).
- Prompts are unchanged after the pilot. No re-prompting, answer repair, or selective reruns.
- Record for reproducibility: model revision, tokenizer/chat-template version, resolved package versions, quantization configuration, and raw outputs.

## 7. Strict Automatic Scoring and Error Analysis

### 7.1 Output protocol and scorer

- English prompts: one of `ANSWER: FAVOR` or `ANSWER: AGAINST`.
- Turkish prompts: one of `CEVAP: DESTEK` or `CEVAP: KARŞI`.
- Scoring uses a **case-sensitive, Unicode-aware, word-boundary regex** limited to these four canonical labels, so labels cannot match as substrings of longer words (for example, `FAVORABLE` and `DESTEKLE` are rejected). An output is valid only if exactly one language-appropriate label is present; missing, truncated, malformed, non-canonical, or conflicting outputs are invalid.
- Raw model outputs are stored as JSONL exactly as generated and are never edited by hand. Invalid or missing outputs stay in the denominator and count as incorrect (score 0). No manual correction is performed.
- Accuracy is always correct / 60 per model × condition and is directly comparable to the 50.0% majority baseline.

### 7.2 Required analyses

1. **Accuracy and invalid count** per model × condition.
2. **Hop/negation breakdown:** accuracy by hop depth (3, 4, 5) and by the number/parity of disagreement edges, since s_n = s_1 · (−1)^d.
3. **Case-level flips across conditions** for each model: paired transitions `EN-Ordered` ↔ `TR-Ordered`, `TR-Ordered` ↔ `TR-Distractor`, and `EN-Ordered` ↔ `TR-Distractor`. Report flip counts and direction (correct → incorrect, incorrect → correct, including transitions involving invalid outputs) and list the affected case IDs from the raw logs.
4. **Categorized error analysis** of all errors, with one primary category per incorrect output under a rubric fixed before test review. Category assignment never changes automatic scores or raw outputs.

| Category | Definition |
|---|---|
| Format / extraction failure | Invalid or missing canonical label |
| Negation / parity error | Valid wrong label; cumulative stance or agreement/disagreement parity is tracked incorrectly |
| Distractor contamination | Valid wrong label; a side-branch reply is treated as part of the main chain (primarily `TR-Distractor`) |
| Language comprehension error | Valid wrong label; Turkish or English wording or reply structure is misread |
| Reasoning–answer mismatch | Valid wrong label; the reasoning traces the chain correctly but the final label is wrong |
| Other | Valid wrong label not covered above; described individually |

## 8. Optional Further Investigation (Time Permitting)

If time permits after the core results are complete, we will test an **intermediate-representation prompt** on the **exact same locked 60 cases** (all three conditions and all three models, same inference settings and scorer). The model first fills a step-by-step signed chain table—speaker, reply-to, agreement/disagreement relation, and cumulative stance—before emitting the same canonical final label; side-branch replies must be marked as outside the main chain.

This extension is secondary and does not replace the core comparison. For every model × condition, we will report **both gains and drops** relative to the original prompt: accuracy changes, invalid-output changes, and case-level transitions (fixed vs. broken cases). The extension prompt is frozen before its run.

## 9. Reproducibility, Integrity, and Limitations

- **Reproducibility:** deterministic solver, fixed templates for case generation, recorded model revisions and package versions, fixed decoding settings, unit-tested scorer, and scripts that regenerate every table/figure from raw JSONL logs.
- **Integrity:** pilot data are separate from test data; after the pilot, the test set and prompts are locked. No test-set tuning, manual answer edits, or unreported reruns. The optional extension is reported separately and includes regressions.
- **Limitations:** synthetic neutral threads simplify real discussion discourse; 60 cases per condition limits statistical precision for subgroup comparisons; only three models and one core prompt per condition are used; quantized loading may slightly affect outputs; and the Trendyol vs. Qwen2.5 comparison may also reflect training-data and chat-template differences, not language adaptation alone.

## 10. Two-Person Role Split

| Member | Primary responsibilities |
|---|---|
| **Enes Baylav** | Case generator and lock/balance checks, deterministic signed-graph solver, automatic regex scorer, and unit tests (`tests/`). |
| **Ertuğrul Kızıl** | Colab T4 quantized inference pipeline (8-bit default; 4-bit/fp16 selectable), prompt assembly (`direct`/`cot`), deterministic decoding configuration, raw JSONL logging, and the optional signed-chain-table runner. |
| **Both (shared)** | Pilot review and prompt freeze, scoring audit, case-level flip and categorized error analysis, tables/figures, README report, video presentation, and AI assistant disclosure. |

## 11. Submission Checklist

- [ ] **README report** in the repository root covering the research question, method, locked setup, full results, error analysis, limitations, optional extension (if run), and reproduction steps.
- [ ] **Raw, unedited JSONL logs** for all three models and all conditions in `results/raw/`, including invalid outputs.
- [ ] Scored outputs and figures regenerated from raw logs in `results/scored/` and `results/figures/`; test suite passes.
- [ ] **5–10 minute video link** in the README with **both group members on camera**; video files (`*.mp4`, `*.mov`, `*.mkv`, `*.avi`) are not committed.
- [ ] **AI assistant disclosure** stating which tools were used, for which tasks, and how the group verified the work and remains responsible for all content.
- [ ] Final hygiene check: no `.env`, virtual environments, caches, checkpoints, or video files committed to Git.

*This document is a plan only. No dataset files, prompts, model outputs, or results have been generated at this stage.*
