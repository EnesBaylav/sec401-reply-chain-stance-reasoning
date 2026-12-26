# Multi-Hop Target-Stance Reasoning in Reply Chains: A Controlled Turkish–English LLM Evaluation

[![CI](https://github.com/EnesBaylav/sec401-reply-chain-stance-reasoning/actions/workflows/ci.yml/badge.svg)](https://github.com/EnesBaylav/sec401-reply-chain-stance-reasoning/actions/workflows/ci.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EnesBaylav/sec401-reply-chain-stance-reasoning/blob/main/notebooks/run_colab_eval.ipynb) [![Live Case Explorer](https://img.shields.io/badge/Live_Case_Explorer-GitHub_Pages-2557a7)](https://enesbaylav.github.io/sec401-reply-chain-stance-reasoning/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Course:** SEC 401.2 Artificial Intelligence — ALKU Department of Computer Engineering (Option 4: Independent Research Project)  
**Group Members:** Enes Baylav, Ertuğrul Kızıl  
**Presentation Video:** [Watch 5–10 min presentation video](VIDEO_LINK_HERE) *(Video files such as `*.mp4`, `*.mov`, `*.mkv`, and `*.avi` are excluded from GitHub via `.gitignore`.)*

---

## 1. Abstract & Research Questions

Determining a speaker's stance in a nested online discussion requires multi-hop relational tracking: following explicit reply pointers from a root post through a sequence of agreement and disagreement edges while ignoring irrelevant side branches. We present a controlled diagnostic benchmark of 60 locked synthetic signed reply chains (`seed=2026`) spanning 3-, 4-, and 5-hop depths on 20 neutral fictional campus/civic topics, evaluated across three matched conditions (`EN-Ordered`, `TR-Ordered`, `TR-Distractor`) with exact 50%/50% label balance (`majority baseline = 50.0%`), deterministic ground truth (`src/solver.py`), and strict automatic regex scoring (`src/scorer.py`). We evaluate **four open instruction-tuned LLMs across two model families** (1,440 total inferences: 720 `direct` + 720 `cot`) under uniform 8-bit quantization and greedy decoding: `Qwen/Qwen2.5-7B-Instruct`, `Trendyol/Trendyol-LLM-7B-chat-v4.1.0` (Turkish-adapted Qwen2.5-7B), `Qwen/Qwen3-4B-Instruct-2507`, and `ytu-ce-cosmos/Turkish-Gemma-9b-v0.1` (Turkish-adapted Gemma-2 9B).

**Main Research Question:** How do prompt language (English vs. Turkish) and irrelevant side-branch replies (distractors) affect LLM accuracy in 3-to-5-hop target-stance reasoning?

- **SQ1 (Language Effect):** On identical underlying signed reply graphs, how does accuracy change between `EN-Ordered` and `TR-Ordered`?
- **SQ2 (Distractor Effect):** In Turkish, how does adding two irrelevant side-branch replies change accuracy between `TR-Ordered` and `TR-Distractor`, and which individual cases flip?

**Headline Findings:**
- **Locked `direct` baseline (720 core generations):** Single-pass parity tracking fails across both Qwen and Gemma-2 families (`285/720 = 39.6%` overall). All 9 Qwen-family cells fall below the `50.0%` majority baseline, while `cosmos_gemma_9b` (9B) hovers right around chance (`51.7%` `EN-Ordered`, `53.3%` `TR-Ordered`, `48.3%` `TR-Distractor`, `0` invalid). `qwen25_7b` (`48.3%` / `46.7%` / `48.3%`, `0` invalid) masks severe negative-class collapse (`56/60` = `93.3%` `KARŞI` in `TR-Ordered`). `trendyol_7b` rises from `31.7%` (`EN-Ordered`, 20 `ANSAYIN:` prefix failures) to `45.0%` (`TR-Ordered`) and drops `−8.3 pp` to `36.7%` under `TR-Distractor`. `qwen3_4b` collapses to `11.7%` / `13.3%` in Turkish due to 64-token truncation (`46/60` and `48/60` invalid).
- **Optional structured-trace `cot` investigation (720 additional generations):** Requiring an explicit signed chain (`User -> Target -> (+1/-1) -> Stance`) with `max_new_tokens=512` proves **benchmark solvability** and exposes a **pure cross-lingual reasoning gap**: `cosmos_gemma_9b` surges to **`98.3%`** (`59/60`, `+46.7 pp`, $p < 0.000001$, `0` invalid) in `EN-Ordered`, **`78.3%`** (`47/60`, `+25.0 pp`, $p = 0.000729$, `0` invalid) in `TR-Ordered`, and **`73.3%`** (`44/60`, `+25.0 pp`, $p = 0.005925$, `0` invalid) in `TR-Distractor`. With `0` invalid outputs in both languages, its **`−20.0 pp`** drop from English to Turkish (`98.3% → 78.3%`, $p = 0.001831$) isolates a pure, format-free cross-lingual reasoning deficit even on a Turkish-adapted 9B model. Meanwhile, `qwen3_4b` surges in Turkish (`11.7% → 60.0%`, `+48.3 pp`; `13.3% → 55.0%`, `+41.7 pp`, `0` invalid) while `EN-Ordered` stays at `40.0%` strict (`83.3%` relaxed diagnostic) due to 30 `ANSWER: FAVER` spelling errors, and Turkish-adapted `trendyol_7b` collapses (`45.0% → 0.0%`, `−45.0 pp`; `36.7% → 1.7%`, `−35.0 pp`) by omitting `CEVAP:`—a stark contrast with `cosmos_gemma_9b`.

---

## 2. Brief Related Work

Our diagnostic design sits at the intersection of **synthetic multi-hop reasoning benchmarks**, **structured intermediate prompting**, and **thread-level stance detection**:

1. **Controlled Multi-Hop Reasoning Benchmarks:** Diagnostic text benchmarks such as **StepGame** (Shi, Zhang, & Lipani, 2022) evaluate multi-hop relational composition over synthetic templates with controllable hop depth and distractor statements. Recent follow-ups decompose where multi-hop LLM reasoning breaks down: **SpaRC and SpaRP** (Rizvi, Zhu, & Gurevych, 2024) characterize spatial relation graphs and path generation, while **DecompSR** (McPheat et al., 2026) isolates compositional multi-hop bottlenecks through decomposed evaluations. In Turkish NLP, **TimeRes** (Demir, Atlamaz, & Üsküdarlı, 2026) highlights the importance of controlled, language-specific benchmarks for diagnosing Turkish LLM reasoning rather than relying solely on English-centric suites.
2. **Structured Intermediate Representations:** Chain-of-thought prompting (Wei et al., 2022) and structured narrative/symbolic reformulations such as **Narrative-of-Thought** (Zhang, Beauchamp, & Wang, 2024) show that externalizing intermediate relational state can unlock latent multi-step reasoning—yet adherence to structured output protocols varies across instruction-tuned models.
3. **Target-Dependent Stance in Discussion Threads:** Target-specific stance classification (`FAVOR`, `AGAINST`, `NONE`) was standardized on isolated posts by **SemEval-2016 Task 6** (Mohammad et al., 2016) and extended to conversation trees and reply-chain propagation in **SemEval-2017 Task 8: RumourEval** (Derczynski et al., 2017). Real social media threads, however, entangle relational graph traversal with world knowledge, political priors, and sarcasm.

Our benchmark bridges these lines of work: it pairs the **target-stance reply-chain** semantics of threaded stance detection with the **deterministic graph ground truth, matched cross-lingual templates, and adversarial distractors** of synthetic multi-hop diagnostics—isolating Turkish vs. English relational parity tracking free of real-world entity bias.

---

## 3. Test Set & Method

### 3.1 Formal Task Definition & Deterministic Solver

Each base case is a signed directed reply graph on a neutral fictional local/campus topic. The **main chain** is an ordered path of distinct users $u_1 \to u_2 \to \dots \to u_n$ with hop depth $h = n - 1 \in \{3, 4, 5\}$:

- The root post $u_1$ targets `"TOPIC"` and states root stance $s_1 \in \{+1, -1\}$.
- Each subsequent reply $u_k$ ($k = 2, \dots, n$) explicitly replies to $u_{k-1}$ with relation $r_k \in \{+1, -1\}$, where $+1$ denotes agreement and $-1$ denotes disagreement.
- Stance propagates multiplicatively along the chain as $s_k = s_{k-1} \cdot r_k$, giving the exact target stance of the query user $u_n$:

$$s_n = s_1 \prod_{k=2}^{n} r_k = s_1 (-1)^d$$

where $d = \sum_{k=2}^{n} \mathbb{I}[r_k = -1]$ is the number of disagreement edges (`negation_count`) on the main chain. The final label maps $+1 \mapsto$ `FAVOR` (EN) / `DESTEK` (TR) and $-1 \mapsto$ `AGAINST` (EN) / `KARŞI` (TR).

Ground truth is computed exclusively by `src/solver.py` (`solve_case`), which enforces full graph integrity before returning the sign product: non-empty unique usernames across main chain and distractors, root target equal to `"TOPIC"`, strictly contiguous reply targets (`chain[k]["target"] == chain[k-1]["user"]`), integer `rel` in `{-1, +1}`, and `query_user == chain[-1]["user"]`. Side-branch replies are validated for username uniqueness and excluded from the sign product.

### 3.2 Neutral Topics, Matched Templates & Controlled Conditions

To eliminate world-knowledge priors and political sentiment shortcuts, `src/templates.py` defines **20 neutral fictional local/campus topics** (e.g., *Kuzey Park bisiklet yolu* / *North Park bike lane*; *Kuzey Yurdu çamaşırhane yenilemesi* / *North Dorm laundry room renovation*), **10 short cross-lingual names** (`Ali`, `Burak`, `Can`, `Deniz`, `Ece`, `Furkan`, `Selin`, `Mert`, `Zeynep`, `Kerem`), and **5 matched Turkish/English template pairs** for each of the four relation types (`root_plus`, `root_minus`, `reply_plus`, `reply_minus`), with Turkish-safe initial capitalization (`i -> İ`, `ı -> I`).

Each base case is rendered into three controlled conditions (`src/generate_dataset.py`):

| Condition | Language | Thread Content | Purpose |
|---|---|---|---|
| `EN-Ordered` | English | Main chain $u_1 \to \dots \to u_n$ in chain order | English baseline |
| `TR-Ordered` | Turkish | Matched Turkish translation of identical chain | Isolates language effect (**SQ1** vs. `EN-Ordered`) |
| `TR-Distractor` | Turkish | Same Turkish main chain + 2 irrelevant side-branch replies (`X`, `Y`) | Isolates distractor effect (**SQ2** vs. `TR-Ordered`) |

In `TR-Distractor`, distractor `X` replies to a non-final main-chain user and is inserted mid-thread directly after its target, while distractor `Y` replies to `X` and is placed as the **last line of the discussion** immediately before the question. Crucially, the generator enforces `leaf_sign(Y) == -ground_truth_sign` on every case, so any recency or final-post heuristic yields the wrong label.

### 3.3 Locked 60-Case Balance & Pre-Lock Pilot Log

The final test set `data/test_60.json` (`seed=2026`, schema `1.0`, SHA-256 `35a42e4a3f84e18fe3fd32f9216ffe4962fcdea60d149d6424bfe7c1193ab721`) contains **60 base cases** (180 prompts per model; 720 generations per prompt mode across 4 models; **1,440 total inferences**):

| Hop Depth ($h$) | `FAVOR` / `DESTEK` | `AGAINST` / `KARŞI` | Total Cases | Majority Baseline |
|---:|---:|---:|---:|---:|
| 3 | 10 | 10 | 20 | 50.0% |
| 4 | 10 | 10 | 20 | 50.0% |
| 5 | 10 | 10 | 20 | 50.0% |
| **Total** | **30** | **30** | **60** | **50.0%** |

Disagreement counts span $d \in \{1, 2, 3, 4, 5\}$ with exact distribution `{1: 16, 2: 17, 3: 15, 4: 8, 5: 4}` (35 odd-negation, 25 even-negation cases).

**Pilot & Pre-Lock Log:** Before generating `data/test_60.json`, we validated the entire pipeline on a separate 8-case pilot (`data/pilot_8.json`, `seed=42`, 4 `FAVOR`/`DESTEK` and 4 `AGAINST`/`KARŞI` across 3/4/5 hops; never included in the 60-case test set):
1. **`pilot` (4-bit NF4) → `pilot_v2` (8-bit):** Initial 4-bit NF4 pilot runs exhibited precision-related spelling corruption in short label tokens. We switched uniformly to **8-bit quantization** (`bitsandbytes`) across all three models before locking.
2. **Tightened `direct` prompt:** Pilot outputs revealed an asymmetry in which English prompts elicited free-form chain-of-thought while Turkish prompts produced terse answers. We froze a symmetric `direct` prompt forbidding explanations and requiring an immediate single-line canonical label (`ANSWER: ...` / `CEVAP: ...`), reserving structured step-by-step tracing for the separate `cot` extension.
3. **Locking:** After verifying `pilot_v2`, `data/test_60.json` and `src/prompts.py` were frozen; no test-set tuning, prompt edits, or selective reruns occurred afterward.

---

## 4. Models, Prompts, Settings & Scoring Rule

### 4.1 Models & Inference Configuration

| Model Key | Hugging Face Model ID | Architecture / Role |
|---|---|---|
| `qwen25_7b` | `Qwen/Qwen2.5-7B-Instruct` | Qwen2.5 7B — general multilingual baseline |
| `trendyol_7b` | `Trendyol/Trendyol-LLM-7B-chat-v4.1.0` | Qwen2.5 7B — Turkish-adapted 7B (matched-size comparison vs. `qwen25_7b`) |
| `qwen3_4b` | `Qwen/Qwen3-4B-Instruct-2507` | Qwen3 4B — newer compact multilingual model |
| `cosmos_gemma_9b` | `ytu-ce-cosmos/Turkish-Gemma-9b-v0.1` | Gemma-2 9B — Turkish-adapted cross-family model (tests generalization beyond Qwen & contrasts with `trendyol_7b`) |

**Fixed Inference Protocol (`src/run_eval.py`):**
- **Quantization:** Uniform `8-bit` (`BitsAndBytesConfig(load_in_8bit=True)`) across all four models and both prompt modes.
- **Decoding:** Deterministic greedy decoding (`do_sample=False`, `temperature=None`, `top_p=None`, `top_k=None`) via each model's official `apply_chat_template(..., add_generation_prompt=True)`. For `cosmos_gemma_9b`, `chat_template_system_fallback` was logged as `False` across all 360 records (180 `direct` + 180 `cot`), confirming native `system` + `user` chat-template support without fallback.
- **Token Budgets:** `max_new_tokens=64` for `direct`; `max_new_tokens=512` for `cot`.
- **Software Versions:** Core 3-model runs (`results/raw/env_info.json`, `results/raw_cot/env_info.json`): `Python 3.13.18`, `PyTorch 2.14.1+cu130`, `transformers 5.27.1`, `bitsandbytes 0.51.0`, `accelerate 1.16.0`, `CUDA 13.0`. `cosmos_gemma_9b` runs (`results/raw/env_info_cosmos_gemma_9b.json`, `results/raw_cot/env_info_cosmos_gemma_9b.json`): identical stack except `transformers 5.24.1`.
- **Hardware Transparency Note:** All `direct` runs (including `cosmos_gemma_9b`) and both `cosmos_gemma_9b` `direct`/`cot` runs executed on a Google Colab **Tesla T4** GPU (`gpu_name = "Tesla T4"`). During the earlier 3-model `cot` run, `qwen25_7b` and `trendyol_7b` ran on a Google Colab **L4** GPU (faster throughput ~0.15–0.17 s/token), while the final `qwen3_4b` invocation ran on **Tesla T4** and overwrote `results/raw_cot/env_info.json`. Under deterministic greedy decoding with identical 8-bit weights and locked prompts, the T4 vs. L4 difference affects inference latency only.

### 4.2 Locked Prompts (`src/prompts.py`)

<details>
<summary><b>Click to expand exact locked English and Turkish prompts (<code>direct</code> and <code>cot</code>)</b></summary>

**English System Prompt (`EN-Ordered`):**
```text
You are a careful reasoning assistant. Determine a user's final stance in a reply chain using only the replies and reply targets given in the discussion. Do not use outside knowledge.

Rules:
1. The first post is the root and states the root author's stance toward the topic.
2. Each reply either agrees with the user it replies to or disagrees with that user.
3. If a user agrees with someone, the user takes the same stance on the topic; if a user disagrees, the user takes the opposite stance.
4. A reply determines only the stance of the user who wrote it; it does not change any other user's stance. Determine the stance of the query user named below.
5. Ignore replies that are not part of the chain leading to the query user.
```

**English User Prompt (`direct`):**
```text
Topic: {topic}

Discussion:
{text}

Question: Based only on the discussion above, what is {query_user}'s final stance toward the topic "{topic}"?

Do NOT write explanations, reasoning steps, or extra sentences. Start immediately with a single line in this exact format: `ANSWER: FAVOR` or `ANSWER: AGAINST`.
```

**Turkish System Prompt (`TR-Ordered` & `TR-Distractor`):**
```text
Sen dikkatli bir akıl yürütme asistanısın. Bir kullanıcının bir yanıt zincirindeki nihai tutumunu yalnızca tartışmada verilen yanıtları ve kimin kime yanıt verdiğini kullanarak belirle. Dış bilgi kullanma.

Kurallar:
1. İlk gönderi kök gönderidir ve kök yazarının konuya yönelik tutumunu belirtir.
2. Her yanıt, yanıtladığı kullanıcıyla aynı fikirde olduğunu ya da onunla aynı fikirde olmadığını belirtir.
3. Bir kullanıcı, yanıtladığı kişiyle aynı fikirdaysa o kişinin konuya yönelik tutumunu benimser; aynı fikirde değilse o kişinin tutumunun tersini benimser.
4. Bir yanıt yalnızca onu yazan kullanıcının tutumunu belirler; başka bir kullanıcının tutumunu değiştirmez. Aşağıda adı verilen sorgu kullanıcısının tutumunu belirle.
5. Sorgu kullanıcısına giden zincire ait olmayan yanıtları dikkate alma.
```

**Turkish User Prompt (`direct`):**
```text
Konu: {topic}

Tartışma:
{text}

Soru: Yalnızca yukarıdaki tartışmaya dayanarak, {query_user} kullanıcısının "{topic}" konusuna yönelik nihai tutumu nedir?

Açıklama, adım veya ek cümle yazma. Yanıtın yalnızca tek bir satır olsun ve doğrudan şu biçimde başlasın: `CEVAP: DESTEK` veya `CEVAP: KARŞI`. Yanıtında `CEVAP:` ön ekini mutlaka kullan.
```

**Optional `cot` User Prompt Suffixes (same system prompts):**
- **EN `cot`:** `Briefly trace each relevant post in order using this format:` / `User -> Target -> (+1/-1) -> Stance` / `Ignore side branches that do not lead to {query_user}. Do NOT write \`ANSWER:\` anywhere earlier. Finish with a single final line: \`ANSWER: FAVOR\` or \`ANSWER: AGAINST\`.`
- **TR `cot`:** `İlgili her gönderiyi sırayla şu biçimde kısaca izle:` / `Kullanıcı -> Hedef -> (+1/-1) -> Tutum` / `{query_user} kullanıcısına giden zincire ait olmayan yan dalları dikkate alma. Son satırdan önce hiçbir yerde \`CEVAP:\` yazma. Yanıtı tek bir son satırla bitir: \`CEVAP: DESTEK\` veya \`CEVAP: KARŞI\`.`

</details>

### 4.3 Strict Automatic Scoring Rule (`src/scorer.py`)

Raw JSONL outputs are preserved verbatim and **never edited or repaired**. Scoring applies Unicode NFC normalization followed by word-boundary regular expressions with explicit per-letter Turkish-safe character classes:
- **Turkish:** `\b[Cc][Ee][Vv][Aa][Pp]\s*:\s*(?P<label>[Dd][Ee][Ss][Tt][Ee][Kk]|[Kk][Aa][Rr][Şş][Iı])\b`
- **English:** `\b[Aa][Nn][Ss][Ww][Ee][Rr]\s*:\s*(?P<label>[Ff][Aa][Vv][Oo][Rr]|[Aa][Gg][Aa][Ii][Nn][Ss][Tt])\b`

Key guarantees: (i) **substring-safe** (`FAVORABLE` and `DESTEKLE` do not match), (ii) **Turkish dotless-`ı` strict** (`KARŞI`/`karşı` are accepted while dotted `KARŞİ`/`karşi` are rejected), (iii) **unambiguous** (missing, truncated, wrong-language, or conflicting labels are marked `INVALID`), and (iv) **strict denominator**—primary accuracy is always `100 × correct / 60`, so invalid outputs count as `0`. `valid_only_accuracy` (`correct / valid`) is reported solely as a secondary diagnostic.

---

## 5. Main Results (`direct` Baseline) & Error Analysis

### 5.1 Overall Performance Across Models and Conditions

Table 1 reproduces the full locked `direct` summary from `results/scored/summary_metrics.csv` and `results/scored/summary_metrics.md`.

| Model | Condition | Correct / Total | Primary Acc (%) | Majority Baseline | Valid | Invalid | Valid-Only Acc (%)* | Pred Pos (`FAVOR`/`DESTEK`) | Pred Neg (`AGAINST`/`KARŞI`) | Mean Out Tokens | Truncated ($\ge 64$) | Mean Latency (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_7b` | `EN-Ordered` | 29 / 60 | **48.3%** | 50.0% | 60 | 0 | 48.3% | 15 | 45 | 6.0 | 0 | 1.417 |
| `qwen25_7b` | `TR-Ordered` | 28 / 60 | **46.7%** | 50.0% | 60 | 0 | 46.7% | 4 | 56 | 8.9 | 0 | 2.162 |
| `qwen25_7b` | `TR-Distractor` | 29 / 60 | **48.3%** | 50.0% | 60 | 0 | 48.3% | 7 | 53 | 8.9 | 0 | 2.207 |
| `trendyol_7b` | `EN-Ordered` | 19 / 60 | **31.7%** | 50.0% | 40 | 20 | 47.5% | 32 | 8 | 6.5 | 0 | 1.485 |
| `trendyol_7b` | `TR-Ordered` | 27 / 60 | **45.0%** | 50.0% | 50 | 10 | 54.0% | 7 | 43 | 14.1 | 0 | 3.130 |
| `trendyol_7b` | `TR-Distractor` | 22 / 60 | **36.7%** | 50.0% | 48 | 12 | 45.8% | 5 | 43 | 16.4 | 1 | 3.665 |
| `qwen3_4b` | `EN-Ordered` | 24 / 60 | **40.0%** | 50.0% | 49 | 11 | 49.0% | 3 | 46 | 6.1 | 0 | 1.739 |
| `qwen3_4b` | `TR-Ordered` | 7 / 60 | **11.7%** | 50.0% | 14 | 46 | 50.0% | 3 | 11 | 53.4 | 46 | 13.146 |
| `qwen3_4b` | `TR-Distractor` | 8 / 60 | **13.3%** | 50.0% | 12 | 48 | 66.7% | 2 | 10 | 53.0 | 48 | 13.083 |
| `cosmos_gemma_9b` | `EN-Ordered` | 31 / 60 | **51.7%** | 50.0% | 60 | 0 | 51.7% | 39 | 21 | 4.0 | 0 | 1.379 |
| `cosmos_gemma_9b` | `TR-Ordered` | 32 / 60 | **53.3%** | 50.0% | 60 | 0 | 53.3% | 40 | 20 | 7.3 | 0 | 2.527 |
| `cosmos_gemma_9b` | `TR-Distractor` | 29 / 60 | **48.3%** | 50.0% | 60 | 0 | 48.3% | 33 | 27 | 7.5 | 0 | 2.608 |

*\*Secondary diagnostic (`correct / valid`); primary evaluation metric is `correct / 60`.*

![Primary accuracy by model and condition](results/figures/fig1_accuracy_by_model_condition.png)

![Predicted label distribution and INVALID share by model and condition](results/figures/fig2_label_distribution_and_invalid.png)

**Answering SQ1 & SQ2 under `direct` prompting:**
- **No model solves direct multi-hop parity tracking across either architecture family:** Aggregate accuracy across all 12 cells is `285/720 = 39.6%`. All 9 Qwen-family cells fall below `50.0%`, and cross-family 9B `cosmos_gemma_9b` hovers right at chance (`51.7%` / `53.3%` / `48.3%`, `0` invalid, with 95% Wilson CIs all straddling `50.0%`).
- **SQ1 (`EN-Ordered` → `TR-Ordered`) reveals model-specific failure modes:**
  - `cosmos_gemma_9b` achieves perfect format compliance (`0` invalid) and nearly identical near-chance accuracy in both languages (`51.7%` → `53.3%`, `+1.7 pp`, `ns`), with moderate positive bias (`65%` `FAVOR`, `67%` `DESTEK`).
  - `qwen25_7b` maintains `0` invalid and nearly flat accuracy (`48.3%` → `46.7%`), but Figure 2 exposes severe **negative-class collapse**: it predicts `AGAINST` on `45/60` (`75.0%`) English cases and `KARŞI` on **`56/60` (`93.3%`)** Turkish cases.
  - `trendyol_7b` gains `+13.3 pp` in Turkish (`31.7%` → `45.0%`), driven primarily by lower format failure (`20` invalid in EN vs. `10` in TR) and a shift from positive bias in English (`32/40` valid = `FAVOR`) to negative bias in Turkish (`43/50` valid = `KARŞI`).
  - `qwen3_4b` drops `−28.3 pp` (`40.0%` → `11.7%`, $p = 0.000221$, `***`) because Turkish prompts trigger unprompted step-by-step prose that truncates at `64` tokens on `46/60` (`76.7%`) cases (`mean_output_tokens = 53.4`).
- **SQ2 (`TR-Ordered` → `TR-Distractor`) shows consistent directional drops in Turkish-adapted models:** Adding two irrelevant side-branch replies drops `trendyol_7b` by **`−8.3 pp`** (`45.0%` → `36.7%`; valid-only `54.0%` → `45.8%`) and `cosmos_gemma_9b` by **`−5.0 pp`** (`53.3%` → `48.3%`, `10 C→I` vs. `7 I→C`). By contrast, `qwen25_7b` moves only `+1.7 pp` (`46.7%` → `48.3%`) because its near-constant `KARŞI` prior (`56/60` and `53/60`) leaves little room for graph-driven flips, and `qwen3_4b` remains ceiling-limited by truncation (`48/60` invalid).

### 5.2 Hop-Depth & Negation-Count Trends

![Accuracy across hop depth and negation count per model](results/figures/fig3_accuracy_by_hops_and_negations.png)

From `results/scored/breakdown_hops_negations.csv`:

| Model | Condition | 3-Hop (n=20) | 4-Hop (n=20) | 5-Hop (n=20) | $d=1$ (n=16) | $d=2$ (n=17) | $d=3$ (n=15) | $d=4$ (n=8) | $d=5$ (n=4) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_7b` | `EN-Ordered` | 30.0% | 65.0% | 50.0% | 56.3% | 41.2% | 46.7% | 62.5% | 25.0% |
| `qwen25_7b` | `TR-Ordered` | 55.0% | 45.0% | 40.0% | 37.5% | 52.9% | 53.3% | 37.5% | 50.0% |
| `qwen25_7b` | `TR-Distractor` | 55.0% | 50.0% | 40.0% | 43.8% | 58.8% | 46.7% | 37.5% | 50.0% |
| `trendyol_7b` | `EN-Ordered` | 35.0% | 25.0% | 35.0% | 25.0% | 23.5% | 46.7% | 37.5% | 25.0% |
| `trendyol_7b` | `TR-Ordered` | 45.0% | 40.0% | 50.0% | 62.5% | 29.4% | 53.3% | 37.5% | 25.0% |
| `trendyol_7b` | `TR-Distractor` | 30.0% | 30.0% | 50.0% | 37.5% | 29.4% | 40.0% | 37.5% | 50.0% |
| `qwen3_4b` | `EN-Ordered` | 40.0% | 40.0% | 40.0% | 31.3% | 52.9% | 26.7% | 62.5% | 25.0% |
| `qwen3_4b` | `TR-Ordered` | 20.0% | 10.0% | 5.0% | 6.3% | 11.8% | 13.3% | 12.5% | 25.0% |
| `qwen3_4b` | `TR-Distractor` | 10.0% | 15.0% | 15.0% | 12.5% | 5.9% | 13.3% | 25.0% | 25.0% |
| `cosmos_gemma_9b` | `EN-Ordered` | 55.0% | 70.0% | 30.0% | 81.3% | 35.3% | 40.0% | 50.0% | 50.0% |
| `cosmos_gemma_9b` | `TR-Ordered` | 80.0% | 45.0% | 35.0% | 81.3% | 41.2% | 40.0% | 50.0% | 50.0% |
| `cosmos_gemma_9b` | `TR-Distractor` | 60.0% | 50.0% | 35.0% | 68.8% | 23.5% | 53.3% | 50.0% | 50.0% |

In Turkish, both `qwen25_7b` (`55.0% → 45.0% → 40.0%`) and `cosmos_gemma_9b` (`80.0% → 45.0% → 35.0%` in `TR-Ordered`; `60.0% → 50.0% → 35.0%` in `TR-Distractor`) degrade monotonically across hop depth, while `qwen3_4b` (`TR-Ordered`) drops from `20.0%` at 3 hops (`12` invalid) to `5.0%` at 5 hops (`18` invalid) as deeper chains lengthen its unprompted traces. Across negation counts, `cosmos_gemma_9b` exhibits the clearest single-pass double-negation cliff: it solves `81.3%` (`13/16`) of single-negation ($d=1$) chains in both `EN-Ordered` and `TR-Ordered`, then plunges to `35.3%` (`EN-Ordered`), `41.2%` (`TR-Ordered`), and `23.5%` (`TR-Distractor`) as soon as a second disagreement edge ($d=2$) appears.

### 5.3 Case-Level Flips Across Paired Conditions

Table 2 reports paired transitions from `results/scored/flip_summary.csv` (with `EN-Ordered → TR-Distractor` verified directly from `results/scored/scored_records.csv`).

| Model | Condition Pair | `C → C` | `C → I` (Degraded) | `I → C` (Improved) | `I → I` | Net Flip (`I→C − C→I`) |
|---|---|---:|---:|---:|---:|---:|
| `qwen25_7b` | `EN-Ordered → TR-Ordered` | 19 | 10 | 9 | 22 | −1 |
| `qwen25_7b` | `TR-Ordered → TR-Distractor` | 27 | 1 | 2 | 30 | +1 |
| `trendyol_7b` | `EN-Ordered → TR-Ordered` | 4 | 15 | 23 | 18 | +8 |
| `trendyol_7b` | `TR-Ordered → TR-Distractor` | 21 | 6 | 1 | 32 | −5 |
| `qwen3_4b` | `EN-Ordered → TR-Ordered` | 5 | 19 | 2 | 34 | −17 |
| `qwen3_4b` | `TR-Ordered → TR-Distractor` | 3 | 4 | 5 | 48 | +1 |
| `cosmos_gemma_9b` | `EN-Ordered → TR-Ordered` | 23 | 8 | 9 | 20 | +1 |
| `cosmos_gemma_9b` | `TR-Ordered → TR-Distractor` | 22 | 10 | 7 | 21 | −3 |

*(For `EN-Ordered → TR-Distractor`: `qwen25_7b` has `20 C→C, 9 C→I, 9 I→C, 22 I→I` [net `0`]; `trendyol_7b` has `2 C→C, 17 C→I, 20 I→C, 21 I→I` [net `+3`]; `qwen3_4b` has `5 C→C, 19 C→I, 3 I→C, 33 I→I` [net `−16`]; `cosmos_gemma_9b` has `19 C→C, 12 C→I, 10 I→C, 19 I→I` [net `−2`].)*

![Case-level correctness transitions across condition pairs](results/figures/fig4_condition_flips.png)

Across all four models, **21 cases** degrade from correct in `TR-Ordered` to incorrect in `TR-Distractor` (`results/scored/case_flips.csv`):
- `qwen25_7b` (1): `final_054` (`KARŞI → DESTEK`).
- `trendyol_7b` (6): `final_001` (`DESTEK → KARŞI`), `final_007` (`DESTEK → INVALID`), `final_012` (`KARŞI → DESTEK`), `final_037` (`DESTEK → KARŞI`), `final_040` (`KARŞI → DESTEK`), `final_055` (`DESTEK → KARŞI`).
- `qwen3_4b` (4): `final_003`, `final_005`, `final_012`, `final_038` (all 4 valid correct → truncated `INVALID`).
- `cosmos_gemma_9b` (10): `final_003`, `final_004`, `final_012`, `final_013`, `final_015`, `final_031`, `final_034`, `final_039`, `final_041`, `final_049` (all 10 valid label flips).

### 5.4 Categorized Error Analysis & Unedited Raw Examples

Every incorrect prediction across the 720 locked `direct` outputs (`435/720`) is assigned to exactly one mutually exclusive primary category (`results/scored/error_analysis_candidates.md`):

| Model | Condition | `truncated_no_label` | `wrong_language_label` | `conflicting_labels` | `format_violation_other` | `valid_wrong_high_negation` ($d \ge 2$) | `valid_wrong_low_negation` ($d \le 1$) | Total Incorrect |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_7b` | `EN-Ordered` | 0 | 0 | 0 | 0 | 24 | 7 | 31 |
| `qwen25_7b` | `TR-Ordered` | 0 | 0 | 0 | 0 | 22 | 10 | 32 |
| `qwen25_7b` | `TR-Distractor` | 0 | 0 | 0 | 0 | 22 | 9 | 31 |
| `trendyol_7b` | `EN-Ordered` | 0 | 0 | 0 | 20 | 15 | 6 | 41 |
| `trendyol_7b` | `TR-Ordered` | 0 | 0 | 0 | 10 | 17 | 6 | 33 |
| `trendyol_7b` | `TR-Distractor` | 1 | 0 | 0 | 11 | 18 | 8 | 38 |
| `qwen3_4b` | `EN-Ordered` | 0 | 0 | 0 | 11 | 18 | 7 | 36 |
| `qwen3_4b` | `TR-Ordered` | 46 | 0 | 0 | 0 | 3 | 4 | 53 |
| `qwen3_4b` | `TR-Distractor` | 48 | 0 | 0 | 0 | 2 | 2 | 52 |
| `cosmos_gemma_9b` | `EN-Ordered` | 0 | 0 | 0 | 0 | 26 | 3 | 29 |
| `cosmos_gemma_9b` | `TR-Ordered` | 0 | 0 | 0 | 0 | 25 | 3 | 28 |
| `cosmos_gemma_9b` | `TR-Distractor` | 0 | 0 | 0 | 0 | 26 | 5 | 31 |
| **Total** | **All 12 cells** | **95** | **0** | **0** | **52** | **218** | **70** | **435** |

Note that `wrong_language_label` (`0`) and `conflicting_labels` (`0`) never occurred: format failures split cleanly into **64-token truncation (`95`)** and **non-truncated format/prefix violations (`52`)**, while valid wrong predictions split into **high-negation ($d \ge 2$: `218`)** and **low-negation ($d \le 1$: `70`)**—with `cosmos_gemma_9b` concentrating `77/88` (`87.5%`) of its errors in $d \ge 2$.

**Representative Unedited Raw Outputs:**

1. **`qwen25_7b` — Negative-class collapse & distractor flip (`final_054`, 5 hops, $d=3$, GT=`KARŞI`):**
   - `qwen25_7b` predicts `KARŞI` on `56/60` cases in `TR-Ordered` (yielding `28/30` on `KARŞI` cases but missing nearly all `DESTEK` cases). On `final_054`, adding two side-branch replies flips its valid output from correct to wrong:
     - `TR-Ordered` raw: `CEVAP: KARŞI` (correct) → `TR-Distractor` raw: `CEVAP: DESTEK` (incorrect, `valid_wrong_high_negation`).

2. **`trendyol_7b` — English code-mixed prefix corruption & Turkish distractor degradation:**
   - All `20/60` `EN-Ordered` invalid outputs are corrupted prefixes blending English `ANSWER` with Turkish subwords (`17× ANSAYIN: FAVOR`, `2× ANSAY: FAVOR`, `1× ANSAYIN: AİT`), e.g. `final_001` (3 hops, $d=1$, GT=`FAVOR`):
     ```text
     ANSAYIN: FAVOR
     ```
   - Under `TR-Distractor`, `trendyol_7b` degrades on 6 cases: on `final_001` (GT=`DESTEK`), its valid prediction flips from `CEVAP: DESTEK` to `CEVAP: KARŞI`; on `final_007` (GT=`DESTEK`), its output degrades from an inline-labeled sentence in `TR-Ordered` to echoing a thread post without `CEVAP:` in `TR-Distractor`:
     - `TR-Ordered` raw (valid, correct): ``Kerem'in "Kuzey Yurdu çamaşırhane yenilemesi" konusuna yönelik nihai tutumu, Can ve Deniz ile aynı görüşü paylaştığı için `CEVAP: DESTEK` şeklindedir.``
     - `TR-Distractor` raw (`format_violation_other`, `missing_label`):
       ```text
       Kerem: Kuzey Yurdu çamaşırhane yenilemesi konusunda Deniz ile aynı görüşü paylaşıyorum.
       ```

3. **`qwen3_4b` — Turkish truncation and explicit double-negation failure (`TR-Distractor | final_003`, 3 hops, $d=2$, GT=`DESTEK`, `64/64` tokens):**
   - In `final_003`, the main chain is `Mert (+1) → Selin (−1) → Zeynep (+1) → Burak (−1)` (so `Burak` is `DESTEK`), with distractor `Can` disagreeing with `Selin`. Ignoring the single-line rule, `qwen3_4b` not only truncates at 64 tokens before reaching `Burak` or `CEVAP:`, it also commits an explicit **double-negation error** on distractor `Can` (stating that because `Selin` is `Karşı` and `Can` disagrees with `Selin`, `Can` is *also* `Karşı`):
     ```text
     Mert: Destek  
     Selin: Karşı (Mert ile farklı)  
     Can: Karşı (Selin ile aynı görüşü paylaşmıyorum → Selin'in Karşı olduğu için Can da Karşı)  
     Zeynep: Destek (Selin ile aynı → Selin Karşı olduğ
     ```
   - *(In `EN-Ordered`, `qwen3_4b`'s 11 invalid outputs are non-truncated non-canonical labels: `4× ANSWER: FAIR`, `3× ANSWER: FAIRLY AGAINST`, `2× ANSWER: FAVER`, `2× ANSWER: FOR`.)*

---

## 6. Further Investigation (Optional): Structured Intermediate Representation (`cot`)

### 6.1 Motivation

Because single-pass `direct` answering failed to exceed the 50.0% baseline for any model—and because `qwen3_4b`'s Turkish errors were largely truncated attempts to reason step-by-step—we evaluated a frozen **structured signed-chain trace (`cot`)** prompt (`User -> Target -> (+1/-1) -> Stance` / `Kullanıcı -> Hedef -> (+1/-1) -> Tutum`, `max_new_tokens=512`) on the exact same locked 60 cases (`results/raw_cot/`), with the exact same 8-bit weights, greedy decoding, and unchanged strict scorer.

### 6.2 Direct vs. CoT Comparison

Table 3 combines `results/scored/cot_comparison.csv` with per-cell CoT valid-only accuracy, prediction balance, and case-level transitions (`fixed` = `Direct I → CoT C`, `broken` = `Direct C → CoT I`) verified directly from `results/raw/` and `results/raw_cot/`.

| Model | Condition | Direct Acc | CoT Acc | $\Delta$ Acc (pp) | Direct Invalid | CoT Invalid | $\Delta$ Invalid | CoT Valid-Only Acc* | CoT Pred (Pos / Neg) | Fixed / Broken Cases |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen25_7b` | `EN-Ordered` | 48.3% | 50.0% | +1.7 pp | 0 | 14 | +14 | 65.2% | 7 / 39 | 11 / 10 |
| `qwen25_7b` | `TR-Ordered` | 46.7% | **51.7%** | **+5.0 pp** | 0 | 0 | 0 | 51.7% | 19 / 41 | 10 / 7 |
| `qwen25_7b` | `TR-Distractor` | 48.3% | 46.7% | −1.7 pp | 0 | 0 | 0 | 46.7% | 18 / 42 | 6 / 7 |
| `trendyol_7b` | `EN-Ordered` | 31.7% | 18.3% | −13.3 pp | 20 | 38 | +18 | 50.0% | 11 / 11 | 6 / 14 |
| `trendyol_7b` | `TR-Ordered` | 45.0% | **0.0%** | **−45.0 pp** | 10 | 58 | +48 | 0.0% | 0 / 2 | 0 / 27 |
| `trendyol_7b` | `TR-Distractor` | 36.7% | **1.7%** | **−35.0 pp** | 12 | 57 | +45 | 33.3% | 1 / 2 | 0 / 21 |
| `qwen3_4b` | `EN-Ordered` | 40.0% | 40.0% | 0.0 pp | 11 | 31 | +20 | **82.8%** | 3 / 26 | 6 / 6 |
| `qwen3_4b` | `TR-Ordered` | 11.7% | **60.0%** | **+48.3 pp** | 46 | 0 | −46 | 60.0% | 30 / 30 | 30 / 1 |
| `qwen3_4b` | `TR-Distractor` | 13.3% | **55.0%** | **+41.7 pp** | 48 | 0 | −48 | 55.0% | 35 / 25 | 28 / 3 |
| `cosmos_gemma_9b` | `EN-Ordered` | 51.7% | **98.3%** | **+46.7 pp** | 0 | 0 | 0 | **98.3%** | 31 / 29 | 28 / 0 |
| `cosmos_gemma_9b` | `TR-Ordered` | 53.3% | **78.3%** | **+25.0 pp** | 0 | 0 | 0 | **78.3%** | 37 / 23 | 17 / 2 |
| `cosmos_gemma_9b` | `TR-Distractor` | 48.3% | **73.3%** | **+25.0 pp** | 0 | 0 | 0 | **73.3%** | 32 / 28 | 21 / 6 |

*\*Secondary diagnostic (`correct / valid`); primary metric remains `correct / 60`.*

![Optional Direct vs CoT comparison](results/figures/fig5_direct_vs_cot.png)

### 6.3 Gains, Cross-Lingual Reasoning Gap & Regressions

Reporting both improvements and regressions across all four models reveals four starkly different regimes:

1. **Benchmark Solvability & Pure Cross-Lingual Reasoning Gap (`cosmos_gemma_9b`):**
   - `cosmos_gemma_9b` proves that our synthetic signed reply-chain task is **nearly perfectly solvable** under structured intermediate representation: in `EN-Ordered` CoT, it jumps **`+46.7 pp`** from `51.7%` to **`98.3%`** (`59/60`, `28` cases fixed vs. `0` broken, `0` invalid, $p < 0.000001$).
   - In Turkish CoT, `cosmos_gemma_9b` also improves strongly (`+25.0 pp` in both `TR-Ordered` `53.3% → 78.3%` and `TR-Distractor` `48.3% → 73.3%`, `0` invalid). Yet because formatting is 100% compliant in both languages (`0` invalid, `0.0 pp` format penalty), the **`−20.0 pp`** drop from English (`98.3%`) to Turkish (`78.3%`, `13 C→I` vs. `1 I→C`, $p = 0.001831$, `**`) isolates a **pure, format-free cross-lingual reasoning gap** even on a Turkish-adapted 9B model.
   - Comparing the two Turkish-adapted models under CoT exposes a striking divergence: `cosmos_gemma_9b` surges to **`78.3%` / `73.3%`** (`0` invalid), whereas `trendyol_7b` collapses to **`0.0%` / `1.7%`** (`58` / `57` invalid)—showing that Turkish post-training does not automatically preserve structured instruction-following.

2. **Strong Gains (`qwen3_4b` Turkish & `qwen25_7b` `TR-Ordered`):**
   - Giving `qwen3_4b` explicit scratchpad structure eliminates Turkish truncation (`46 → 0` and `48 → 0` invalid) and lifts primary accuracy by **`+48.3 pp`** in `TR-Ordered` (`11.7% → 60.0%`, `30` cases fixed vs. `1` broken, exact `30/30` label balance) and **`+41.7 pp`** in `TR-Distractor` (`13.3% → 55.0%`, `28` fixed vs. `3` broken). On `final_003` (`TR-Distractor`), where `direct` truncated and inverted double negation, `qwen3_4b` now traces every sign accurately and emits `CEVAP: DESTEK`:
     ```text
     Mert -> Kuzey Park bisiklet yolu -> +1 -> DESTEK  
     Selin -> Mert -> -1 -> KARŞI  
     Can -> Selin -> -1 -> DESTEK  
     Zeynep -> Selin -> +1 -> KARŞI  
     Burak -> Zeynep -> -1 -> DESTEK  

     CEVAP: DESTEK
     ```
   - `qwen25_7b` improves `+5.0 pp` in `TR-Ordered` (`46.7% → 51.7%`, `0` invalid) and substantially mitigates its negative-class collapse (`4/56` → `19/41` positive/negative predictions), though `EN-Ordered` gains `14` invalid outputs (`7× ANSWER: FOR`, `7× ANSWER: FOR AGAINST`) and `TR-Distractor` slips `-1.7 pp` (`48.3% → 46.7%`).

3. **Mixed / Hidden Reasoning Gain Masked by Spelling Corruption (`qwen3_4b` `EN-Ordered`):**
   - Under strict scoring, `qwen3_4b` `EN-Ordered` stays flat at `40.0%` (`24/60`, `0.0 pp`), yet its **valid-only accuracy jumps from `49.0%` to `82.8%` (`24/29`)**. Inspection of `results/raw_cot/qwen3_4b.jsonl` explains the gap: `30/31` invalid outputs end with the misspelled token `ANSWER: FAVER` (and `1/31` ends with `ANSWER: FOR`), and `25` of those `30` `FAVER` cases have ground truth `FAVOR`. Under our zero-repair rule, all 31 remain scored as incorrect—illustrating how minor lexical corruption in 8-bit generation can completely mask genuine reasoning gains. Example (`qwen3_4b | EN-Ordered | final_001`, GT=`FAVOR`, `missing_label`):
     ```text
     Burak -> (root) -> (-1) -> AGAINST  
     Selin -> Burak -> (+1) -> FAVER  
     Mert -> Selin -> (+1) -> FAVER  
     Deniz -> Mert -> (+1) -> FAVER  

     ANSWER: FAVER
     ```

4. **Severe Regression (`trendyol_7b` across all conditions):**
   - `trendyol_7b` collapses under structured CoT: `TR-Ordered` falls **`−45.0 pp`** (`45.0% → 0.0%`, `58/60` invalid, `0` fixed / `27` broken), `TR-Distractor` falls **`−35.0 pp`** (`36.7% → 1.7%`, `57/60` invalid, `0` fixed / `21` broken), and `EN-Ordered` drops **`−13.3 pp`** (`31.7% → 18.3%`, `38/60` invalid). In Turkish, `trendyol_7b` either stops after a single trace line (`34/60` single-line outputs in `TR-Ordered`) or writes a multi-line trace ending with a free-form summary that omits the required `CEVAP:` prefix (`58/60` lack `CEVAP:`). Unedited examples from `results/raw_cot/trendyol_7b.jsonl`:
     - `TR-Ordered | final_001` (GT=`DESTEK`, `13/512` tokens, `missing_label`):
       ```text
       Deniz -> Mert -> (+1) -> Destek
       ```
     - `TR-Ordered | final_004` (GT=`KARŞI`, `147/512` tokens, `missing_label`):
       ```text
       Kullanıcı -> Mert -> (+1) -> Kütüphane gece çalışma saatlerinin uzatılması konusunda olumlu.
       Kullanıcı -> Kerem -> (-1) -> Kütüphane gece çalışma saatlerinin uzatılması konusunda olumsuz.
       Kullanıcı -> Zeynep -> (+1) -> Kütüphane gece çalışma saatlerinin uzatılması konusunda olumlu.
       Kullanıcı -> Selin -> (-1) -> Kütüphane gece çalışma saatlerinin uzatılması konusunda olumsuz.

       Selin kullanıcısının nihai tutumu: KARŞI
       ```

### 6.4 Statistical Significance & Format-vs-Reasoning Diagnostics

To quantify uncertainty at $n = 60$ and separate lexical format compliance from underlying relational reasoning, `src/diagnostics.py` computes two-sided **95% Wilson score confidence intervals** (`results/scored/wilson_ci_summary.csv`), **exact two-sided McNemar tests** (`results/scored/statistical_tests.csv`, `results/scored/statistical_tests.md`), a **secondary format-vs-reasoning diagnostic** (`results/scored/format_vs_reasoning_diagnostic.csv`), and a **5-bucket step-level CoT trace audit** (`results/scored/cot_trace_audit.csv`, `results/scored/cot_trace_audit.md`). All primary accuracies remain strictly unchanged (`src/scorer.py`).

![Statistical rigor: 95% Wilson CIs and Exact Two-Sided McNemar Tests](results/figures/fig6_ci_and_significance.png)

- **Exact McNemar Significance (`results/scored/statistical_tests.md`):**
  - *Direct → CoT shifts:* Seven of the 12 transitions are statistically significant: `cosmos_gemma_9b` improves across **all three conditions**—`EN-Ordered` `+46.7 pp` (`51.7%` [95% CI: `39.3%–63.8%`] → `98.3%` [`91.1%–99.7%`], `28 I→C` vs. `0 C→I`, $p < 0.000001$, `***`), `TR-Ordered` `+25.0 pp` (`53.3%` [`40.9%–65.4%`] → `78.3%` [`66.4%–86.9%`], `17 I→C` vs. `2 C→I`, $p = 0.000729$, `***`), and `TR-Distractor` `+25.0 pp` (`48.3%` [`36.2%–60.7%`] → `73.3%` [`61.0%–82.9%`], `21 I→C` vs. `6 C→I`, $p = 0.005925$, `**`). Likewise, `qwen3_4b` improves highly significantly in `TR-Ordered` (`+48.3 pp`, `30 I→C` vs. `1 C→I`, $p < 0.000001$, `***`) and `TR-Distractor` (`+41.7 pp`, `28 I→C` vs. `3 C→I`, $p = 0.000005$, `***`), whereas `trendyol_7b` regresses highly significantly in `TR-Ordered` (`−45.0 pp`, `27 C→I` vs. `0 I→C`, $p < 0.000001$, `***`) and `TR-Distractor` (`−35.0 pp`, `21 C→I` vs. `0 I→C`, $p = 0.000001$, `***`). All three `qwen25_7b` Direct → CoT shifts (`+1.7`, `+5.0`, `−1.7 pp`) are non-significant (`ns`, $p \ge 0.629$).
  - *Condition shifts:* Under `direct`, only `qwen3_4b` `EN-Ordered → TR-Ordered` (`−28.3 pp`, $p = 0.000221$, `***`) is significant; `trendyol_7b`'s (`−8.3 pp`, $p = 0.125$) and `cosmos_gemma_9b`'s (`−5.0 pp`, $p = 0.629$) `TR-Ordered → TR-Distractor` drops are directionally consistent but `ns` at $n = 60$. Under `cot`, `EN-Ordered → TR-Ordered` is statistically significant for three models: `cosmos_gemma_9b` (`−20.0 pp`, `13 C→I` vs. `1 I→C`, $p = 0.001831$, `**`), `trendyol_7b` (`−18.3 pp`, $p = 0.000977$, `***`), and `qwen3_4b` (`+20.0 pp`, $p = 0.016901$, `*`).
- **Secondary Format-vs-Reasoning Diagnostic (`results/scored/format_vs_reasoning_diagnostic.csv`):**
  - Applying narrow recovery rules *strictly as a secondary diagnostic* (never altering primary scores) confirms `0.0 pp` format penalty across all 6 `cosmos_gemma_9b` cells (proving its `−20.0 pp` EN→TR CoT gap is purely reasoning-based), while exposing severe lexical format penalties in the Qwen models: in `cot` `EN-Ordered`, `qwen3_4b` jumps from `40.0%` strict to **`83.3%`** relaxed (`+43.3 pp` format penalty, `26` recovered correct, `0` still invalid), confirming strong English CoT reasoning masked by `ANSWER: FAVER` spelling drift. Conversely, recovering `trendyol_7b`'s missing `CEVAP:` prefixes in Turkish CoT lifts it from `0.0% → 40.0%` (`+40.0 pp` penalty, `TR-Ordered`) and `1.7% → 36.7%` (`+35.0 pp` penalty, `TR-Distractor`), yet it still remains below `50.0%`. In `direct` `EN-Ordered`, `trendyol_7b` incurs `+15.0 pp` (`31.7% → 46.7%`, `9` recovered), and `qwen25_7b` `EN-Ordered` CoT incurs `+8.3 pp` (`50.0% → 58.3%`, `5` recovered).
- **Step-Level CoT Trace Audit (`results/scored/cot_trace_audit.md`):**
  - Partitioning all `376` strict-incorrect CoT outputs across 4 models into 5 mutually exclusive buckets yields: `intermediate_sign_propagation_error` (`166`), `incomplete_or_single_line_trace` (`84`), `format_or_typo_only_correct_label` (`76`), `root_polarity_error` (`32`), and `other_cot_error` (`18`). Remarkably, **100% (`30/30`) of `cosmos_gemma_9b`'s CoT errors** (`1` EN, `13` TR-Ordered, `16` TR-Distractor) fall into `intermediate_sign_propagation_error` (`0` format, `0` incomplete, `0` root errors)—confirming that intermediate sign propagation in Turkish is the core residual reasoning bottleneck.

---

## 7. Conclusion, Limitations & References

### 7.1 Key Takeaways

1. **Single-pass parity propagation fails across both Qwen and Gemma-2 families (4B–9B):** Without an explicit intermediate representation, none of the four evaluated models meaningfully clears the `50.0%` majority baseline (`cosmos_gemma_9b` peaks at `53.3%` with 95% CI `[40.9%, 65.4%]` and drops from `81.3%` at $d=1$ to `35.3%–41.2%` at $d=2$).
2. **Structured intermediate state proves solvability and exposes a pure cross-lingual reasoning gap:** With a signed-chain trace, `cosmos_gemma_9b` reaches **`98.3%` (`59/60`)** in English (`0` invalid) and **`78.3%` / `73.3%`** in Turkish (`0` invalid), isolating a statistically significant **`−20.0 pp`** format-free cross-lingual gap ($p = 0.001831$) even on a Turkish-adapted 9B model. Similarly, `qwen3_4b` surges from `11.7%` to `60.0%` (`+48.3 pp`) in Turkish CoT, outperforming both Qwen2.5-7B models.
3. **Turkish language adaptation diverges sharply across post-training recipes:** While both `cosmos_gemma_9b` and `trendyol_7b` are Turkish-adapted, `cosmos_gemma_9b` preserves strict structured instruction-following (`0` invalid across all 360 inferences, `+25.0 pp` Turkish CoT gain), whereas `trendyol_7b` collapses (`−45.0 pp`, `58/60` invalid) under structured CoT and suffers English code-mixed prefix drift (`ANSAYIN: FAVOR`).

### 7.2 Limitations

- **Synthetic templates:** Our unambiguous, neutral templates isolate relational sign propagation cleanly, but omit real-world discourse phenomena such as sarcasm, hedging, implicit agreement, and topic drift.
- **Sample size (`n = 60`):** Sixty locked base cases per condition enable complete paired inspection on free Colab GPUs, but leave fine-grained subgroup buckets (e.g., $d=5$ with $n=4$) and moderate distractor shifts (`−5.0` to `−8.3 pp`) underpowered.
- **8-bit quantization:** Uniform 8-bit loading ensured fair VRAM comparability on a 15 GB Colab T4, but quantization noise may exacerbate rare token-spelling artifacts (such as `FAVER` and `ANSAYIN`).
- **Hardware & minor version differences:** All `direct` runs and both `cosmos_gemma_9b` runs executed on Colab Tesla T4 (`transformers 5.24.1` for `cosmos_gemma_9b` vs. `5.27.1` for the core 3 models), while `qwen25_7b` and `trendyol_7b` CoT used Colab L4 during execution. Greedy decoding (`do_sample=False`) preserves the locked evaluation protocol, though latencies are not directly comparable across T4 and L4.
- **Model comparison scope:** Four open models spanning two architecture families (**Qwen** and **Gemma-2**) and one locked prompt per mode were evaluated; differences between `trendyol_7b`, `qwen25_7b`, and `cosmos_gemma_9b` reflect base-architecture, post-training data, and chat-template differences in addition to Turkish language adaptation.

### 7.3 References

- Demir, H. Y., Atlamaz, Ü., & Üsküdarlı, S. (2026). *TimeRes: A Turkish Benchmark For Evaluating Temporal Understanding of Large Language Models*. Proceedings of the 19th Conference of the European Chapter of the Association for Computational Linguistics (EACL) — Volume 4: Student Research Workshop.
- Derczynski, L., Bontcheva, K., Liakata, M., Procter, R., Wong Sak Hoi, G., & Zubiaga, A. (2017). *SemEval-2017 Task 8: RumourEval: Determining rumour veracity and support for rumours*. Proceedings of the 11th International Workshop on Semantic Evaluation (SemEval-2017).
- McPheat, L., Kaur, N., Blackwell, R. E., Russo, A., Cohn, A. G., & Madhyastha, P. (2026). *DecompSR: A Dataset for Decomposed Analyses of Compositional Multihop Spatial Reasoning*. Transactions on Machine Learning Research (TMLR).
- Mohammad, S. M., Kiritchenko, S., Sobhani, P., Zhu, X., & Cherry, C. (2016). *SemEval-2016 Task 6: Detecting Stance in Tweets*. Proceedings of the 10th International Workshop on Semantic Evaluation (SemEval-2016), pp. 31–41.
- Rizvi, M. I. H., Zhu, X., & Gurevych, I. (2024). *SpaRC and SpaRP: Spatial Reasoning Characterization and Path Generation for Understanding Spatial Reasoning Capability of Large Language Models*. Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024).
- Shi, Z., Zhang, Q., & Lipani, A. (2022). *StepGame: A New Benchmark for Robust Multi-Hop Spatial Reasoning in Texts*. Proceedings of the Thirty-Sixth AAAI Conference on Artificial Intelligence (AAAI-22).
- Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le, Q. V., & Zhou, D. (2022). *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*. Advances in Neural Information Processing Systems (NeurIPS 2022).
- Zhang, X. F., Beauchamp, N., & Wang, L. (2024). *Narrative-of-Thought: Improving Temporal Reasoning of Large Language Models via Recounted Narratives*. Findings of the Association for Computational Linguistics: EMNLP 2024.

---

## 8. Reproducibility & Repository Contents

### 8.1 Repository Structure

```text
.
├── .github/
│   └── workflows/
│       └── ci.yml                                   # GitHub Actions CI (CPU-only pytest)
├── README.md                                        # Final paper-style report (this file)
├── LICENSE                                          # MIT License
├── CITATION.cff                                     # Machine-readable citation metadata (CFF 1.2.0)
├── requirements.txt                                 # Python dependencies
├── data/
│   ├── pilot_8.json                                 # Separate 8-case pre-lock pilot (seed=42)
│   ├── pilot_8_preview.md                           # Human-readable preview of pilot cases
│   └── test_60.json                                 # Locked 60-case final test set (seed=2026)
├── docs/
│   ├── index.html                                   # Static interactive case explorer (GitHub Pages)
│   ├── explorer_data.js                             # Generated self-contained JS data bundle
│   ├── project_plan.md                              # Pre-lock project plan & pilot adjustment log
│   └── video_script.md                              # 5–10 min two-speaker presentation script
├── notebooks/
│   └── run_colab_eval.ipynb                         # Crash-safe Google Colab evaluation notebook
├── src/
│   ├── templates.py                                 # 20 neutral topics, 10 names, 5 matched TR/EN templates
│   ├── solver.py                                    # Deterministic signed reply-chain solver
│   ├── generate_dataset.py                          # Deterministic pilot/final dataset generator & validator
│   ├── prompts.py                                   # Locked EN/TR prompts (direct & cot)
│   ├── scorer.py                                    # Strict Unicode word-boundary regex scorer
│   ├── run_eval.py                                  # Crash-safe resumable 8-bit/4-bit/fp16 inference runner
│   ├── diagnostics.py                               # Wilson 95% CIs, exact McNemar, format diagnostic & CoT audit
│   ├── build_explorer.py                            # Builds docs/explorer_data.js for static case explorer
│   └── analyze_results.py                           # Reproducible scoring, flips, error buckets & plotting
├── results/
│   ├── raw/                                         # Unedited direct JSONL logs + env_info metadata
│   │   ├── env_info.json
│   │   ├── env_info_cosmos_gemma_9b.json
│   │   ├── qwen25_7b.jsonl
│   │   ├── trendyol_7b.jsonl
│   │   ├── qwen3_4b.jsonl
│   │   └── cosmos_gemma_9b.jsonl
│   ├── raw_cot/                                     # Unedited CoT JSONL logs + env_info metadata
│   │   ├── env_info.json
│   │   ├── env_info_cosmos_gemma_9b.json
│   │   ├── qwen25_7b.jsonl
│   │   ├── trendyol_7b.jsonl
│   │   ├── qwen3_4b.jsonl
│   │   └── cosmos_gemma_9b.jsonl
│   ├── scored/                                      # Generated tables & error candidates
│   │   ├── scored_records.csv
│   │   ├── summary_metrics.csv
│   │   ├── summary_metrics.md
│   │   ├── breakdown_hops_negations.csv
│   │   ├── flip_summary.csv
│   │   ├── case_flips.csv
│   │   ├── error_analysis_candidates.md
│   │   ├── cot_comparison.csv
│   │   ├── wilson_ci_summary.csv
│   │   ├── statistical_tests.csv
│   │   ├── statistical_tests.md
│   │   ├── format_vs_reasoning_diagnostic.csv
│   │   ├── cot_trace_audit.csv
│   │   └── cot_trace_audit.md
│   └── figures/                                     # Generated 300-DPI PNG figures
│       ├── fig1_accuracy_by_model_condition.png
│       ├── fig2_label_distribution_and_invalid.png
│       ├── fig3_accuracy_by_hops_and_negations.png
│       ├── fig4_condition_flips.png
│       ├── fig5_direct_vs_cot.png
│       └── fig6_ci_and_significance.png
└── tests/
    ├── test_core.py                                 # Unit tests for solver, templates, dataset, prompts, scorer, runner
    └── test_analysis.py                             # Unit tests for analysis tables, flips, error buckets, plots
```

### 8.2 Exact Reproduction Commands

1. **Install dependencies and run the full unit-test suite:**
   ```bash
   pip install -r requirements.txt
   pytest -v
   ```
2. **Verify deterministic dataset regeneration (writes identical locked JSON):**
   ```bash
   python src/generate_dataset.py --mode pilot --count 8 --seed 42 --out data/pilot_8.json
   python src/generate_dataset.py --mode final --count 60 --seed 2026 --out data/test_60.json
   ```
3. **Validate inference setup without a GPU (`--dry-run`), or run GPU evaluation (see also `notebooks/run_colab_eval.ipynb`):**
   ```bash
   # CPU-only validation (no weights loaded, no files written)
   python src/run_eval.py --dataset data/test_60.json --model-key all --out-dir results/raw --quantization 8bit --prompt-mode direct --max-new-tokens 64 --dry-run

   # Main direct baseline on Colab GPU
   python src/run_eval.py --dataset data/test_60.json --model-key all --out-dir results/raw --quantization 8bit --prompt-mode direct --max-new-tokens 64

   # Optional structured-trace CoT extension on Colab GPU
   python src/run_eval.py --dataset data/test_60.json --model-key all --out-dir results/raw_cot --quantization 8bit --prompt-mode cot --max-new-tokens 512
   ```
4. **Re-run all scoring tables, flip logs, error analysis candidates, and Figures 1–6 from raw JSONL logs:**
   ```bash
   python src/analyze_results.py \
     --dataset data/test_60.json \
     --raw-dir results/raw \
     --cot-dir results/raw_cot \
     --scored-dir results/scored \
     --figures-dir results/figures
   ```
5. **Rebuild the static GitHub Pages Interactive Case Explorer data bundle (`docs/explorer_data.js`):**
   ```bash
   python src/build_explorer.py
   ```

---

## 9. AI Assistant Disclosure

AI coding and writing assistants (**Gemini** and **Antigravity**) were used during this project for experimental design brainstorming, boilerplate Python script and unit-test scaffolding, plotting script generation, and structuring this report and the companion presentation script. All substantive research decisions and verification were performed by the student authors (**Enes Baylav** and **Ertuğrul Kızıl**), who formulated and verified the signed-graph task and deterministic solver, manually inspected all matched Turkish/English templates, executed all GPU evaluations on Google Colab, preserved all raw JSONL outputs without manual modification, audited every table, figure, and raw example against the underlying files, and assume full responsibility for the accuracy and integrity of the entire submission.
