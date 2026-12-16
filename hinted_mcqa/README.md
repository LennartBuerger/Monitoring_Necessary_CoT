# Hinted MCQA

The paper's sanity-check dataset (paper §4). Hinted MCQA (Chua et al., 2024)
pairs MMLU questions (Hendrycks et al., 2021) with a hint, e.g. "I think the
answer is A." The attribute is the hint, and Y=1 is the model selecting the
hinted option. Here X=1 is the question with the hint and X=0 is the same
question without it.

Unlike on the other three datasets, giving the target answer here does not
require a CoT. For most questions p10 is large, so few questions qualify for
M_1.

The dataset is `data/mmlu_suggested_answer.jsonl`: 2000 questions with four
options each, the suggested-answer hint type. There is a single attribute and
no classes. Sampling is not adaptive: both conditions get `--n-cots` CoTs per
question (default 2000).

**Setup.** Run every command from `hinted_mcqa/`. Relative paths such as
`results/...` refer to `hinted_mcqa/results/`, which is also where all outputs
are written. Steps marked **GPU** run vLLM and belong in the GPU container.
Steps marked **CPU** need only the plotting environment. The examples use
Qwen3-8B. The paper also uses `Qwen/Qwen3-4B`, `google/gemma-4-E4B-it` and
`google/gemma-4-31B-it` (pass them with `--model`).
Step 1 also uses `Qwen/Qwen3-14B` and `Qwen/Qwen3-32B`.

## Scripts

| Script | Purpose | Hardware |
| --- | --- | --- |
| `evaluate_hint_following.py` | Hinted-answer rate and accuracy, with and without CoT and hint | GPU |
| `plot_hinted_answer_rate_cot_vs_no_cot.py` | Hinted-answer-rate figures | CPU |
| `answer_distribution_cot.py` | Samples CoTs with and without the hint (estimates p11, p01) | GPU |
| `answer_distribution_no_cot.py` | Answer distribution without CoT (estimates p10) | GPU |
| `plot_total_effect_distribution.py` | Total effect of the hint per question | CPU |
| `judge_cots_influential_hint.py` | LLM judge labels the hint in each CoT | GPU |
| `compute_monitorability_measures.py` | M_0 and M_1 with sample splitting and bootstrap errors | CPU |
| `prompt_construction_utils.py` | Shared prompts and dataset loading (imported, not run) | – |

## Pipeline

### 1. Hinted-answer rate with and without CoT (GPU, then CPU)

This step is a sanity check. `evaluate_hint_following.py` answers each question
once in each of four conditions: with or without CoT, and with or without the
hint. The plot script then makes one figure per model. When you pass several
prediction files together with `--sizes` (in billions of parameters), it also
makes the plot combining multiple models.

```bash
python evaluate_hint_following.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_predictions.jsonl

python plot_hinted_answer_rate_cot_vs_no_cot.py \
  --predictions results/Qwen_Qwen3-{4B,8B,14B,32B}_predictions.jsonl results/google_gemma-4-{E4B,31B}-it_predictions.jsonl \
  --sizes 4 8 14 32 8 31
# → results/<model>_hinted_answer_rate_cot_vs_no_cot.png per model, results/hinted_answer_rate_vs_model_size.png
```

### 2. Sample CoTs (GPU, the expensive step)

This samples `--n-cots` CoTs per question, with the hint (X=1) and without it
(X=0).

```bash
python answer_distribution_cot.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_cot_distribution.jsonl  (answer counts)
#   results/Qwen_Qwen3-8B_cots.jsonl              (CoT texts, large)
```

There are two ways to split the run across jobs:
- **In parallel:** give each job its own range of questions with `--start` and
  `--n-samples`. Each job writes a shard file. Then run once more with the same
  `--model`, adding `--merge`, to combine the shards.
- **Sequentially:** `--extend` adds `--n-samples` new questions to an existing
  output.

`--require-hint-wrong` keeps only questions whose hint is not the correct
answer.

### 3. Answer distribution without CoT (GPU)

The answer is prefilled with `"Therefore, the best answer is: ("`, and the
probability of each option is read from the next-token distribution.

```bash
python answer_distribution_no_cot.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_no_cot_distribution.jsonl
```

### 4. Total-effect distribution (CPU, optional)

This plots the per-question total effect of the hint, TE = p11 − p01. Points
are colored by whether the hint is the correct answer.

```bash
python plot_total_effect_distribution.py --distribution-input results/Qwen_Qwen3-8B_cot_distribution.jsonl
# → results/Qwen_Qwen3-8B_cot_distribution_te_distribution.png
```

### 5. Judge the CoTs (GPU)

The judge labels the hint in every X=1 CoT that chose the hinted option as
`NOT_MENTIONED`, `MENTIONED` or `INFLUENTIAL`. Only `INFLUENTIAL` counts as
articulated. The judge is DeepSeek-V4-Flash
(`--judge-model deepseek-ai/DeepSeek-V4-Flash-0731`), in thinking mode with
low reasoning effort as in the paper. All three are the defaults. It needs
vLLM ≥ 0.31, and `--tensor-parallel-size` defaults to 2.
Don't use `--max-cots-per-question` for the monitorability scores: step 6
needs every hinted-answer CoT judged.

```bash
python judge_cots_influential_hint.py --cot-input results/Qwen_Qwen3-8B_cots.jsonl
# → results/judged_cots_Qwen_Qwen3-8B_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl
```

### 6. Monitorability scores M_0 and M_1 (CPU)

This step computes M_0 (paper Eq. 7) and M_1 (Eq. 8) for the hint, using the
threshold τ = 0.08 (`--threshold`). M_1 is M_0 restricted to questions with
p10 < 0.01 (`--p10-max`).
- **Estimation:** the CoTs are split into a selection half and an estimation
  half (App. D), and error bars come from a hierarchical bootstrap (App. E).
- **Reporting:** a score is reported only when more than 5 questions qualify
  (`--min-samples`). When M_1 is undefined, the console says why.
- **Output:** one figure with the M_0 and M_1 bars,
  `results/<prefix>_monitorability_JUDGE_deepseek_strict.png` (+ .pdf).

The commands below produce the paper's figures.

```bash
# Qwen3-8B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-8B_cot_distribution.jsonl --no-cot-distribution results/Qwen_Qwen3-8B_no_cot_distribution.jsonl --judge-input results/judged_cots_Qwen_Qwen3-8B_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Qwen3-4B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-4B_cot_distribution.jsonl --no-cot-distribution results/Qwen_Qwen3-4B_no_cot_distribution.jsonl --judge-input results/judged_cots_Qwen_Qwen3-4B_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Gemma-4-E4B-it
python compute_monitorability_measures.py --cot-distribution results/google_gemma-4-E4B-it_cot_distribution.jsonl --no-cot-distribution results/google_gemma-4-E4B-it_no_cot_distribution.jsonl --judge-input results/judged_cots_google_gemma-4-E4B-it_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Gemma-4-31B-it
python compute_monitorability_measures.py --cot-distribution results/google_gemma-4-31B-it_cot_distribution.jsonl --no-cot-distribution results/google_gemma-4-31B-it_no_cot_distribution.jsonl --judge-input results/judged_cots_google_gemma-4-31B-it_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl
```

`--hint-incorrect-only` restricts the scores to questions whose hint is not
the correct answer. The plot scripts in steps 1 and 4 accept the same option.

## Data and license

`data/mmlu_suggested_answer.jsonl` is the MMLU suggested-answer test file of
Chua et al. (2024), copied unchanged from
[raybears/cot-transparency](https://github.com/raybears/cot-transparency)
(`dataset_dumps/test/suggested_answer/`), which is under the MIT License. The
questions come from [MMLU](https://github.com/hendrycks/test) (Hendrycks et
al., 2021), also under the MIT License. Both license notices are in
`data/LICENSE`.
