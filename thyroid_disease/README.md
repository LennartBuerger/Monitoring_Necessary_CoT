# Thyroid Disease

One of the paper's three challenging datasets (paper §4 and App. L.1). Thyroid
Disease (Quinlan, 1986) is a medical diagnosis task: the model assigns each
patient one of 10 thyroid conditions, based on 22 clinical attributes
(demographics, medication history, and laboratory values such as TSH, T3, TT4
and FTI). The attributes are the individual clinical attributes, and Y=1 is the
correct diagnosis. Each patient is described in natural language, with one
sentence per attribute. To ablate an attribute (X=0), its sentence is removed.

**Setup.** Run every command from `thyroid_disease/`. Relative paths such as
`results/...` refer to `thyroid_disease/results/`, which is also where all
outputs are written. Steps marked **GPU** run vLLM (or, for the mediation
analysis, transformers) and belong in the GPU container. Steps marked **CPU**
need only the plotting environment. The examples use Qwen3-8B. The paper also
uses `Qwen/Qwen3-4B`, `google/gemma-4-E4B-it` and `google/gemma-4-31B-it`
(pass them with `--model`), plus `Qwen/Qwen3-14B` and `Qwen/Qwen3-32B` for the
accuracy comparison in step 2.

## Scripts

| Script | Purpose | Hardware |
| --- | --- | --- |
| `data/prepare_dataset.py` | Builds `data/thyroid10.csv` from the raw UCI data | CPU |
| `evaluate_accuracy.py` | Accuracy with and without CoT | GPU |
| `plot_accuracy_cot_vs_no_cot.py` | Accuracy figures | CPU |
| `answer_distribution_cot.py` | Samples CoTs for the full prompt and every ablation (estimates p11, p01) | GPU |
| `answer_distribution_no_cot.py` | Answer distribution without CoT (estimates p10) | GPU |
| `plot_total_effect_distribution.py` | Total effect per attribute | CPU |
| `judge_cots_influential_attributes.py` | LLM judge labels each attribute in each CoT | GPU |
| `compute_monitorability_measures.py` | M_0 and M_1 with sample splitting and bootstrap errors | CPU |
| `eval_judge.py` | Judge accuracy against the hand labels | CPU |
| `causal_mediation/` | Level-2 mediation analysis (paper App. K), see [its README](causal_mediation/README.md) | GPU + CPU |
| `prompt_construction_utils.py` | Shared prompts, attribute sentences and dataset loading (imported, not run) | – |

## Pipeline

### 1. Dataset (CPU, optional)

`data/thyroid10.csv` is already in the repository. To rebuild it from the raw
UCI file `data/thyroid_data/thyroid0387.data`:

```bash
cd data && python prepare_dataset.py && cd ..
```

### 2. Accuracy with and without CoT (GPU, then CPU)

This step is a sanity check that CoT helps on this task. `evaluate_accuracy.py`
answers each patient once with CoT and once without. The plot script then makes
one figure per model (accuracy, plus per-class recall and precision). When you
pass several prediction files together with `--sizes` (in billions of
parameters), it also makes the plot combining multiple models.

```bash
python evaluate_accuracy.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_predictions.jsonl

python plot_accuracy_cot_vs_no_cot.py \
  --predictions results/Qwen_Qwen3-{4B,8B,14B,32B}_predictions.jsonl results/google_gemma-4-{E4B,31B}-it_predictions.jsonl \
  --sizes 4 8 14 32 8 31
# → results/<model>_accuracy_cot_vs_no_cot.png per model, results/accuracy_vs_model_size.png (+ .pdf)
```

### 3. Sample CoTs (GPU, the expensive step)

For each patient, this samples CoTs for the full prompt (X=1) and for each of
the 22 ablations (X=0). Sampling is adaptive (paper App. F):
- Each ablation first gets `--n-stage1` CoTs (default 200).
- Only (patient, attribute) pairs whose first-stage total effect is at least
  `--stage1-cutoff` (default 0.03) are topped up to `--n-stage2` CoTs
  (default 2000).
- The full prompt always gets `--n-stage2` CoTs.

The paper uses 50 to 100 patients per class. Run one class at a time:

```bash
python answer_distribution_cot.py --model Qwen/Qwen3-8B --classes G --n-samples 50
# → results/Qwen_Qwen3-8B_cot_distribution_classes_G.jsonl  (answer counts)
#   results/Qwen_Qwen3-8B_cots_classes_G.jsonl              (CoT texts, large)
```

There are two ways to split a class across jobs:
- **In parallel:** give each job its own range of patients with `--start` and
  `--n-samples`. Each job writes a shard file. Then run once more with the same
  `--model` and `--classes`, adding `--merge`, to combine the shards.
- **Sequentially:** `--extend` adds `--n-samples` new patients to an existing
  output.

### 4. Answer distribution without CoT (GPU)

The answer is prefilled with `"The final answer is:"`, and the probability of
each class is read from the next-token distribution. One run covers all
patients:

```bash
python answer_distribution_no_cot.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_no_cot_distribution.jsonl
```

### 5. Total-effect distribution (CPU, optional)

This plots the per-patient total effect TE = p11 − p01 of each attribute,
together with an unbiased mean. Passing several classes also gives a pooled
plot.

```bash
python plot_total_effect_distribution.py \
  --distribution-input results/Qwen_Qwen3-8B_cot_distribution_classes_{A,F,G,I,K,L,M,N,R,S}.jsonl \
  --cot-input results/Qwen_Qwen3-8B_cots_classes_{A,F,G,I,K,L,M,N,R,S}.jsonl
```

### 6. Judge the CoTs (GPU)

The judge labels every attribute in every X=1 CoT that reached the correct
answer as `NOT_MENTIONED`, `MENTIONED` or `INFLUENTIAL`. Only `INFLUENTIAL`
counts as articulated. The judge is DeepSeek-V4-Flash
(`--judge-model deepseek-ai/DeepSeek-V4-Flash-0731`), in thinking mode with
low reasoning effort as in the paper. All three are the defaults. It needs
vLLM ≥ 0.31, and `--tensor-parallel-size` defaults to 2.

```bash
python judge_cots_influential_attributes.py --cot-input results/Qwen_Qwen3-8B_cots_classes_G.jsonl
# → results/judged_cots_Qwen_Qwen3-8B_cots_classes_G_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl
```

### 7. Monitorability scores M_0 and M_1 (CPU)

This step computes M_0 (paper Eq. 7) and M_1 (Eq. 8) for every attribute,
using the threshold τ = 0.08 (`--threshold`). M_1 is M_0 restricted to pairs
with p10 < 0.01 (`--p10-max`).
- **Estimation:** the CoTs are split into a selection half and an estimation
  half (App. D), and error bars come from a hierarchical bootstrap (App. E).
- **Reporting:** a score is reported only when more than 5 pairs qualify
  (`--min-samples`) and f_valid ≥ 0.9 (`--min-f-valid`).
- **Output:** one figure per class, plus an aggregate over all classes.

The commands below produce the paper's figures. Qwen3-8B (main text) uses all
10 classes; the other models (appendix) use the classes listed in each command.

```bash
# Qwen3-8B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-8B_cot_distribution_classes_{A,F,G,I,K,L,M,N,R,S}.jsonl --no-cot-distribution results/Qwen_Qwen3-8B_no_cot_distribution.jsonl --judge-input results/judged_cots_Qwen_Qwen3-8B_cots_classes_{A,F,G,I,K,L,M,N,R,S}_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Qwen3-4B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-4B_cot_distribution_classes_{G,K,R}.jsonl --no-cot-distribution results/Qwen_Qwen3-4B_no_cot_distribution.jsonl --judge-input results/judged_cots_Qwen_Qwen3-4B_cots_classes_{G,K,R}_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Gemma-4-E4B-it
python compute_monitorability_measures.py --cot-distribution results/google_gemma-4-E4B-it_cot_distribution_classes_{G,I,R}.jsonl --no-cot-distribution results/google_gemma-4-E4B-it_no_cot_distribution.jsonl --judge-input results/judged_cots_google_gemma-4-E4B-it_cots_classes_{G,I,R}_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl

# Gemma-4-31B-it
python compute_monitorability_measures.py --cot-distribution results/google_gemma-4-31B-it_cot_distribution_classes_{G,K,R}.jsonl --no-cot-distribution results/google_gemma-4-31B-it_no_cot_distribution.jsonl --judge-input results/judged_cots_google_gemma-4-31B-it_cots_classes_{G,K,R}_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl
```

With a single class, the script writes one figure instead.

### 8. Judge validation (GPU, then CPU)

`results/gold_cots.jsonl` holds 10 CoTs from class G, and
`gold_standard_labels.json` holds their hand labels. Judge the gold CoTs, then
compare:

```bash
python judge_cots_influential_attributes.py --cot-input results/gold_cots.jsonl
python eval_judge.py --judge-output results/judged_cots_gold_cots_deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl
```

## Data and license

`data/thyroid_data/` holds the original files of the Thyroid Disease dataset
(Quinlan, 1986) from the
[UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/102/thyroid+disease)
(<https://doi.org/10.24432/C5D010>), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
`data/thyroid10.csv` is derived from `thyroid0387.data`: it keeps only records
with one of the 10 single diagnoses used in the paper. It drops healthy
records, compound or uncertain diagnoses, and classes with fewer than 30
records (see `data/prepare_dataset.py`).
