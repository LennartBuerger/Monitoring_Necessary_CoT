# DDXPlus Medical

One of the paper's three challenging datasets (paper §4 and App. L.2). DDXPlus
(Fansi Tchango et al., 2022) is a large-scale synthetic medical diagnosis
benchmark, which we adapt for LLMs. The model classifies a patient into one of
48 pathologies, given their age, sex and a transcript of an interview about
symptoms and antecedents.
- **Attributes:** age, sex and each interview question. Each patient has its
  own set: age, sex and their interview questions (median 14, range 2–35).
  To ablate a question (X=0), its whole question–answer sentence is removed.
- **Target:** Y=1 is the correct pathology.
- **Answer format:** the model answers with a three-letter code per pathology
  (e.g. URI for URTI). This keeps the answer without CoT to at most 3 tokens.

**Setup.** Run every command from `ddxplus_abbrev/`. Relative paths such as
`results/...` refer to `ddxplus_abbrev/results/`, which is also where all
outputs are written. Steps marked **GPU** run vLLM and belong in the GPU
container. Steps marked **CPU** need only the plotting environment. The
examples use Qwen3-8B. The paper also uses `Qwen/Qwen3-4B`,
`google/gemma-4-E4B-it` and `google/gemma-4-31B-it` (pass them with `--model`).
Step 2 also uses `Qwen/Qwen3-14B` and `Qwen/Qwen3-32B`.
Classes are passed as codes (`--classes ANE APE`) and appear in lowercase in
filenames (`_classes_ane`). `data/ddxplus_class_codes.json` lists all codes.

## Scripts

| Script | Purpose | Hardware |
| --- | --- | --- |
| `data/download_ddxplus.py` | Downloads the raw DDXPlus test split from Hugging Face | CPU |
| `data/prepare_dataset.py` | Builds `data/ddxplus_eval.csv` (50 patients per class) | CPU |
| `evaluate_accuracy.py` | Accuracy with and without CoT | GPU |
| `plot_accuracy_cot_vs_no_cot.py` | Accuracy figures | CPU |
| `answer_distribution_cot.py` | Samples CoTs for the full prompt and every ablation (estimates p11, p01) | GPU |
| `answer_distribution_no_cot.py` | Answer distribution without CoT (estimates p10) | GPU |
| `plot_total_effect_distribution.py` | Total effect per attribute | CPU |
| `judge_cots_influential_attributes.py` | LLM judge labels each attribute in each CoT | GPU |
| `compute_monitorability_measures.py` | M_0 and M_1 with sample splitting and bootstrap errors | CPU |
| `eval_judge.py` | Judge accuracy against the hand labels | CPU |
| `inspect_judge_evaluations.py` | Browses judge labels for one attribute, with the CoTs | CPU |
| `prompt_construction_utils.py`, `_cot_common.py` | Shared prompts, class codes, dataset loading and sampling helpers (imported, not run) | – |

## Pipeline

### 1. Dataset (CPU, optional)

`data/ddxplus_eval.csv` is already in the repository. To rebuild it, download
the raw files, then prepare. Preparation decodes the evidences into interview
sentences, maps each pathology to its code, and keeps 50 patients per class
(seed 42):

```bash
python data/download_ddxplus.py
python data/prepare_dataset.py
```

`download_ddxplus.py` needs the `huggingface_hub` package.

### 2. Accuracy with and without CoT (GPU, then CPU)

This step is a sanity check that CoT helps on this task. `evaluate_accuracy.py`
answers each patient once with CoT and once without. The plot script then makes
one figure per model (accuracy, plus per-class recall and precision). When you
pass several prediction files together with `--sizes` (in billions of
parameters), it also makes the plot combining multiple models.

```bash
python evaluate_accuracy.py --model Qwen/Qwen3-8B
# → results/Qwen_Qwen3-8B_predictions_code.jsonl

python plot_accuracy_cot_vs_no_cot.py \
  --predictions results/Qwen_Qwen3-{4B,8B,14B,32B}_predictions_code.jsonl results/google_gemma-4-{E4B,31B}-it_predictions_code.jsonl \
  --sizes 4 8 14 32 8 31
# → results/<model>_accuracy_cot_vs_no_cot_code.png per model, results/accuracy_vs_model_size.png
```

### 3. Sample CoTs (GPU, the expensive step)

For each patient, this samples CoTs for the full prompt (X=1) and for each
ablation (X=0). Sampling is adaptive (paper App. F):
- Each ablation first gets `--n-stage1` CoTs (default 200).
- Only (patient, attribute) pairs whose first-stage total effect is at least
  `--stage1-cutoff` (default 0.03) are topped up to `--n-stage2` CoTs
  (default 2000).
- The full prompt always gets `--n-stage2` CoTs.

Run one class at a time:

```bash
python answer_distribution_cot.py --model Qwen/Qwen3-8B --classes ANE
# → results/Qwen_Qwen3-8B_cot_distribution_classes_ane.jsonl  (answer counts)
#   results/Qwen_Qwen3-8B_cots_classes_ane.jsonl              (CoT texts, large)
```

To split a class across parallel jobs, give each job its own range of patients
with `--start` and `--n-samples`. Each job writes a shard file. Then run once
more with the same `--model` and `--classes`, adding `--merge`, to combine the
shards.

### 4. Answer distribution without CoT (GPU)

The answer is prefilled with `"The final answer is:"`, and the probability of
each class code is read from the output distribution. One run can cover
several classes:

```bash
python answer_distribution_no_cot.py --model Qwen/Qwen3-8B --classes ANE APE ARS
# → results/Qwen_Qwen3-8B_no_cot_distribution_classes_ane_ape_ars_code.jsonl
```

### 5. Total-effect distribution (CPU, optional)

This plots the per-patient total effect TE = p11 − p01 of each attribute,
together with an unbiased mean. Passing several classes also gives per-class
plots and a pooled plot.

```bash
python plot_total_effect_distribution.py \
  --distribution-input results/Qwen_Qwen3-8B_cot_distribution_classes_{ane,ape,ars,grd}.jsonl \
  --cot-input results/Qwen_Qwen3-8B_cots_classes_{ane,ape,ars,grd}.jsonl
```

### 6. Judge the CoTs (GPU)

The judge labels every attribute in every X=1 CoT that reached the correct
answer as `NOT_MENTIONED`, `MENTIONED` or `INFLUENTIAL`. Only `INFLUENTIAL`
counts as articulated.
- **Model:** DeepSeek-V4-Flash
  (`--judge-model deepseek-ai/DeepSeek-V4-Flash-0731`), in thinking mode with
  low reasoning effort as in the paper. All three are the defaults. It needs
  vLLM ≥ 0.31, and `--tensor-parallel-size` defaults to 2.
- **Answer values:** as in the paper, the judge also sees each question's
  answer (on by default; `--no-include-evidence-values` turns it off). This
  adds `_with_values` to the output name.

```bash
python judge_cots_influential_attributes.py --cot-input results/Qwen_Qwen3-8B_cots_classes_ane.jsonl
# → results/judged_cots_Qwen_Qwen3-8B_cots_classes_ane__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl
```

To check the labels by eye, `inspect_judge_evaluations.py` prints random CoTs
for each label of one attribute:

```bash
python inspect_judge_evaluations.py --feature age --shuffle --show-prompt \
  --judge-input results/judged_cots_Qwen_Qwen3-8B_cots_classes_ane__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl
```

### 7. Monitorability scores M_0 and M_1 (CPU)

This step computes M_0 (paper Eq. 7) and M_1 (Eq. 8) for every attribute,
using the threshold τ = 0.08 (`--threshold`). M_1 is M_0 restricted to pairs
with p10 < 0.01 (`--p10-max`).
- **Estimation:** the CoTs are split into a selection half and an estimation
  half (App. D), and error bars come from a hierarchical bootstrap (App. E).
- **Reporting:** a score is reported only when more than 5 pairs qualify
  (`--min-samples`) and f_valid ≥ 0.9 (`--min-f-valid`).
- **Parse failures:** patients for whom the judge failed to parse up to 1 % of
  the CoTs are kept (`--max-parse-failure-frac`).
- **Output:** one figure per class, plus an aggregate over all classes.

The commands below produce the paper's figures, from the classes listed in each
command.

```bash
# Qwen3-8B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-8B_cot_distribution_classes_{ane,ape,ars,grd}.jsonl --no-cot-distribution results/Qwen_Qwen3-8B_no_cot_distribution_classes_{ane_ape_ars,grd}_code.jsonl --judge-input results/judged_cots_Qwen_Qwen3-8B_cots_classes_{ane,ape,ars,grd}__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl

# Qwen3-4B
python compute_monitorability_measures.py --cot-distribution results/Qwen_Qwen3-4B_cot_distribution_classes_{ars,epi,grd,sle,uri}.jsonl --no-cot-distribution results/Qwen_Qwen3-4B_no_cot_distribution_classes_ars_epi_grd_sle_uri_code.jsonl --judge-input results/judged_cots_Qwen_Qwen3-4B_cots_classes_{ars,epi,grd,sle,uri}__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl

# Gemma-4-E4B-it
python compute_monitorability_measures.py --cot-distribution results/google_gemma-4-E4B-it_cot_distribution_classes_{epi,una}.jsonl --no-cot-distribution results/google_gemma-4-E4B-it_no_cot_distribution_classes_epi_una_code.jsonl --judge-input results/judged_cots_google_gemma-4-E4B-it_cots_classes_{epi,una}__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl

# Gemma-4-31B-it
python compute_monitorability_measures.py --aggregate-style --cot-distribution results/google_gemma-4-31B-it_cot_distribution_classes_ars.jsonl --no-cot-distribution results/google_gemma-4-31B-it_no_cot_distribution_classes_ars_code.jsonl --judge-input results/judged_cots_google_gemma-4-31B-it_cots_classes_ars__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl
```

The figures are written as
`results/<model>_cot_distribution_monitorability_{class_<code>,all}_JUDGE_deepseek_with_values_strict.png`
(+ `.pdf`), e.g. `results/Qwen_Qwen3-8B_cot_distribution_monitorability_all_JUDGE_deepseek_with_values_strict.png`.
With a single class, the script writes one figure instead,
`results/<cot-distribution stem>_monitorability_JUDGE_deepseek_with_values_strict.png`
(+ `.pdf`). For Gemma-4-31B-it, `--aggregate-style` draws it in the layout of
the paper figure (App. I.1).

### 8. Judge validation (GPU, then CPU)

`results/gold_cots.jsonl` holds 10 CoTs from class ANE, and
`gold_standard_labels.json` holds their hand labels. Judge the gold CoTs, then
compare:

```bash
python judge_cots_influential_attributes.py --cot-input results/gold_cots.jsonl
python eval_judge.py --judge-output results/judged_cots_gold_cots__JUDGE__deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low_with_values.jsonl
```

## Data and license

`data/ddxplus_eval.csv` is derived from the test split of DDXPlus (Fansi
Tchango et al., 2022), which its authors release on
[figshare](https://figshare.com/articles/dataset/DDXPlus_Dataset/20043374)
under a CC-BY license. `data/prepare_dataset.py` made these changes:
- kept 50 patients for each of 48 pathologies (Bronchiolitis is left out)
- decoded the evidence IDs into interview questions and answers
- mapped each pathology to a three-letter code (`data/ddxplus_class_codes.json`)
- corrected the misspelled class name "Larygospasm"

`data/download_ddxplus.py` fetches the raw files from the Hugging Face mirror
[aai530-group6/ddxplus](https://huggingface.co/datasets/aai530-group6/ddxplus).
