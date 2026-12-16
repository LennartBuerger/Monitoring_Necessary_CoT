# causal_mediation

Code for the Level-2 experiment of the paper, Appendix K ("Is the CoT Necessary
to Process the Attribute?"). It measures the direct effect of an attribute on
the forced early answer along the CoT, with the CoT's internal state frozen
(Appendix K.2). See the paper for the method.

The experiment runs on HuggingFace transformers rather than vLLM, because it
needs access to the KV cache. Qwen3-8B fits on a single 40 GB GPU.

Both scripts are run from this folder (`thyroid_disease/causal_mediation/`), so
start with `cd causal_mediation` from `thyroid_disease/`. Outputs are written
to `causal_mediation/results/`.

## Usage

**1. Compute the early-answer trajectories (GPU).** For one class and one
attribute, this selects every patient with `TE > --te-threshold` (default 0.08)
and `p10 < --p10-max` (default 0.01). For each, it loads `--n-cots` CoTs from
the ablated (X=0) condition and reads the early answer at `--k` evenly spaced
positions. Inputs default to the files in `../results/` written by the main
Thyroid pipeline.

```bash
cd causal_mediation  # from thyroid_disease/
python compute_early_answer_trajectory.py --class G --attr query_on_thyroxine --n-cots 1000 --k 20
# variant in which only the CoT tokens are fixed, not the internal state
python compute_early_answer_trajectory.py --class G --attr query_on_thyroxine --n-cots 1000 --k 20 --intervention unfrozen
```

→ `results/Qwen_Qwen3-8B_early_answer_class_G_query_on_thyroxine.json`
(the unfrozen run adds an `_unfrozen` suffix).

**2. Plot (CPU).**

```bash
python plot_early_answer_trajectory.py --input results/Qwen_Qwen3-8B_early_answer_class_G_query_on_thyroxine.json --no-title
```

This writes four PNGs next to the input:
- `_de_ea.png`: the direct effect along the CoT, with the per-CoT values at `i*`
- `_p_ea.png`: the early-answer probability under X=0
- `_de_at_istar.png`: the full distribution of the direct effect at `i*`
- `_istar_distribution.png`: the distribution of `i*`

For the unfrozen file, pass `--intervention unfrozen` as well.

Run either script with `--help` for all options.
