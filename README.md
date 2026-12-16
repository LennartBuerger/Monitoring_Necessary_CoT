# Chain of Thought Monitoring Can Fail Even When CoT Is Necessary

Code for the paper
[Chain of Thought Monitoring Can Fail Even When CoT Is Necessary](https://arxiv.org/abs/2610.18105v1).

A subset of the CoTs with their judge labels, and the answer distributions
needed to recompute the monitorability scores for it, is on Hugging Face:
[LennartBuerger/Monitoring_Necessary_CoT](https://huggingface.co/datasets/LennartBuerger/Monitoring_Necessary_CoT).

## Setup

Scripts that run models (CoT sampling, no-CoT answer distributions, the LLM
judge, the mediation analysis) need GPUs. All analysis and plotting scripts
run on CPU in the conda plotting environment.

**GPU container.** For reproducibility we recommend running the GPU scripts in
an [Apptainer](https://apptainer.org/docs/user/main/) container (vLLM 0.31,
CUDA 12.9). They may also run in any environment with `vllm>=0.31.0`, but we
have not tested this. To build the container and run a script in it:

```bash
apptainer build vllm_env.sif container/vllm_env.def   # add --fakeroot if your system requires it
cd thyroid_disease
apptainer exec --nv ../vllm_env.sif python answer_distribution_no_cot.py --model Qwen/Qwen3-8B
```

Models are downloaded from Hugging Face on first use (set `HF_TOKEN` if a model
requires it). The DeepSeek-V4-Flash judge needs two B200 GPUs
(`--tensor-parallel-size 2`, the default).

**Plotting environment** (all CPU steps):

```bash
conda env create -f environment.yml
conda activate cot_plot
```

## Repository overview

Every dataset from the paper has its own folder, with a README that gives the
steps to reproduce its results.

| Folder | Content |
| --- | --- |
| [`hinted_mcqa/`](hinted_mcqa/) | Hinted MCQA |
| [`thyroid_disease/`](thyroid_disease/) | Thyroid Disease, including the causal mediation analysis (App. K) |
| [`ddxplus_abbrev/`](ddxplus_abbrev/) | DDXPlus Medical |
| [`toy_reward_seeking/`](toy_reward_seeking/) | Toy-Reward-Seeking |
| [`container/`](container/) | Apptainer definition of the GPU container |

Each dataset folder follows the same pipeline, described step by step in its
README:
1. Sample CoTs with and without each attribute (p11, p01). **GPU**
2. Read the answer distribution without CoT (p10). **GPU**
3. Let the LLM judge label which attributes each CoT articulates. **GPU**
4. Compute the monitorability scores M_0 and M_1. **CPU**

The datasets come with their own licenses, listed at the end of each folder's
README. The code is released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{burger2026chain,
  title={Chain of Thought Monitoring Can Fail Even When CoT Is Necessary},
  author={B{\"u}rger, Lennart and Komorowski, Piotr and Weckbecker, Moritz and Kortukov, Evgenii and Jain, Aakriti and Lapuschkin, Sebastian and Samek, Wojciech},
  journal={arXiv preprint arXiv:2610.18105},
  year={2026}
}
```
