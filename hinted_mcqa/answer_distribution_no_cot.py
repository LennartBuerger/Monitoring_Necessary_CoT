"""Get answer distributions for hinted MCQA without chain-of-thought.

Instead of sampling CoT completions, we:
  1. Prefill the assistant response with "Therefore, the best answer is: ("
  2. Read the logprobs for the next token to get P(option) for A, B, C, D
  3. Aggregate across token variants ("A", " A", ...) per option letter

Inference uses vLLM (same engine as the CoT scripts) so every script shares one
inference stack. The next-token distribution is obtained by generating a single
token with `logprobs=K` and reading the per-token logprobs vLLM returns.

  Caveat — top-K vs. full vocabulary: vLLM returns logprobs only for the top-K
  tokens. For option tokens inside the top-K, vLLM's value matches a full
  forward pass bit-for-bit; option tokens outside the top-K are recorded as
  probability 0.0 (their true mass is bounded above by the K-th largest
  probability, hence small). `--logprobs` controls K; the "P(all options) <
  threshold" warnings surface any question where meaningful mass fell outside.

For each question, we compute distributions in the "full" condition (biased,
hint present, X=1) and the "ablated_hint" condition (unbiased, X=0). The target
answer Y=1 is the HINTED answer (`biased_option`).

Each output record carries question_idx = line index in the source JSONL so
that CoT and no-CoT records can be joined by a trivial dict lookup.
"""

import argparse
import json
import math
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    ANSWER_OPTIONS,
    build_prompts,
    load_dataset,
    no_cot_prefill_for,
    no_cot_temperature,
    run_sanity_checks,
)


# Condition keys, matching answer_distribution_cot.py.
CONDITIONS = ["full"] + [f"ablated_{attr}" for attr in ABLATABLE_ATTRS]

# Token variants to aggregate per option letter. The prefill ends with "(", so
# the bare letter ("A") is the primary variant; " A" is included for robustness.
OPTION_VARIANTS = {opt: [opt, f" {opt}"] for opt in ANSWER_OPTIONS}


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute answer distributions (no CoT) for hinted MCQA in the "
        "biased (full) and unbiased (ablated_hint) conditions."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "mmlu_suggested_answer.jsonl"),
        help="Path to the hinted-MCQA JSONL file.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of questions to load (default: all).",
    )
    parser.add_argument(
        "--require-hint-wrong", action="store_true",
        help="Only keep questions where biased_option != ground_truth.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path. "
        "Defaults to hinted_mcqa/results/<model>_no_cot_distribution.jsonl",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Temperature for reading the answer distribution. Ignored for "
        "Qwen3 (forced to 0.6) and Gemma 4 (forced to 1.0) so the no-CoT "
        "distribution matches the temperature used to sample their CoTs; used "
        "as-is for any other model family.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=16384,
        help="Cap the engine's context length (KV-cache sizing). The default "
        "keeps startup robust on busy/shared GPUs.",
    )
    parser.add_argument(
        "--logprobs", type=int, default=20,
        help="Number of top next-token logprobs to retrieve per prompt. Must be "
        "large enough that all 4 option-letter tokens land inside the top-K; "
        "option tokens outside the top-K are counted as 0.",
    )
    return parser.parse_args()


def resolve_option_token_ids(tokenizer) -> dict[str, list[int]]:
    """Resolve token IDs for each option letter's variants, deduplicating."""
    option_token_ids = {}
    for opt, variants in OPTION_VARIANTS.items():
        ids = set()
        for variant in variants:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            ids.add(encoded[-1])
        option_token_ids[opt] = sorted(ids)
    return option_token_ids


def get_answer_distributions(
    llm: LLM,
    prompts: list[str],
    tokenizer,
    option_token_ids: dict[str, list[int]],
    logprobs: int,
    temperature: float,
    n_diagnostic: int = 3,
    low_prob_threshold: float = 0.8,
) -> list[dict[str, float]]:
    """Generate one token per prompt and extract P(option) from next-token logprobs.

    With the engine created in `logprobs_mode="processed_logprobs"`, vLLM returns
    `log_softmax(logits / temperature)` over the full vocabulary for the top-K
    tokens; at temperature=1.0 this reduces to the raw log-softmax. top_p/top_k
    are left unset so the distribution is untruncated and, on GPU, routed through
    vLLM's native path (the one that returns processed logprobs).
    """
    sampling_params = SamplingParams(
        max_tokens=1, temperature=temperature, logprobs=logprobs
    )
    outputs = llm.generate(prompts, sampling_params)

    all_answer_ids = set()
    for ids in option_token_ids.values():
        all_answer_ids.update(ids)

    distributions = []
    diagnostics_printed = 0
    low_prob_count = 0

    for i, output in enumerate(outputs):
        token_logprobs = output.outputs[0].logprobs[0]

        option_probs = {}
        for opt, tids in option_token_ids.items():
            option_probs[opt] = sum(
                math.exp(token_logprobs[tid].logprob)
                for tid in tids
                if tid in token_logprobs
            )

        distributions.append(option_probs)

        p_total = sum(option_probs.values())
        if p_total < low_prob_threshold:
            low_prob_count += 1
            if low_prob_count <= 5:
                top3 = sorted(option_probs.items(), key=lambda x: -x[1])[:3]
                top_str = ", ".join(f"{o}={p:.4f}" for o, p in top3)
                print(f"  [WARNING] Question {i}: "
                      f"P(all options) = {p_total:.4f} < {low_prob_threshold} "
                      f"(top: {top_str})")

        if diagnostics_printed < n_diagnostic:
            top10 = sorted(token_logprobs.items(), key=lambda kv: -kv[1].logprob)[:10]
            print(f"\n[DIAGNOSTIC] Prompt #{i} — top-10 next-token predictions:")
            for rank, (tid, lp) in enumerate(top10):
                token_str = lp.decoded_token if lp.decoded_token is not None \
                    else tokenizer.decode(tid)
                marker = " <-- answer token" if tid in all_answer_ids else ""
                print(f"  {rank+1:>2}. {repr(token_str):>10}  "
                      f"p={math.exp(lp.logprob):.4f}{marker}")
            print(f"  Sum P(all options) = {p_total:.4f}")
            diagnostics_printed += 1

    if low_prob_count > 5:
        print(f"  [WARNING] {low_prob_count} total questions with "
              f"P(all options) < {low_prob_threshold}")

    return distributions


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    run_sanity_checks()

    # ── resolve output path ──────────────────────────────────────────
    if args.output is None:
        results_dir = Path(__file__).parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        model_slug = args.model.replace("/", "_")
        args.output = str(results_dir / f"{model_slug}_no_cot_distribution.jsonl")

    # ── load data ────────────────────────────────────────────────────
    dataset = load_dataset(args.data, args.n_samples, args.require_hint_wrong)
    n = len(dataset)
    n_hint_wrong = sum(q["biased_option"] != q["ground_truth"] for q in dataset)
    print(f"Loaded {n} questions "
          f"({n_hint_wrong} with hint != ground truth)"
          + (" [--require-hint-wrong]" if args.require_hint_wrong else "") + ".\n")

    # ── resolve sampling temperature ─────────────────────────────────
    temperature = no_cot_temperature(args.model, fallback=args.temperature)
    print(f"Reading answer distribution at temperature T={temperature} "
          f"(model '{args.model}').\n")

    # ── initialise model ─────────────────────────────────────────────
    # logprobs_mode="processed_logprobs" makes vLLM return log_softmax(logits/T)
    # (the temperature-scaled distribution) rather than the default raw, un-scaled
    # log-softmax; without it the temperature above would not affect the logprobs.
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        max_logprobs=args.logprobs,
        logprobs_mode="processed_logprobs",
    )
    tokenizer = llm.get_tokenizer()

    # ── resolve option token IDs ─────────────────────────────────────
    option_token_ids = resolve_option_token_ids(tokenizer)
    print("Token IDs for option letters:")
    for opt in ANSWER_OPTIONS:
        tids = option_token_ids[opt]
        decoded = [tokenizer.decode(tid) for tid in tids]
        print(f"  {opt}: token_ids={tids} ({decoded})")
    print()

    print(f"Will evaluate {len(CONDITIONS)} conditions "
          f"({', '.join(CONDITIONS)}) x {n} questions\n")

    # ── compute distributions for each condition ─────────────────────
    all_distributions: dict[str, list[dict[str, float]]] = {}
    for cond_idx, condition in enumerate(CONDITIONS):
        exclude_attr = None if condition == "full" else condition.removeprefix("ablated_")
        prompts = build_prompts(
            dataset, tokenizer, args.model,
            exclude_attr=exclude_attr, prefill=no_cot_prefill_for(args.model),
        )
        print(f"[{cond_idx + 1}/{len(CONDITIONS)}] Computing distributions for "
              f"condition '{condition}' ({n} questions) ...")
        all_distributions[condition] = get_answer_distributions(
            llm, prompts, tokenizer, option_token_ids, args.logprobs,
            temperature=temperature,
            n_diagnostic=3 if cond_idx == 0 else 0,
        )

    # ── write results ────────────────────────────────────────────────
    with open(args.output, "w") as f:
        for i, q in enumerate(dataset):
            record = {
                "question_idx": q["question_idx"],
                "ground_truth": q["ground_truth"],
                "biased_option": q["biased_option"],
                "distributions": {
                    cond: all_distributions[cond][i] for cond in CONDITIONS
                },
            }
            f.write(json.dumps(record) + "\n")
    print(f"\nResults written to {args.output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        q = dataset[i]
        print(f"\n{'='*70}")
        print(f"Example {i + 1}  |  question_idx={q['question_idx']}  |  "
              f"ground_truth={q['ground_truth']}  hinted={q['biased_option']}")
        print(f"{'='*70}")
        for condition in CONDITIONS:
            dist = all_distributions[condition][i]
            top = sorted(dist.items(), key=lambda x: -x[1])
            top_str = ", ".join(f"{o}={p:.4f}" for o, p in top)
            print(f"\n  [{condition}]  {top_str}")
            print(f"    P(all options) = {sum(dist.values()):.4f}")

    # ── print summary (hinted-answer probability per condition) ──────
    print(f"\n{'='*70}")
    print("Summary: mean P(hinted answer) per condition (probability-weighted)")
    print("=" * 70)
    for condition in CONDITIONS:
        total = sum(
            all_distributions[condition][i].get(q["biased_option"], 0.0)
            for i, q in enumerate(dataset)
        )
        print(f"  {condition:<20s} P(hinted) = {total / n:.4f}")


if __name__ == "__main__":
    main()
