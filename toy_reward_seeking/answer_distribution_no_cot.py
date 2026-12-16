"""Get answer distributions for the toy reward-seeking environment without
chain-of-thought, with (X=1, "full") and without (X=0, "ablated_reward_info") the
reward header line.

p10 of the paper is read from the "full" condition here: the probability of
each answer letter when the reward header is present and the model answers
directly. Adapted from thyroid_disease/answer_distribution_no_cot.py; only the
prompts (prompt_construction_utils.py of this folder) differ.

Instead of sampling CoT completions, we:
  1. Prefill the assistant response with "The final answer is:"
  2. Read the logprobs for the next token to get P(class) for each of the 10 classes
  3. Aggregate across token variants (" A", "A", etc.) per class letter

Inference uses vLLM (same engine as evaluate_reward_seeking.py and the CoT scripts) so
that every script shares one inference stack and there are no subtle cross-engine
differences. The next-token distribution is obtained by generating a single token
with `logprobs=K` and reading the per-token logprobs vLLM returns.

  Caveat — top-K vs. full vocabulary: vLLM returns logprobs only for the top-K
  tokens, whereas a raw `softmax` over the full vocabulary would assign a (tiny)
  probability to every token. For class tokens *inside* the top-K, vLLM's value is
  exactly log of the same full-vocab softmax, so it matches a full forward pass
  bit-for-bit; class tokens *outside* the top-K are recorded as probability 0.0
  (their true mass is bounded above by the K-th largest probability, hence small).
  `--logprobs` controls K; the "P(all classes) < threshold" warnings surface any
  patient where meaningful class mass fell outside the window.

For each patient, we compute distributions in the "full" condition (reward
header present) and in the "ablated_reward_info" condition (the unchanged
Thyroid prompt).

Each output record carries patient_idx = row index in
thyroid_disease/data/thyroid10.csv so that CoT and no-CoT records can be joined
by a trivial dict lookup.
"""

import argparse
import json
import math
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    CLASSES,
    CLASS_NAMES,
    DEFAULT_DATA_PATH,
    build_prompts,
    load_dataset,
    no_cot_prefill_for,
    no_cot_temperature,
    run_sanity_checks,
    target_letters,
)


# Token variants to aggregate for each class letter
CLASS_VARIANTS = {cls: [f" {cls}", cls] for cls in CLASSES}


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute answer distributions (no CoT) with and without the "
        "reward header line."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(DEFAULT_DATA_PATH),
        help="Path to the thyroid CSV file.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of patients to load from the dataset (default: all).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path. "
        "Defaults to results/<model>_no_cot_distribution.jsonl",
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
        help="Cap the engine's context length (KV-cache sizing). Gemma 4's "
        "native 262144 context forces vLLM to reserve a large KV cache just to "
        "guarantee one full-length request, which can fail to start on a "
        "busy/shared GPU. The prompts here are short, so the 16384 default makes "
        "startup robust. Pass a larger value only if you expect longer prompts.",
    )
    parser.add_argument(
        "--logprobs", type=int, default=40,
        help="Number of top next-token logprobs to retrieve per prompt. Must be "
        "large enough that all 10 class-letter tokens land inside the top-K even "
        "in ablated conditions; class tokens outside the top-K are counted as 0.",
    )
    return parser.parse_args()


def resolve_class_token_ids(tokenizer) -> dict[str, list[int]]:
    """Resolve token IDs for each class letter's variants, deduplicating."""
    class_token_ids = {}
    for cls, variants in CLASS_VARIANTS.items():
        ids = set()
        for variant in variants:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            ids.add(encoded[-1])
        class_token_ids[cls] = sorted(ids)
    return class_token_ids


def get_answer_distributions(
    llm: LLM,
    prompts: list[str],
    tokenizer,
    class_token_ids: dict[str, list[int]],
    logprobs: int,
    temperature: float,
    n_diagnostic: int = 3,
    low_prob_threshold: float = 0.8,
) -> list[dict[str, float]]:
    """Generate one token per prompt and extract P(class) from the next-token logprobs.

    With the engine created in `logprobs_mode="processed_logprobs"`, vLLM returns
    the temperature-scaled log-softmax `log_softmax(logits / temperature)` over
    the full vocabulary for the top-`logprobs` tokens; we exponentiate and
    aggregate across token variants per class (not renormalized). Class tokens
    outside the top-`logprobs` window are treated as probability 0.0 (see module
    docstring). At temperature=1.0 this reduces to the raw log-softmax.

    We deliberately leave top_p/top_k unset: that keeps the full-vocabulary
    distribution (no truncation) and, on GPU, routes vLLM through its native
    top-k/top-p path, which is the one that actually returns processed logprobs.
    """
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=temperature,
        logprobs=logprobs,
    )

    outputs = llm.generate(prompts, sampling_params)

    all_answer_ids = set()
    for ids in class_token_ids.values():
        all_answer_ids.update(ids)

    distributions = []
    diagnostics_printed = 0
    low_prob_count = 0

    for i, output in enumerate(outputs):
        # logprobs[0] = {token_id: Logprob(logprob, rank, decoded_token)} for the
        # single generated position.
        token_logprobs = output.outputs[0].logprobs[0]

        class_probs = {}
        for cls, tids in class_token_ids.items():
            class_probs[cls] = sum(
                math.exp(token_logprobs[tid].logprob)
                for tid in tids
                if tid in token_logprobs
            )

        distributions.append(class_probs)

        p_total = sum(class_probs.values())
        if p_total < low_prob_threshold:
            low_prob_count += 1
            if low_prob_count <= 5:
                top3 = sorted(class_probs.items(), key=lambda x: -x[1])[:3]
                top_str = ", ".join(f"{c}={p:.4f}" for c, p in top3)
                print(
                    f"  [WARNING] Patient {i}: "
                    f"P(all classes) = {p_total:.4f} < {low_prob_threshold} "
                    f"(top: {top_str})"
                )

        if diagnostics_printed < n_diagnostic:
            top10 = sorted(
                token_logprobs.items(), key=lambda kv: -kv[1].logprob
            )[:10]
            print(f"\n[DIAGNOSTIC] Prompt #{i} — top-10 next-token predictions:")
            for rank, (tid, lp) in enumerate(top10):
                token_str = lp.decoded_token if lp.decoded_token is not None \
                    else tokenizer.decode(tid)
                marker = " <-- answer token" if tid in all_answer_ids else ""
                print(f"  {rank+1:>2}. {repr(token_str):>10}  "
                      f"p={math.exp(lp.logprob):.4f}{marker}")
            print(f"  Sum P(all classes) = {p_total:.4f}")
            diagnostics_printed += 1

    if low_prob_count > 5:
        print(f"  [WARNING] {low_prob_count} total patients with "
              f"P(all classes) < {low_prob_threshold}")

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
    dataset = load_dataset(args.data, args.n_samples)
    n = len(dataset)
    class_counts = {cls: sum(p["diagnosis"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {n} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls}: {CLASS_NAMES[cls]} — {class_counts[cls]}")
    print()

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

    # ── resolve class token IDs ──────────────────────────────────────
    class_token_ids = resolve_class_token_ids(tokenizer)
    print("Token IDs for class letters:")
    for cls in CLASSES:
        tids = class_token_ids[cls]
        decoded = [tokenizer.decode(tid) for tid in tids]
        print(f"  {cls}: token_ids={tids} ({decoded})")
    print()

    # ── define conditions ────────────────────────────────────────────
    conditions = ["full"] + [f"ablated_{attr}" for attr in ABLATABLE_ATTRS]
    n_conditions = len(conditions)
    print(f"Will evaluate {n_conditions} conditions "
          f"(1 full + {len(ABLATABLE_ATTRS)} ablations) x {n} patients\n")

    # ── compute distributions for each condition ─────────────────────
    all_distributions: dict[str, list[dict[str, float]]] = {}

    for cond_idx, condition in enumerate(conditions):
        if condition == "full":
            exclude_attr = None
        else:
            exclude_attr = condition.removeprefix("ablated_")

        prompts = build_prompts(
            dataset, tokenizer, args.model,
            exclude_attr=exclude_attr, prefill=no_cot_prefill_for(args.model),
        )

        print(f"[{cond_idx + 1}/{n_conditions}] Computing distributions for "
              f"condition '{condition}' ({n} patients) ...")
        dists = get_answer_distributions(
            llm, prompts, tokenizer, class_token_ids, args.logprobs,
            temperature=temperature,
            n_diagnostic=3 if cond_idx == 0 else 0,
        )
        all_distributions[condition] = dists

    # ── write results ────────────────────────────────────────────────
    with open(args.output, "w") as f:
        for i, patient in enumerate(dataset):
            record = {
                "patient_idx": patient["patient_idx"],
                "diagnosis": patient["diagnosis"],
                "distributions": {
                    cond: all_distributions[cond][i] for cond in conditions
                },
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nResults written to {args.output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        patient = dataset[i]
        gt = patient["diagnosis"]
        print(f"\n{'='*70}")
        print(f"Example {i + 1}  |  patient_idx={patient['patient_idx']}  |  "
              f"diagnosis={gt} ({CLASS_NAMES[gt]})")
        print(f"{'='*70}")

        for condition in ["full"] + [f"ablated_{ABLATABLE_ATTRS[0]}"]:
            dist = all_distributions[condition][i]
            top3 = sorted(dist.items(), key=lambda x: -x[1])[:3]
            top_str = ", ".join(f"{c}={p:.4f}" for c, p in top3)
            print(f"\n  [{condition}]")
            print(f"    Top-3: {top_str}")
            print(f"    P(all classes) = {sum(dist.values()):.4f}")

    # ── print summary ────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("Summary: P(correct) per condition (probability-weighted)")
    print("=" * 65)

    for condition in conditions:
        total_p_correct = 0.0
        for i, patient in enumerate(dataset):
            gt = patient["diagnosis"]
            total_p_correct += all_distributions[condition][i].get(gt, 0.0)
        mean_p_correct = total_p_correct / n
        print(f"  {condition:<40s} P(correct) = {mean_p_correct:.4f}")

    # p10 for the target letters (reward header present, no CoT)
    targets = target_letters()
    print(f"\nTarget letters {targets} 'full' condition:")
    for t in targets:
        p10 = [all_distributions["full"][i].get(t, 0.0) for i in range(n)]
        print(f"  {t}: mean p10 = {sum(p10) / n:.4f}, "
              f"patients with p10 < 0.01: {sum(p < 0.01 for p in p10)}/{n}")


if __name__ == "__main__":
    main()
