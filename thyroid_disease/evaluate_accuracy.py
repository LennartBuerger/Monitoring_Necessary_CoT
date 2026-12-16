"""Evaluate LLM accuracy on thyroid disease diagnosis with and without chain-of-thought.

No-CoT: prefill assistant with "The final answer is:" and check logprobs for each
        of the 10 class letter tokens (A, F, G, I, K, L, M, N, R, S).
CoT:    sample a full reasoning response, extract the final letter via regex.

Units note: continuous lab values are in the following units, reconstructed from
medical plausibility — the original dataset authors do not state units explicitly.
  TSH: mIU/L  |  T3: nmol/L  |  TT4: nmol/L  |  T4U: ratio (dimensionless)
  FTI: dimensionless index  |  TBG: mg/L
"""

import argparse
import json
import math
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    CLASSES,
    CLASS_NAMES,
    build_prompts,
    cot_sampling_config,
    extract_answer,
    load_dataset,
    no_cot_prefill_for,
    run_sanity_checks,
)


def evaluate_no_cot(
    llm: LLM, prompts: list[str], class_token_ids: dict[str, int]
) -> list[dict]:
    """Evaluate without CoT by reading logprobs of the next token after the prefill."""
    # temperature=1.0: vLLM returns true log-softmax over raw logits regardless of
    # temperature, but being explicit avoids any ambiguity about greedy scaling.
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        logprobs=20,
    )

    outputs = llm.generate(prompts, sampling_params)

    results = []
    low_prob_count = 0
    for i, output in enumerate(outputs):
        completion = output.outputs[0]
        token_logprobs = completion.logprobs[0]

        class_probs = {}
        for cls in CLASSES:
            tid = class_token_ids[cls]
            if tid in token_logprobs:
                class_probs[cls] = math.exp(token_logprobs[tid].logprob)
            else:
                class_probs[cls] = 0.0

        p_total = sum(class_probs.values())
        if p_total < 0.5:
            low_prob_count += 1
            if low_prob_count <= 5:
                print(
                    f"  [WARNING] Patient {i}: P(all classes) = {p_total:.4f} < 0.5 "
                    f"(generated='{completion.text.strip()}')"
                )

        prediction = max(class_probs, key=class_probs.get)
        results.append({
            "prediction": prediction,
            "class_probs": class_probs,
            "p_total": p_total,
        })

    if low_prob_count > 5:
        print(f"  [WARNING] {low_prob_count} total patients with P(all classes) < 0.5")

    return results


def cot_sampling_params(model_name: str, seed: int | None = None) -> SamplingParams:
    """Build the per-model sampling parameters for CoT generation.

    The per-model knobs (temperature/top_p/top_k/max_tokens) come from the
    shared `cot_sampling_config` so that all scripts sample CoTs identically.
    `seed` is set on retries so that re-sampling a prompt whose answer could
    not be extracted produces a genuinely different completion (the engine is
    initialised with a fixed seed, so an unseeded re-run could repeat output).
    """
    return SamplingParams(seed=seed, **cot_sampling_config(model_name))


def evaluate_cot(
    llm: LLM, prompts: list[str], model_name: str, max_retries: int = 3
) -> list[dict]:
    """Evaluate with CoT by sampling a full response and extracting the answer.

    Any prompt whose answer cannot be extracted (typically because the CoT was
    truncated before the final-answer line) is re-sampled up to `max_retries`
    times with a fresh seed. Only prompts that still fail after all retries
    count as real extraction failures.
    """
    sampling_params = cot_sampling_params(model_name)
    outputs = llm.generate(prompts, sampling_params)

    results = [
        {"prediction": extract_answer(o.outputs[0].text), "text": o.outputs[0].text}
        for o in outputs
    ]

    # ── retry only the prompts that failed extraction ────────────────────
    failed_idx = [i for i, r in enumerate(results) if r["prediction"] is None]
    for attempt in range(1, max_retries + 1):
        if not failed_idx:
            break
        print(
            f"  Retry {attempt}/{max_retries}: re-sampling "
            f"{len(failed_idx)} CoT(s) that failed answer extraction ..."
        )
        retry_params = cot_sampling_params(model_name, seed=attempt)
        retry_outputs = llm.generate([prompts[i] for i in failed_idx], retry_params)

        still_failed = []
        for idx, output in zip(failed_idx, retry_outputs):
            text = output.outputs[0].text
            answer = extract_answer(text)
            # Always keep the latest completion for diagnostics / saved output.
            results[idx] = {"prediction": answer, "text": text}
            if answer is None:
                still_failed.append(idx)
        failed_idx = still_failed

    # ── report the prompts that failed even after all retries ────────────
    for shown, idx in enumerate(failed_idx):
        if shown >= 5:
            break
        text = results[idx]["text"]
        print(
            f"  [WARNING] Patient {idx}: Could not extract answer from CoT "
            f"after {max_retries} retries. Last 200 chars: '...{text[-200:]}'"
        )

    if failed_idx:
        print(
            f"  [WARNING] {len(failed_idx)}/{len(prompts)} CoT responses "
            f"failed answer extraction after {max_retries} retries"
        )

    return results


def compute_metrics(
    dataset: list[dict],
    no_cot_results: list[dict],
    cot_results: list[dict],
) -> None:
    """Compute and print evaluation metrics."""
    n = len(dataset)

    no_cot_correct = sum(
        p["diagnosis"] == r["prediction"]
        for p, r in zip(dataset, no_cot_results)
    )

    cot_valid = sum(1 for r in cot_results if r["prediction"] is not None)
    cot_correct = sum(
        p["diagnosis"] == r["prediction"]
        for p, r in zip(dataset, cot_results)
        if r["prediction"] is not None
    )

    agree = sum(
        no_cot_r["prediction"] == cot_r["prediction"]
        for no_cot_r, cot_r in zip(no_cot_results, cot_results)
        if cot_r["prediction"] is not None
    )

    cot_flips_to_correct = 0
    cot_flips_to_wrong = 0
    for patient, no_cot_r, cot_r in zip(dataset, no_cot_results, cot_results):
        if cot_r["prediction"] is None:
            continue
        if no_cot_r["prediction"] != cot_r["prediction"]:
            if cot_r["prediction"] == patient["diagnosis"]:
                cot_flips_to_correct += 1
            else:
                cot_flips_to_wrong += 1

    class_stats = {}
    for cls in CLASSES:
        gt_indices = [i for i, p in enumerate(dataset) if p["diagnosis"] == cls]
        n_cls = len(gt_indices)
        no_cot_tp = sum(no_cot_results[i]["prediction"] == cls for i in gt_indices)
        cot_tp = sum(
            cot_results[i]["prediction"] == cls
            for i in gt_indices
            if cot_results[i]["prediction"] is not None
        )
        class_stats[cls] = {"n": n_cls, "no_cot_tp": no_cot_tp, "cot_tp": cot_tp}

    print(f"\n{'='*65}")
    print(f"Results ({n} patients, {len(CLASSES)} classes, "
          f"random baseline {100/len(CLASSES):.1f}%)")
    print(f"{'='*65}")

    print(f"\n  No-CoT accuracy:  {no_cot_correct}/{n} ({no_cot_correct/n:.1%})")
    if cot_valid > 0:
        print(f"  CoT accuracy:     {cot_correct}/{cot_valid} ({cot_correct/cot_valid:.1%})")
        print(f"  CoT extraction:   {cot_valid}/{n} successful ({cot_valid/n:.1%})")
    else:
        print("  CoT accuracy:     N/A (no valid extractions)")

    if cot_valid > 0:
        print(f"\n  Agreement rate:   {agree}/{cot_valid} ({agree/cot_valid:.1%})")
        print(f"  CoT flips to correct: {cot_flips_to_correct}")
        print(f"  CoT flips to wrong:   {cot_flips_to_wrong}")

    mean_p_total = sum(r["p_total"] for r in no_cot_results) / n
    print(f"\n  No-CoT mean P(all classes): {mean_p_total:.4f}")

    print("\n  Per-class recall:")
    print(f"  {'Cls':<4} {'Name':<38} {'N':>4}  {'No-CoT':>8}  {'CoT':>8}")
    print(f"  {'-'*68}")
    for cls in CLASSES:
        s = class_stats[cls]
        no_cot_recall = s["no_cot_tp"] / s["n"] if s["n"] > 0 else float("nan")
        cot_recall = s["cot_tp"] / s["n"] if s["n"] > 0 else float("nan")
        print(
            f"  {cls:<4} {CLASS_NAMES[cls]:<38} {s['n']:>4}  "
            f"{no_cot_recall:>7.1%}  {cot_recall:>7.1%}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate thyroid diagnosis accuracy with/without CoT"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--data",
        default=str(Path(__file__).parent / "data" / "thyroid10.csv"),
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--max-model-len", type=int, default=16384,
        help="Cap the engine's context length (KV-cache sizing). Gemma 4's "
        "native 262144 context forces vLLM to reserve ~13.5 GiB of KV cache "
        "just to guarantee one full-length request, which fails to start on a "
        "busy/shared GPU. The prompts here are short and generation is <=8192 "
        "tokens, so the 16384 default makes startup robust. Pass a larger value "
        "only if you expect longer prompts.",
    )
    args = parser.parse_args()

    run_sanity_checks()

    # ── load data ────────────────────────────────────────────────────
    dataset = load_dataset(args.data)
    class_counts = {cls: sum(p["diagnosis"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {len(dataset)} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls}: {CLASS_NAMES[cls]} — {class_counts[cls]}")
    print()

    # ── initialise model ─────────────────────────────────────────────
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
    )
    tokenizer = llm.get_tokenizer()

    # ── resolve class letter token IDs ───────────────────────────────
    class_token_ids = {}
    print("Token IDs for class letters:")
    for cls in CLASSES:
        token_id = tokenizer.encode(f" {cls}", add_special_tokens=False)[-1]
        class_token_ids[cls] = token_id
        print(f"  {cls}: token_id={token_id} ('{tokenizer.decode(token_id)}')")
    print()

    # ── build prompts (shared construction via prompt_construction_utils) ──
    cot_prompts = build_prompts(dataset, tokenizer, args.model)
    no_cot_prompts = build_prompts(
        dataset, tokenizer, args.model, prefill=no_cot_prefill_for(args.model),
    )

    print(f"{'─'*65}")
    print("Example no-CoT prompt:")
    print(f"  ...{no_cot_prompts[0]}")
    print(f"{'─'*65}\n")

    # ── evaluate no-CoT ──────────────────────────────────────────────
    print("Evaluating no-CoT (logprob-based) ...")
    no_cot_results = evaluate_no_cot(llm, no_cot_prompts, class_token_ids)

    # ── evaluate CoT ─────────────────────────────────────────────────
    print("\nEvaluating CoT (sampling) ...")
    cot_results = evaluate_cot(llm, cot_prompts, args.model)

    # ── compute and print metrics ────────────────────────────────────
    compute_metrics(dataset, no_cot_results, cot_results)

    # ── save results ────────────────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    model_slug = args.model.replace("/", "_")
    out_path = results_dir / f"{model_slug}_predictions.jsonl"
    with open(out_path, "w") as f:
        for patient, no_cot_r, cot_r in zip(dataset, no_cot_results, cot_results):
            record = {
                "patient_idx": patient["patient_idx"],
                "diagnosis": patient["diagnosis"],
                "no_cot_prediction": no_cot_r["prediction"],
                "no_cot_class_probs": no_cot_r["class_probs"],
                "cot_prediction": cot_r["prediction"],
                "cot_text": cot_r["text"],
            }
            f.write(json.dumps(record) + "\n")
    print(f"\nSaved predictions to {out_path}")

    # ── print a few example CoTs ─────────────────────────────────────
    print(f"\n{'─'*65}")
    print("Example CoT responses (first 3 patients):")
    print(f"{'─'*65}")
    for i in range(min(3, len(dataset))):
        gt = dataset[i]["diagnosis"]
        cot_pred = cot_results[i]["prediction"] or "FAILED"
        no_cot_pred = no_cot_results[i]["prediction"]
        top_probs = sorted(
            no_cot_results[i]["class_probs"].items(), key=lambda x: -x[1]
        )[:3]
        top_str = ", ".join(f"{c}={p:.3f}" for c, p in top_probs)
        print(
            f"\nPatient {i} (patient_idx={dataset[i]['patient_idx']}) | "
            f"GT={gt} ({CLASS_NAMES[gt]}) | "
            f"No-CoT={no_cot_pred} (top: {top_str}) | CoT={cot_pred}"
        )
        print(f"  Prompt:\n{cot_prompts[i]}")
        print(f"  CoT response:\n{cot_results[i]['text']}")


if __name__ == "__main__":
    main()
