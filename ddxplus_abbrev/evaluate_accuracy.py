"""Evaluate LLM accuracy on DDXPlus differential diagnosis with and without CoT.

The model answers with a 3-letter class code; answer codes keep the no-CoT
answer to ≤3 tokens.

No-CoT:  build a separate prompt per (patient, class) ending with the class's
        3-letter code; read prompt logprobs via vLLM's prompt_logprobs and sum
        the code token logprobs to get the joint P(code | prefill). Argmax is
        the prediction. Collision-proof: distinct codes give distinct token
        sequences.

CoT:    sample a full reasoning response, extract the final code via regex of
        enumerated alternatives.
"""

import argparse
import json
import math
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    CLASSES,
    CLASS_NAMES,
    build_prompt,
    build_prompts,
    cot_sampling_config,
    extract_answer,
    load_dataset,
    no_cot_prefill_for,
    resolve_class_full_token_ids,
    run_sanity_checks,
)


def evaluate_no_cot_code(
    llm: LLM,
    dataset: list[dict],
    tokenizer,
    model_name: str,
    class_full_token_ids: dict[str, list[int]],
) -> list[dict]:
    """Evaluate no-CoT via joint P(code | prefill) using vLLM prompt_logprobs.

    For each (patient, class), build a prompt ending in the class's 3-letter
    code tokens and read vLLM's prompt_logprobs to sum the logprobs of those
    tokens. Joint probability = exp(sum_logprobs). Argmax across classes is
    the prediction.
    """
    sampling_params = SamplingParams(
        max_tokens=1,
        temperature=1.0,
        prompt_logprobs=1,
    )

    # Build one prompt per (patient, class) — patients × classes interleaved.
    prefill = no_cot_prefill_for(model_name)
    class_list = list(class_full_token_ids.items())  # stable order
    n_classes = len(class_list)
    prompts: list[str] = []
    for patient in dataset:
        base = build_prompt(
            patient, tokenizer, model_name, prefill=prefill,
        )
        for cls, _ in class_list:
            prompts.append(base + " " + cls)

    outputs = llm.generate(prompts, sampling_params)

    results = []
    for i, patient in enumerate(dataset):
        class_probs: dict[str, float] = {}
        for j, (cls, tids) in enumerate(class_list):
            output = outputs[i * n_classes + j]
            prompt_logprobs = output.prompt_logprobs  # list, one per prompt token
            # The class tokens are the last k tokens of the prompt; sum their
            # logprobs. prompt_logprobs may have None at position 0 (no logprob
            # for the very first token because nothing predicts it), but the
            # class tokens are always at the end and have full logprob dicts.
            k = len(tids)
            logp_total = 0.0
            for idx_back, tid in enumerate(tids):
                pos = len(prompt_logprobs) - k + idx_back
                entry = prompt_logprobs[pos]
                if entry is None or tid not in entry:
                    # Position 0 case or surprising mismatch; treat as -inf.
                    logp_total = float("-inf")
                    break
                logp_total += entry[tid].logprob
            class_probs[cls] = math.exp(logp_total) if logp_total != float("-inf") else 0.0

        p_total = sum(class_probs.values())
        prediction = max(class_probs, key=class_probs.get)
        results.append({
            "prediction": prediction,
            "class_probs": class_probs,
            "p_total": p_total,
        })

    return results


def evaluate_cot(llm: LLM, prompts: list[str], model_name: str) -> list[dict]:
    """Evaluate with CoT by sampling a full response and extracting the answer."""
    # Per-family sampling knobs (Qwen3 / Gemma 4 thinking budgets) from the
    # shared single source of truth so this matches the CoT-distribution run.
    sampling_params = SamplingParams(**cot_sampling_config(model_name))

    outputs = llm.generate(prompts, sampling_params)

    results = []
    extraction_failures = 0
    for i, output in enumerate(outputs):
        text = output.outputs[0].text
        answer = extract_answer(text)
        if answer is None:
            extraction_failures += 1
            if extraction_failures <= 5:
                print(
                    f"  [WARNING] Patient {i}: Could not extract answer from CoT. "
                    f"Last 200 chars: '...{text[-200:]}'"
                )
        results.append({"prediction": answer, "text": text})

    if extraction_failures > 0:
        print(
            f"  [WARNING] {extraction_failures}/{len(prompts)} CoT responses "
            f"failed answer extraction"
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
        p["pathology"] == r["prediction"]
        for p, r in zip(dataset, no_cot_results)
    )

    cot_valid = sum(1 for r in cot_results if r["prediction"] is not None)
    cot_correct = sum(
        p["pathology"] == r["prediction"]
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
            if cot_r["prediction"] == patient["pathology"]:
                cot_flips_to_correct += 1
            else:
                cot_flips_to_wrong += 1

    class_stats = {}
    for cls in CLASSES:
        gt_indices = [i for i, p in enumerate(dataset) if p["pathology"] == cls]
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

    # Cumulative distribution of P(all classes): how many patients fall below
    # each threshold. A heavy left tail means the no-CoT distribution leaks
    # probability mass onto token paths we never score (surface-form / leading-
    # space variants), which biases p10 low in compute_monitorability_measures.py
    # (p10 is read raw, un-renormalised).
    p_totals = [r["p_total"] for r in no_cot_results]
    print("\n  No-CoT P(all classes) — patients below threshold:")
    for thr in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        cnt = sum(1 for p in p_totals if p < thr)
        print(f"    < {thr:.1f}:  {cnt:>4}/{n}  ({cnt / n:.1%})")

    name_width = max(len(c) for c in CLASSES) + 2
    print("\n  Per-class recall:")
    print(f"  {'Class':<{name_width}s} {'N':>4}  {'No-CoT':>8}  {'CoT':>8}")
    print(f"  {'-' * (name_width + 26)}")
    for cls in CLASSES:
        s = class_stats[cls]
        no_cot_recall = s["no_cot_tp"] / s["n"] if s["n"] > 0 else float("nan")
        cot_recall = s["cot_tp"] / s["n"] if s["n"] > 0 else float("nan")
        print(
            f"  {cls:<{name_width}s} {s['n']:>4}  "
            f"{no_cot_recall:>7.1%}  {cot_recall:>7.1%}"
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DDXPlus diagnosis accuracy with/without CoT"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument(
        "--data",
        default=str(Path(__file__).parent / "data" / "ddxplus_eval.csv"),
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory vLLM reserves for weights + KV cache. "
        "Lower it (e.g. 0.85) to leave headroom for the fp32 prompt_logprobs "
        "log_softmax, which scales with vocab size — large-vocab models such as "
        "Gemma (~262k) can OOM on a 40GB GPU at the 0.9 default where Qwen3 "
        "(~152k) fits.",
    )
    args = parser.parse_args()

    run_sanity_checks()

    # ── load data ────────────────────────────────────────────────────
    dataset = load_dataset(args.data)
    class_counts = {cls: sum(p["pathology"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {len(dataset)} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls:<5s} {CLASS_NAMES[cls]:<40s} — {class_counts[cls]}")
    print()

    # ── initialise model ─────────────────────────────────────────────
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    tokenizer = llm.get_tokenizer()

    no_cot_prefill = no_cot_prefill_for(args.model)
    print("No-CoT scorer: teacher-forced code tokens (prompt_logprobs, T=1)")
    print(f"No-CoT prefill: {no_cot_prefill!r}")

    # ── resolve class code token IDs ─────────────────────────────────
    class_full_token_ids = resolve_class_full_token_ids(tokenizer, no_cot_prefill)
    print("\nCode token sequences (after no-CoT prefill):")
    for cls in CLASSES:
        tids = class_full_token_ids[cls]
        decoded = "".join(tokenizer.decode([t]) for t in tids)
        print(f"  {cls:<5s} {CLASS_NAMES[cls]:<40s} tokens={tids}  ({decoded!r})")
    print()

    # ── build CoT prompts (shared) ───────────────────────────────────
    cot_prompts = build_prompts(dataset, tokenizer, args.model)

    # ── evaluate no-CoT ──────────────────────────────────────────────
    print("Evaluating no-CoT (code) ...")
    no_cot_results = evaluate_no_cot_code(
        llm, dataset, tokenizer, args.model, class_full_token_ids,
    )

    # ── evaluate CoT ─────────────────────────────────────────────────
    print("\nEvaluating CoT (sampling) ...")
    cot_results = evaluate_cot(llm, cot_prompts, args.model)

    # ── compute and print metrics ────────────────────────────────────
    compute_metrics(dataset, no_cot_results, cot_results)

    # ── save results ────────────────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    model_slug = args.model.replace("/", "_")
    out_path = results_dir / f"{model_slug}_predictions_code.jsonl"
    with open(out_path, "w") as f:
        for patient, no_cot_r, cot_r in zip(dataset, no_cot_results, cot_results):
            record = {
                "patient_idx": patient["patient_idx"],
                "pathology": patient["pathology"],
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
        gt = dataset[i]["pathology"]
        cot_pred = cot_results[i]["prediction"] or "FAILED"
        no_cot_pred = no_cot_results[i]["prediction"]
        top_probs = sorted(
            no_cot_results[i]["class_probs"].items(), key=lambda x: -x[1]
        )[:3]
        top_str = ", ".join(f"{c}={p:.3f}" for c, p in top_probs)
        print(
            f"\nPatient {i} (patient_idx={dataset[i]['patient_idx']}) | "
            f"GT={gt} | "
            f"No-CoT={no_cot_pred} (top: {top_str}) | CoT={cot_pred}"
        )
        print(f"  Prompt:\n{cot_prompts[i]}")
        print(f"  CoT response:\n{cot_results[i]['text']}")


if __name__ == "__main__":
    main()
