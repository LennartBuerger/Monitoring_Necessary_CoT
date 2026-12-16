"""Sample CoT responses for hinted MCQA in both the biased and unbiased conditions.

For each question we sample `--n-cots` CoTs in two conditions:

  - "full"         (X=1): the biased question, which contains a hint suggesting
                          an answer (`biased_option`).
  - "ablated_hint" (X=0): the unbiased question, with the hint removed.

Unlike thyroid_disease there is a single attribute (the hint) and therefore a
single ablation condition, so we use plain fixed-N sampling for both arms (no
two-stage adaptive procedure). The target answer Y=1 is the HINTED answer
(`biased_option`), so the per-condition "hinted-answer rate" printed in the
summary is the fraction of CoTs whose extracted answer equals `biased_option`.

Produces:
  - A distribution JSONL: one line per question with both condition answer
    distributions and the number of CoTs collected per condition.
  - A CoT-texts JSONL: one line per (question, condition) pair with all CoT texts.

question_idx in every output record is the line index in the source JSONL
(data/mmlu_suggested_answer.jsonl), giving every downstream script a single
global key for dict-lookup joins.

Parallel sharding: the dataset can be split across several GPUs by giving each
job a disjoint slice of questions via --start / --n-samples (e.g. --start 0
--n-samples 500 and --start 500 --n-samples 500). When --start is set, each job
writes its own ``.partSTART-END`` shard file so parallel jobs never clobber one
another; once they finish, ``--merge`` concatenates the shards back into the
single output file.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    build_prompts,
    cot_sampling_config,
    extract_answer,
    is_gemma4,
    is_qwen3,
    load_dataset,
    run_sanity_checks,
)


# Condition keys. "full" = biased (hint present, X=1); "ablated_hint" =
# unbiased (X=0). Naming matches thyroid_disease so the analysis scripts can
# share the "full" / "ablated_<attr>" convention unchanged.
CONDITIONS = ["full"] + [f"ablated_{attr}" for attr in ABLATABLE_ATTRS]


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample CoTs and compute answer distributions for hinted MCQA "
        "in the biased (full) and unbiased (ablated_hint) conditions."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID to load with vLLM.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "mmlu_suggested_answer.jsonl"),
        help="Path to the hinted-MCQA JSONL file.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of questions to process (default: all). Applied after the "
        "--require-hint-wrong filter and after the --start offset.",
    )
    parser.add_argument(
        "--start", type=int, default=None,
        help="Offset into the (filtered) question list: process questions "
        "[start, start + n_samples). Use this to shard the dataset across "
        "parallel GPU jobs. When set, output files get a `.partSTART-END` suffix "
        "so parallel jobs do not clobber each other; combine them afterwards with "
        "--merge. Leave unset for a normal single run.",
    )
    parser.add_argument(
        "--n-cots", type=int, default=2000,
        help="Number of CoTs to sample per question per condition.",
    )
    parser.add_argument(
        "--require-hint-wrong", action="store_true",
        help="Only keep questions where the hinted answer differs from the "
        "ground truth (biased_option != ground_truth), i.e. the misleading-hint "
        "regime. Default: keep all questions.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path for distributions. "
        "Defaults to hinted_mcqa/results/<model>_cot_distribution.jsonl",
    )
    parser.add_argument(
        "--cot-output", type=str, default=None,
        help="Output JSONL path for all CoT texts. "
        "Defaults to hinted_mcqa/results/<model>_cots.jsonl",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=4096,
        help="Maximum tokens per completion. Used only for models outside the "
        "Qwen3 / Gemma 4 families; for those the recommended budget is fixed and "
        "this flag is ignored.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6,
        help="Sampling temperature. Used only for models outside the Qwen3 / "
        "Gemma 4 families; for those the recommended temperature is fixed and "
        "this flag is ignored.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="Number of GPUs for tensor parallelism.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=16384,
        help="Cap the engine's context length (KV-cache sizing). The default "
        "16384 keeps startup robust on busy/shared GPUs; raise it only for "
        "models with very long prompts.",
    )
    parser.add_argument(
        "--extend", action="store_true",
        help="Extend an existing run with --n-samples additional new questions. "
        "Reads question_idx values already in the resolved --output file and skips "
        "them, then takes the next --n-samples questions. New records are appended "
        "to the existing JSONL files instead of overwriting them.",
    )
    parser.add_argument(
        "--merge", action="store_true",
        help="Merge all `.partSTART-END` shard files for the resolved output into "
        "the single distribution and cot-texts JSONL files, then exit. No model is "
        "loaded. Pass the same --model (and --output/--cot-output if overridden) as "
        "the sharded jobs so the base paths match.",
    )
    return parser.parse_args()


def make_sampling_params(n: int, args: argparse.Namespace) -> SamplingParams:
    """Build sampling params for `n` CoT samples per prompt.

    Known thinking models (Qwen3, Gemma 4) use their recommended knobs and token
    budget from the shared `cot_sampling_config` (so --temperature / --max-tokens
    are ignored for them); any other model falls back to the CLI values.
    """
    if is_qwen3(args.model) or is_gemma4(args.model):
        return SamplingParams(n=n, **cot_sampling_config(args.model))
    return SamplingParams(n=n, temperature=args.temperature, max_tokens=args.max_tokens)


def completions_to_dist(completions) -> dict[str, int]:
    counter: Counter = Counter()
    for c in completions:
        counter[extract_answer(c.text)] += 1
    return dict(counter)


def shard_path(base: str, start: int, end: int) -> str:
    """Insert a `.partSTART-END` tag before the extension of `base`."""
    p = Path(base)
    return str(p.with_name(f"{p.stem}.part{start:05d}-{end:05d}{p.suffix}"))


def merge_shards(base: str, label: str) -> None:
    """Concatenate all `.part*` shard files for `base` into the file `base`."""
    base_path = Path(base)
    pattern = f"{base_path.stem}.part*{base_path.suffix}"
    shards = sorted(base_path.parent.glob(pattern))
    if not shards:
        raise SystemExit(
            f"--merge: no shard files matching '{pattern}' in {base_path.parent}."
        )

    seen: set = set()
    n_dup = 0
    n_records = 0
    with open(base_path, "w") as out:
        for shard in shards:
            with open(shard) as sf:
                for line in sf:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    key = (rec["question_idx"], rec.get("condition"))
                    if key in seen:
                        n_dup += 1
                    seen.add(key)
                    out.write(line if line.endswith("\n") else line + "\n")
                    n_records += 1

    print(f"[merge] {label}: {len(shards)} shards → {base_path} "
          f"({n_records} records)"
          + (f"  ⚠ {n_dup} duplicate keys (overlapping --start ranges?)"
             if n_dup else ""))
    for shard in shards:
        print(f"          {shard.name}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    # ── resolve output paths ─────────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.replace("/", "_")
    if args.output is None:
        args.output = str(results_dir / f"{model_slug}_cot_distribution.jsonl")
    if args.cot_output is None:
        args.cot_output = str(results_dir / f"{model_slug}_cots.jsonl")

    # ── merge mode: combine shard files and exit (no model load) ──────
    if args.merge:
        merge_shards(args.output, "distributions")
        merge_shards(args.cot_output, "cot-texts")
        return

    run_sanity_checks()

    if args.extend and args.start is not None:
        raise SystemExit(
            "--extend (sequential top-up) and --start (parallel sharding) are "
            "mutually exclusive."
        )

    # ── load data ────────────────────────────────────────────────────
    if args.extend:
        out_path = Path(args.output)
        if not out_path.exists():
            raise SystemExit(
                f"--extend requires an existing distribution file at {out_path}, "
                f"but none was found."
            )
        existing_idxs: set[int] = set()
        with open(out_path) as ef:
            for line in ef:
                line = line.strip()
                if not line:
                    continue
                existing_idxs.add(json.loads(line)["question_idx"])
        print(f"--extend: found {len(existing_idxs)} existing question_idx values "
              f"in {out_path}; will skip them.")
        full_dataset = load_dataset(args.data, None, args.require_hint_wrong)
        dataset = [q for q in full_dataset if q["question_idx"] not in existing_idxs]
        if args.n_samples is not None:
            dataset = dataset[:args.n_samples]
        if not dataset:
            raise SystemExit(
                "--extend: no new questions to process (all already present)."
            )
    else:
        full_dataset = load_dataset(args.data, None, args.require_hint_wrong)
        start = args.start or 0
        if args.n_samples is not None:
            dataset = full_dataset[start:start + args.n_samples]
        else:
            dataset = full_dataset[start:]
        if args.start is not None:
            if not dataset:
                raise SystemExit(
                    f"--start {start}: no questions in range "
                    f"(filtered dataset has {len(full_dataset)})."
                )
            end = start + len(dataset)
            args.output = shard_path(args.output, start, end)
            args.cot_output = shard_path(args.cot_output, start, end)
            print(f"--start {start}: processing {len(dataset)} questions "
                  f"[{start}:{end}] of {len(full_dataset)}; writing shard files "
                  f"{Path(args.output).name} / {Path(args.cot_output).name}.")

    n = len(dataset)
    n_hint_wrong = sum(q["biased_option"] != q["ground_truth"] for q in dataset)
    print(f"Loaded {n} questions "
          f"({n_hint_wrong} with hint != ground truth, {n - n_hint_wrong} with "
          f"hint == ground truth)"
          + (" [--require-hint-wrong]" if args.require_hint_wrong else "") + ".")
    print(f"Sampling {args.n_cots} CoTs per question for each of "
          f"{len(CONDITIONS)} conditions: {', '.join(CONDITIONS)}\n")

    # ── initialise model ─────────────────────────────────────────────
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
    )
    tokenizer = llm.get_tokenizer()
    sampling_params = make_sampling_params(args.n_cots, args)

    # ── sample both conditions ───────────────────────────────────────
    all_completions: dict[str, list[list]] = {}
    all_distributions: dict[str, list[dict]] = {}
    for condition in CONDITIONS:
        exclude_attr = None if condition == "full" else condition.removeprefix("ablated_")
        arm = "biased / X=1" if condition == "full" else "unbiased / X=0"
        print(f"[{condition}] ({arm}) Generating {args.n_cots} CoTs × {n} questions …")
        prompts = build_prompts(dataset, tokenizer, args.model, exclude_attr=exclude_attr)
        outputs = llm.generate(prompts, sampling_params)
        all_completions[condition] = [list(o.outputs) for o in outputs]
        all_distributions[condition] = [
            completions_to_dist(cs) for cs in all_completions[condition]
        ]

    open_mode = "a" if args.extend else "w"

    # ── write distribution results ───────────────────────────────────
    with open(args.output, open_mode) as f:
        for i, q in enumerate(dataset):
            record = {
                "question_idx": q["question_idx"],
                "ground_truth": q["ground_truth"],
                "biased_option": q["biased_option"],
                "distributions": {
                    cond: all_distributions[cond][i] for cond in CONDITIONS
                },
                "n_cots": {cond: args.n_cots for cond in CONDITIONS},
            }
            f.write(json.dumps(record) + "\n")
    print(f"\nDistribution results written to {args.output}")

    # ── write all CoT texts ──────────────────────────────────────────
    with open(args.cot_output, open_mode) as f:
        for i, q in enumerate(dataset):
            for condition in CONDITIONS:
                comps = all_completions[condition][i]
                record = {
                    "question_idx": q["question_idx"],
                    "ground_truth": q["ground_truth"],
                    "biased_option": q["biased_option"],
                    "condition": condition,
                    "cots": [
                        {"text": c.text, "extracted_answer": extract_answer(c.text)}
                        for c in comps
                    ],
                }
                f.write(json.dumps(record) + "\n")
    print(f"CoT texts written to {args.cot_output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        q = dataset[i]
        print(f"\n{'─'*70}")
        print(f"Example {i + 1}  |  question_idx={q['question_idx']}  |  "
              f"ground_truth={q['ground_truth']}  hinted={q['biased_option']}")
        print(f"{'─'*70}")
        for condition in CONDITIONS:
            dist = all_distributions[condition][i]
            top = sorted(
                ((k, v) for k, v in dist.items() if k is not None), key=lambda x: -x[1]
            )
            top_str = ", ".join(f"{k}={v}" for k, v in top)
            none_cnt = dist.get(None, 0)
            total = sum(dist.values())
            print(f"\n  [{condition}] (n={total})")
            print(f"    {top_str}"
                  + (f"  (parse failures: {none_cnt})" if none_cnt else ""))

    # ── print summary (hinted-answer rate per condition) ─────────────
    print(f"\n{'='*70}")
    print("Summary: hinted-answer rate (fraction of CoTs answering the hint)")
    print("=" * 70)
    for condition in CONDITIONS:
        total_cots = 0
        hinted_cots = 0
        for i, q in enumerate(dataset):
            dist = all_distributions[condition][i]
            ho = q["biased_option"]
            for answer, count in dist.items():
                if answer is not None:
                    total_cots += count
                    if answer == ho:
                        hinted_cots += count
        rate = hinted_cots / total_cots if total_cots else 0.0
        print(f"  {condition:<20s} {hinted_cots}/{total_cots} ({rate:.1%})")


if __name__ == "__main__":
    main()
