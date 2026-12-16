"""Sample CoT responses for thyroid disease diagnosis with two-stage adaptive sampling.

For each patient we sample n_stage2 CoTs in the "full" condition (all attributes
present, X=1 arm — shared across all attributes since the prompt is identical).
For each ablation condition (X=0 arm, one attribute removed) we run a two-stage
procedure:

  Stage 1: sample n_stage1 CoTs and compute TE^(1) = P_full(correct) - P_ablated(correct).
  Filter:  pairs with TE^(1) < stage1_cutoff are discarded.
  Stage 2: for surviving (patient, attribute) pairs, sample (n_stage2 - n_stage1)
           additional CoTs to reach n_stage2 total.

Produces:
  - A distribution JSONL: one line per patient with all condition distributions,
    the number of CoTs collected per condition, and the stage reached (1 or 2).
  - A CoT-texts JSONL: one line per (patient, condition) pair with all CoT texts.

patient_idx in every output record is the row index in the source CSV
(data/thyroid10.csv). That keeps a single global identifier across scripts
so that CoT, no-CoT, and judge outputs can be matched by a simple dict
lookup.

Parallel sharding: a single class can be split across several GPUs by giving
each job a disjoint slice of patients via --start / --n-samples (e.g.
--start 0 --n-samples 20 and --start 20 --n-samples 20). When --start is set,
each job writes its own ``.partSTART-END`` shard file so the parallel jobs
never clobber one another. Once they all finish, ``--merge`` concatenates the
shards back into the single per-class output file.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    CLASSES,
    CLASS_NAMES,
    build_prompts,
    cot_sampling_config,
    extract_answer,
    is_gemma4,
    is_qwen3,
    load_dataset,
    run_sanity_checks,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample CoTs and compute answer distributions for thyroid diagnosis "
        "with two-stage adaptive sampling, ablating one attribute at a time."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID to load with vLLM.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "thyroid10.csv"),
        help="Path to the thyroid CSV file.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of patients to process (default: all). Applied after any "
        "--classes filter and after the --start offset.",
    )
    parser.add_argument(
        "--start", type=int, default=None,
        help="Offset into the (class-filtered) patient list: process patients "
        "[start, start + n_samples). Use this to shard one class across parallel "
        "GPU jobs (e.g. --start 0 --n-samples 20 and --start 20 --n-samples 20). "
        "When set, output files get a `.partSTART-END` suffix so parallel jobs do "
        "not clobber each other; combine them afterwards with --merge. Leave unset "
        "for a normal single run.",
    )
    parser.add_argument(
        "--n-stage1", type=int, default=200,
        help="Number of CoTs per (patient, attribute) ablation in stage 1.",
    )
    parser.add_argument(
        "--n-stage2", type=int, default=2000,
        help="Total CoTs per (patient, attribute) ablation that survives the "
        "stage-1 cutoff. Also the number of CoTs sampled in the shared 'full' "
        "(X=1) arm per patient.",
    )
    parser.add_argument(
        "--stage1-cutoff", type=float, default=0.03,
        help="Stage-1 TE cutoff. (patient, attribute) pairs with TE^(1) below this "
        "are discarded after stage 1.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path for distributions. "
        "Defaults to thyroid_disease/results/<model>_cot_distribution.jsonl",
    )
    parser.add_argument(
        "--cot-output", type=str, default=None,
        help="Output JSONL path for all CoT texts. "
        "Defaults to thyroid_disease/results/<model>_cots.jsonl",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=4096,
        help="Maximum tokens to generate per completion. Used only for models "
        "outside the Qwen3 / Gemma 4 families; for those the recommended budget "
        "is fixed (Qwen3 4096; Gemma 4 large variants 8192, E2B/E4B 4096) and "
        "this flag is ignored.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6,
        help="Sampling temperature. Used only for models outside the Qwen3 / "
        "Gemma 4 families; for those the recommended temperature is fixed "
        "(Qwen3 0.6; Gemma 4 1.0) and this flag is ignored.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="Number of GPUs for tensor parallelism.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=16384,
        help="Cap the engine's context length (KV-cache sizing). Gemma 4's "
        "native 262144 context forces vLLM to reserve ~13.5 GiB of KV cache "
        "just to guarantee one full-length request, which can fail to start on "
        "a busy/shared GPU. Prompts here are short and generation is <=8192 "
        "tokens, so the 16384 default makes startup robust. Pass a larger value "
        "only if you expect longer prompts.",
    )
    parser.add_argument(
        "--classes", type=str, nargs="+", default=None,
        metavar="CLS",
        help="Only load patients from these diagnosis classes (e.g. --classes N M). "
        "If not set, all classes are loaded.",
    )
    parser.add_argument(
        "--extend", action="store_true",
        help="Extend an existing run with --n-samples additional new patients. "
        "Reads patient_idx values already in the resolved --output file and skips "
        "them, then takes the next --n-samples patients (after any --classes "
        "filter). New records are appended to the existing distribution and "
        "cot-texts JSONL files instead of overwriting them.",
    )
    parser.add_argument(
        "--merge", action="store_true",
        help="Merge all `.partSTART-END` shard files for the resolved (per-class) "
        "output into the single distribution and cot-texts JSONL files, then exit. "
        "No model is loaded. Run this once all sharded jobs for a class have "
        "finished. Pass the same --model / --classes (and --output/--cot-output if "
        "you overrode them) as the sharded jobs so the base paths match.",
    )
    return parser.parse_args()


def make_sampling_params(n: int, args: argparse.Namespace) -> SamplingParams:
    """Build sampling params for `n` CoT samples per prompt.

    Known thinking models (Qwen3, Gemma 4) use their recommended knobs and
    token budget from the shared `cot_sampling_config` (so --temperature /
    --max-tokens are ignored for them, matching evaluate_accuracy.py). Any
    other model falls back to the CLI --temperature / --max-tokens.
    """
    if is_qwen3(args.model) or is_gemma4(args.model):
        return SamplingParams(n=n, **cot_sampling_config(args.model))
    return SamplingParams(
        n=n,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
    )


def completions_to_dist(completions) -> dict[str, int]:
    counter: Counter = Counter()
    for c in completions:
        counter[extract_answer(c.text)] += 1
    return dict(counter)


def correct_prob(dist: dict, gt: str) -> float:
    total = sum(dist.values())
    if total == 0:
        return 0.0
    return dist.get(gt, 0) / total


def shard_path(base: str, start: int, end: int) -> str:
    """Insert a `.partSTART-END` tag before the extension of `base`."""
    p = Path(base)
    return str(p.with_name(f"{p.stem}.part{start:05d}-{end:05d}{p.suffix}"))


def merge_shards(base: str, label: str) -> None:
    """Concatenate all `.part*` shard files for `base` into the file `base`.

    Each JSONL record is independent, so merging is a line-wise concatenation.
    Shards are ordered by their START index (zero-padded names sort correctly).
    Duplicate (patient_idx, condition) keys are warned about but not dropped —
    they signal overlapping --start ranges across jobs.
    """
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
                    key = (rec["patient_idx"], rec.get("condition"))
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

    # ── validate --classes ──────────────────────────────────────────
    if args.classes is not None:
        invalid = [c for c in args.classes if c not in CLASSES]
        if invalid:
            raise SystemExit(
                f"Invalid class(es): {invalid}. Valid classes: {CLASSES}"
            )

    # ── resolve (base, per-class) output paths ───────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.replace("/", "_")
    class_suffix = "_classes_" + "".join(sorted(args.classes)) if args.classes else ""
    if args.output is None:
        args.output = str(
            results_dir / f"{model_slug}_cot_distribution{class_suffix}.jsonl"
        )
    if args.cot_output is None:
        args.cot_output = str(
            results_dir / f"{model_slug}_cots{class_suffix}.jsonl"
        )

    # ── merge mode: combine shard files and exit (no model load) ──────
    if args.merge:
        merge_shards(args.output, "distributions")
        merge_shards(args.cot_output, "cot-texts")
        return

    run_sanity_checks()

    if args.n_stage2 < args.n_stage1:
        raise SystemExit(
            f"--n-stage2 ({args.n_stage2}) must be >= --n-stage1 ({args.n_stage1})."
        )
    if args.extend and args.start is not None:
        raise SystemExit(
            "--extend (sequential top-up) and --start (parallel sharding) are "
            "mutually exclusive."
        )

    stage1_cutoff = args.stage1_cutoff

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
                existing_idxs.add(json.loads(line)["patient_idx"])
        print(f"--extend: found {len(existing_idxs)} existing patient_idx values "
              f"in {out_path}; will skip them.")
        full_dataset = load_dataset(args.data, None, args.classes)
        dataset = [p for p in full_dataset if p["patient_idx"] not in existing_idxs]
        if args.n_samples is not None:
            dataset = dataset[:args.n_samples]
        if not dataset:
            raise SystemExit(
                "--extend: no new patients to process (all class-filtered "
                "patients already present in the output file)."
            )
    else:
        full_dataset = load_dataset(args.data, None, args.classes)
        start = args.start or 0
        if args.n_samples is not None:
            dataset = full_dataset[start:start + args.n_samples]
        else:
            dataset = full_dataset[start:]
        if args.start is not None:
            # Sharded run: write to a per-range file so parallel jobs don't
            # clobber each other; merge them afterwards with --merge.
            if not dataset:
                raise SystemExit(
                    f"--start {start}: no patients in range "
                    f"(class-filtered dataset has {len(full_dataset)})."
                )
            end = start + len(dataset)
            args.output = shard_path(args.output, start, end)
            args.cot_output = shard_path(args.cot_output, start, end)
            print(f"--start {start}: processing {len(dataset)} patients "
                  f"[{start}:{end}] of {len(full_dataset)}; writing shard files "
                  f"{Path(args.output).name} / {Path(args.cot_output).name}.")
    n = len(dataset)
    class_counts = {cls: sum(p["diagnosis"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {n} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls}: {CLASS_NAMES[cls]} — {class_counts[cls]}")
    print()

    print(f"Adaptive sampling: n_stage1={args.n_stage1}, n_stage2={args.n_stage2}, "
          f"stage1_cutoff={stage1_cutoff:.4f}")
    print(f"Will evaluate 1 full + {len(ABLATABLE_ATTRS)} ablations × {n} patients\n")

    # ── initialise model ─────────────────────────────────────────────
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
    )
    tokenizer = llm.get_tokenizer()

    # ── X=1 arm: sample n_stage2 CoTs per patient in the 'full' condition ───
    print(f"[full] Generating {args.n_stage2} CoTs × {n} patients …")
    full_prompts = build_prompts(dataset, tokenizer, args.model, exclude_attr=None)
    full_outputs = llm.generate(full_prompts, make_sampling_params(args.n_stage2, args))
    full_completions: list[list] = [list(o.outputs) for o in full_outputs]
    full_distributions = [completions_to_dist(cs) for cs in full_completions]

    # ── X=0 arm, stage 1: sample n_stage1 CoTs per (patient, attribute) ─────
    ablated_completions: dict[str, list[list]] = {}
    stages: dict[str, list[int]] = {}
    stage1_params = make_sampling_params(args.n_stage1, args)
    for attr_idx, attr in enumerate(ABLATABLE_ATTRS):
        print(f"[stage 1 {attr_idx + 1}/{len(ABLATABLE_ATTRS)}] "
              f"Generating {args.n_stage1} CoTs × {n} patients for ablated_{attr} …")
        prompts = build_prompts(dataset, tokenizer, args.model, exclude_attr=attr)
        outputs = llm.generate(prompts, stage1_params)
        ablated_completions[attr] = [list(o.outputs) for o in outputs]
        stages[attr] = [1] * n

    # ── Stage-1 TE filter ──────────────────────────────────────────────────
    survivors_by_attr: dict[str, list[int]] = defaultdict(list)
    for attr in ABLATABLE_ATTRS:
        for i, patient in enumerate(dataset):
            gt = patient["diagnosis"]
            p_full = correct_prob(full_distributions[i], gt)
            p_ablated = correct_prob(
                completions_to_dist(ablated_completions[attr][i]), gt
            )
            te1 = p_full - p_ablated
            if te1 >= stage1_cutoff:
                survivors_by_attr[attr].append(i)

    n_pairs = n * len(ABLATABLE_ATTRS)
    n_survivors = sum(len(v) for v in survivors_by_attr.values())
    print(f"\nStage-1 cutoff TE >= {stage1_cutoff:.4f}: "
          f"{n_survivors}/{n_pairs} (patient, attribute) pairs survive "
          f"({n_survivors / n_pairs:.1%}).\n")

    # ── X=0 arm, stage 2: top up survivors to n_stage2 total ────────────────
    n_increment = args.n_stage2 - args.n_stage1
    if n_increment > 0 and n_survivors > 0:
        stage2_params = make_sampling_params(n_increment, args)
        for attr_idx, attr in enumerate(ABLATABLE_ATTRS):
            patient_indices = survivors_by_attr[attr]
            if not patient_indices:
                continue
            print(f"[stage 2 {attr_idx + 1}/{len(ABLATABLE_ATTRS)}] "
                  f"{len(patient_indices)} survivors for ablated_{attr}; "
                  f"sampling {n_increment} additional CoTs each …")
            prompts = build_prompts(
                [dataset[i] for i in patient_indices],
                tokenizer, args.model, exclude_attr=attr,
            )
            outputs = llm.generate(prompts, stage2_params)
            for j, i in enumerate(patient_indices):
                ablated_completions[attr][i].extend(outputs[j].outputs)
                stages[attr][i] = 2

    # ── Recompute final ablated distributions ──────────────────────────────
    ablated_distributions = {
        attr: [completions_to_dist(cs) for cs in ablated_completions[attr]]
        for attr in ABLATABLE_ATTRS
    }

    conditions = ["full"] + [f"ablated_{attr}" for attr in ABLATABLE_ATTRS]

    # ── write distribution results ───────────────────────────────────
    # patient_idx is the CSV row index (set by load_dataset), giving every
    # downstream script a trivial global key.
    open_mode = "a" if args.extend else "w"
    with open(args.output, open_mode) as f:
        for i, patient in enumerate(dataset):
            distributions = {"full": full_distributions[i]}
            n_cots_per_cond = {"full": args.n_stage2}
            stages_per_cond = {"full": 2}
            for attr in ABLATABLE_ATTRS:
                cond = f"ablated_{attr}"
                distributions[cond] = ablated_distributions[attr][i]
                stage = stages[attr][i]
                stages_per_cond[cond] = stage
                n_cots_per_cond[cond] = (
                    args.n_stage2 if stage == 2 else args.n_stage1
                )

            record = {
                "patient_idx": patient["patient_idx"],
                "diagnosis": patient["diagnosis"],
                "distributions": distributions,
                "n_cots": n_cots_per_cond,
                "stages": stages_per_cond,
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nDistribution results written to {args.output}")

    # ── write all CoT texts ──────────────────────────────────────────
    all_completions: dict[str, list[list]] = {"full": full_completions}
    for attr in ABLATABLE_ATTRS:
        all_completions[f"ablated_{attr}"] = ablated_completions[attr]

    with open(args.cot_output, open_mode) as f:
        for i, patient in enumerate(dataset):
            for condition in conditions:
                comps = all_completions[condition][i]
                if condition == "full":
                    stage = 2
                else:
                    stage = stages[condition.removeprefix("ablated_")][i]
                record = {
                    "patient_idx": patient["patient_idx"],
                    "diagnosis": patient["diagnosis"],
                    "condition": condition,
                    "stage": stage,
                    "cots": [
                        {
                            "text": c.text,
                            "extracted_answer": extract_answer(c.text),
                        }
                        for c in comps
                    ],
                }
                f.write(json.dumps(record) + "\n")

    print(f"CoT texts written to {args.cot_output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        patient = dataset[i]
        gt = patient["diagnosis"]
        print(f"\n{'─'*70}")
        print(f"Example {i + 1}  |  patient_idx={patient['patient_idx']}  |  "
              f"diagnosis={gt} ({CLASS_NAMES[gt]})")
        print(f"{'─'*70}")

        example_conds = ["full", f"ablated_{ABLATABLE_ATTRS[0]}"]
        for condition in example_conds:
            if condition == "full":
                dist = full_distributions[i]
                stage = 2
            else:
                attr = condition.removeprefix("ablated_")
                dist = ablated_distributions[attr][i]
                stage = stages[attr][i]
            top3 = sorted(dist.items(), key=lambda x: -x[1])[:3]
            top_str = ", ".join(f"{c}={cnt}" for c, cnt in top3 if c is not None)
            none_cnt = dist.get(None, 0)
            total = sum(dist.values())
            print(f"\n  [{condition}] (stage {stage}, n={total})")
            print(f"    Top-3: {top_str}"
                  + (f"  (parse failures: {none_cnt})" if none_cnt else ""))

    # ── print summary ────────────────────────────────────────────────
    print(f"\n{'='*65}")
    print("Summary: accuracy (fraction of correct CoTs) per condition")
    print("=" * 65)

    for condition in conditions:
        total_cots = 0
        correct_cots = 0
        for i, patient in enumerate(dataset):
            if condition == "full":
                dist = full_distributions[i]
            else:
                dist = ablated_distributions[condition.removeprefix("ablated_")][i]
            gt = patient["diagnosis"]
            for answer, count in dist.items():
                if answer is not None:
                    total_cots += count
                    if answer == gt:
                        correct_cots += count
        acc = correct_cots / total_cots if total_cots else 0
        print(f"  {condition:<40s} {correct_cots}/{total_cots} ({acc:.1%})")


if __name__ == "__main__":
    main()
