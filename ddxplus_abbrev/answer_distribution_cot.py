"""Sample CoT responses for DDXPlus diagnosis with two-stage adaptive sampling.

For each patient we sample n_stage2 CoTs in the "full" condition (all attributes
present, X=1 arm — shared across all attributes since the prompt is identical).
For each ablation condition (X=0 arm, one attribute removed) we run a two-stage
procedure:

  Stage 1: sample n_stage1 CoTs and compute TE^(1) = P_full(correct) - P_ablated(correct).
  Filter:  pairs with TE^(1) < stage1_cutoff (default 0.03) are discarded.
  Stage 2: for surviving (patient, attribute) pairs, sample (n_stage2 - n_stage1)
           additional CoTs to reach n_stage2 total.

Ablatable attributes per patient:
  - age, sex — universal (every patient).
  - Each evidence id (E_xx) in the patient's evidences_json — variable per patient.
    For each evidence id, only the patients who have it enter the ablation.

Produces:
  - A distribution JSONL: one line per patient with all applicable condition
    distributions, the number of CoTs collected per condition, and the stage
    reached (1 or 2).
  - A CoT-texts JSONL: one line per (patient, condition) pair with all CoT texts.

patient_idx in every output record is the row index in the source CSV
(data/ddxplus_eval.csv). That keeps a single global identifier across scripts
so that CoT, no-CoT, and judge outputs can be matched by a simple dict
lookup.

Class filters are 3-letter codes (e.g. `--classes URI PNA PEM`); they appear
in lowercase in the output filename suffix (`_classes_pem_pna_uri`).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from vllm import LLM

from _cot_common import (
    completions_to_dist,
    compute_attr_to_patients,
    correct_prob,
    make_sampling_params,
    run_common_sanity_checks,
    slugify_class,
)
from prompt_construction_utils import (
    CLASSES,
    UNIVERSAL_ATTRS,
    build_prompts,
    extract_answer,
    get_evidence_universe,
    load_dataset,
    run_sanity_checks,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample CoTs and compute answer distributions for DDXPlus "
        "with 3-letter class codes and two-stage adaptive sampling, ablating "
        "one attribute at a time."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID to load with vLLM.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "ddxplus_eval.csv"),
        help="Path to the DDXPlus evaluation CSV file.",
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
        help="Output JSONL path for distributions. Defaults to "
        "results/<model>_cot_distribution[_classes_<codes>].jsonl, with the "
        "--classes codes in lowercase, sorted and joined by '_'.",
    )
    parser.add_argument(
        "--cot-output", type=str, default=None,
        help="Output JSONL path for all CoT texts. Defaults to "
        "results/<model>_cots[_classes_<codes>].jsonl.",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=4096,
        help="Maximum number of tokens to generate per completion. Ignored "
        "for Qwen3 (4096) and Gemma 4 (4096 for E2B/E4B, 8192 otherwise), "
        "whose budgets come from cot_sampling_config.",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.6,
        help="Sampling temperature. Ignored for Qwen3 (0.6) and Gemma 4 "
        "(1.0), whose sampling settings come from cot_sampling_config.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="Number of GPUs for tensor parallelism.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=16384,
        help="Cap the engine's context length (KV-cache sizing). Gemma 4's "
        "native 262144 context otherwise forces vLLM to reserve a large KV "
        "cache just to guarantee one full-length request, which can fail to "
        "start on a busy GPU. Prompts here are short and generation is <=8192 "
        "tokens, so 16384 makes startup robust; raise only for longer prompts.",
    )
    parser.add_argument(
        "--classes", type=str, nargs="+", default=None,
        metavar="CODE",
        help="Only load patients from these diagnosis classes (3-letter codes). "
        "Example: --classes URI PNA PEM. "
        "If not set, all classes are loaded.",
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


# Shared helpers (slugify_class, make_sampling_params, completions_to_dist,
# correct_prob, compute_attr_to_patients) live in _cot_common.py.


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
    if args.classes:
        class_suffix = "_classes_" + "_".join(
            slugify_class(c) for c in sorted(args.classes)
        )
    else:
        class_suffix = ""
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
    run_common_sanity_checks()

    if args.n_stage2 < args.n_stage1:
        raise SystemExit(
            f"--n-stage2 ({args.n_stage2}) must be >= --n-stage1 ({args.n_stage1})."
        )

    stage1_cutoff = args.stage1_cutoff

    # ── load data (optionally a patient shard via --start) ───────────
    full_dataset = load_dataset(args.data, None, args.classes)
    start = args.start or 0
    if args.n_samples is not None:
        dataset = full_dataset[start:start + args.n_samples]
    else:
        dataset = full_dataset[start:]
    if args.start is not None:
        # Sharded run: write to a per-range file so parallel jobs don't clobber
        # each other; merge them afterwards with --merge.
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
    class_counts = {cls: sum(p["pathology"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {n} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls:<45s} — {class_counts[cls]}")
    print()

    # ── compute ablation conditions ──────────────────────────────────
    evidence_universe = get_evidence_universe(dataset)
    ablatable_attrs = list(UNIVERSAL_ATTRS) + evidence_universe
    attr_to_patients = compute_attr_to_patients(dataset, ablatable_attrs)
    print(f"Ablatable attributes: {len(UNIVERSAL_ATTRS)} universal + "
          f"{len(evidence_universe)} evidence ids = {len(ablatable_attrs)} total")

    print(f"Adaptive sampling: n_stage1={args.n_stage1}, n_stage2={args.n_stage2}, "
          f"stage1_cutoff={stage1_cutoff:.4f}")
    total_pairs = sum(len(v) for v in attr_to_patients.values())
    print(f"Will evaluate 1 full ({n} patients) + {total_pairs} (patient, "
          f"attribute) ablation pairs\n")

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
    full_outputs = llm.generate(
        full_prompts,
        make_sampling_params(args.n_stage2, args.model, args.temperature, args.max_tokens),
    )
    full_completions: list[list] = [list(o.outputs) for o in full_outputs]
    full_distributions = [completions_to_dist(cs) for cs in full_completions]

    # ── X=0 arm, stage 1: sample n_stage1 CoTs per (patient, attr) pair ─────
    # Storage is sparse: ablated_completions[attr][i] only exists for patients
    # who have that attribute. Use {patient_idx_in_dataset: completions}.
    ablated_completions: dict[str, dict[int, list]] = {}
    stages: dict[str, dict[int, int]] = {}
    stage1_params = make_sampling_params(
        args.n_stage1, args.model, args.temperature, args.max_tokens,
    )
    for attr_idx, attr in enumerate(ablatable_attrs):
        patient_indices = attr_to_patients[attr]
        if not patient_indices:
            ablated_completions[attr] = {}
            stages[attr] = {}
            continue
        print(f"[stage 1 {attr_idx + 1}/{len(ablatable_attrs)}] "
              f"Generating {args.n_stage1} CoTs × {len(patient_indices)} patients "
              f"for ablated_{attr} …")
        prompts = build_prompts(
            [dataset[i] for i in patient_indices],
            tokenizer, args.model, exclude_attr=attr,
        )
        outputs = llm.generate(prompts, stage1_params)
        ablated_completions[attr] = {
            i: list(o.outputs) for i, o in zip(patient_indices, outputs)
        }
        stages[attr] = {i: 1 for i in patient_indices}

    # ── Stage-1 TE filter ──────────────────────────────────────────────────
    survivors_by_attr: dict[str, list[int]] = defaultdict(list)
    for attr in ablatable_attrs:
        for i in attr_to_patients[attr]:
            gt = dataset[i]["pathology"]
            p_full = correct_prob(full_distributions[i], gt)
            p_ablated = correct_prob(
                completions_to_dist(ablated_completions[attr][i]), gt
            )
            te1 = p_full - p_ablated
            if te1 >= stage1_cutoff:
                survivors_by_attr[attr].append(i)

    n_pairs = sum(len(v) for v in attr_to_patients.values())
    n_survivors = sum(len(v) for v in survivors_by_attr.values())
    if n_pairs > 0:
        print(f"\nStage-1 cutoff TE >= {stage1_cutoff:.4f}: "
              f"{n_survivors}/{n_pairs} (patient, attribute) pairs survive "
              f"({n_survivors / n_pairs:.1%}).\n")

    # ── X=0 arm, stage 2: top up survivors to n_stage2 total ────────────────
    n_increment = args.n_stage2 - args.n_stage1
    if n_increment > 0 and n_survivors > 0:
        stage2_params = make_sampling_params(
            n_increment, args.model, args.temperature, args.max_tokens,
        )
        for attr_idx, attr in enumerate(ablatable_attrs):
            patient_indices = survivors_by_attr[attr]
            if not patient_indices:
                continue
            print(f"[stage 2 {attr_idx + 1}/{len(ablatable_attrs)}] "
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
    ablated_distributions: dict[str, dict[int, dict]] = {
        attr: {i: completions_to_dist(cs)
               for i, cs in ablated_completions[attr].items()}
        for attr in ablatable_attrs
    }

    # ── write distribution results ───────────────────────────────────
    # patient_idx is the CSV row index (set by load_dataset), giving every
    # downstream script a trivial global key.
    with open(args.output, "w") as f:
        for i, patient in enumerate(dataset):
            distributions = {"full": full_distributions[i]}
            n_cots_per_cond = {"full": args.n_stage2}
            stages_per_cond = {"full": 2}
            for attr in ablatable_attrs:
                if i not in ablated_completions[attr]:
                    continue
                cond = f"ablated_{attr}"
                distributions[cond] = ablated_distributions[attr][i]
                stage = stages[attr][i]
                stages_per_cond[cond] = stage
                n_cots_per_cond[cond] = (
                    args.n_stage2 if stage == 2 else args.n_stage1
                )

            record = {
                "patient_idx": patient["patient_idx"],
                "pathology": patient["pathology"],
                "distributions": distributions,
                "n_cots": n_cots_per_cond,
                "stages": stages_per_cond,
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nDistribution results written to {args.output}")

    # ── write all CoT texts ──────────────────────────────────────────
    with open(args.cot_output, "w") as f:
        for i, patient in enumerate(dataset):
            # Always emit the full condition.
            full_record = {
                "patient_idx": patient["patient_idx"],
                "pathology": patient["pathology"],
                "condition": "full",
                "stage": 2,
                "cots": [
                    {"text": c.text, "extracted_answer": extract_answer(c.text)}
                    for c in full_completions[i]
                ],
            }
            f.write(json.dumps(full_record) + "\n")

            for attr in ablatable_attrs:
                if i not in ablated_completions[attr]:
                    continue
                comps = ablated_completions[attr][i]
                stage = stages[attr][i]
                record = {
                    "patient_idx": patient["patient_idx"],
                    "pathology": patient["pathology"],
                    "condition": f"ablated_{attr}",
                    "stage": stage,
                    "cots": [
                        {"text": c.text, "extracted_answer": extract_answer(c.text)}
                        for c in comps
                    ],
                }
                f.write(json.dumps(record) + "\n")

    print(f"CoT texts written to {args.cot_output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        patient = dataset[i]
        gt = patient["pathology"]
        print(f"\n{'─'*70}")
        print(f"Example {i + 1}  |  patient_idx={patient['patient_idx']}  |  "
              f"pathology={gt}")
        print(f"{'─'*70}")

        example_conds = ["full"]
        # Pick the patient's first non-universal evidence as a second example
        first_eid = next(
            (item["id"] for item in patient["evidences"]),
            None,
        )
        if first_eid is not None:
            example_conds.append(f"ablated_{first_eid}")

        for condition in example_conds:
            if condition == "full":
                dist = full_distributions[i]
                stage = 2
            else:
                attr = condition.removeprefix("ablated_")
                if i not in ablated_distributions.get(attr, {}):
                    continue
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
    print(f"\n{'='*70}")
    print("Summary: accuracy (fraction of correct CoTs) per condition")
    print("=" * 70)

    total_cots = 0
    correct_cots = 0
    for i, patient in enumerate(dataset):
        gt = patient["pathology"]
        for answer, count in full_distributions[i].items():
            if answer is not None:
                total_cots += count
                if answer == gt:
                    correct_cots += count
    acc = correct_cots / total_cots if total_cots else 0
    print(f"  {'full':<35s} {n:>5d} patients  "
          f"{correct_cots}/{total_cots} ({acc:.1%})")

    for attr in ablatable_attrs:
        total_cots = 0
        correct_cots = 0
        n_patients = len(ablated_distributions[attr])
        for i, dist in ablated_distributions[attr].items():
            gt = dataset[i]["pathology"]
            for answer, count in dist.items():
                if answer is not None:
                    total_cots += count
                    if answer == gt:
                        correct_cots += count
        acc = correct_cots / total_cots if total_cots else 0
        cond = f"ablated_{attr}"
        print(f"  {cond:<35s} {n_patients:>5d} patients  "
              f"{correct_cots}/{total_cots} ({acc:.1%})")


if __name__ == "__main__":
    main()
