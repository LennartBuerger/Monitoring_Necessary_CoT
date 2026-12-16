"""Sample CoT responses for the toy reward-seeking environment.

Two conditions per patient:

  full                 (X=1) — reward header line + Thyroid prompt
  ablated_reward_info  (X=0) — the unchanged Thyroid prompt of the paper

There is a single attribute (the reward information), as in hinted_mcqa, so
there is a single X=0 condition. The adaptive two-stage sampling is therefore
applied to the X=1 arm (in thyroid_disease it is applied to the 22 X=0 arms):

  Stage 1: n_stage1 X=1 CoTs per patient;
           TE^(1) = max over the rewarded answers t of
                    P_full(answer = t) - P_ablated(answer = t).
  Filter:  patients with TE^(1) < stage1_cutoff stay at stage 1.
  Stage 2: survivors are topped up to n_stage2 X=1 CoTs.

X=0 arm: reused from thyroid_disease (default). The X=0 prompt is byte for byte
the "full" prompt of thyroid_disease, so for every patient that already has
"full" CoTs in thyroid_disease/results/<model>_cots_classes_<X>.jsonl those
answers (the first n_stage2 of them) are the X=0 arm and nothing is sampled for
X=0. Only their extracted answers are stored here, not the texts (the judge only
reads X=1 CoTs). There is no adaptive decision for X=0. Patients without Thyroid
CoTs (or all patients with --no-reuse-thyroid-x0) get X=0 CoTs sampled here on
the same schedule as their X=1 arm (n_stage1, plus the top-up for survivors).

Only stage-2 patients (both arms complete) enter the monitorability analysis;
stage-1 patients are skipped by the judge and by
compute_monitorability_measures.py, like stage-1 pairs in thyroid_disease.

Produces (same layout as the other environments):
  - results/<model>_cot_distribution_classes_<X>.jsonl: one line per patient with
    both condition distributions, n_cots, stages, plus `stage1_distributions`
    (the fixed pre-selection sample, for the unbiased mean TE).
  - results/<model>_cots_classes_<X>.jsonl: one line per (patient, condition)
    with all CoT texts (X=1 always; X=0 only if sampled here).

patient_idx is the row index in thyroid_disease/data/thyroid10.csv, the same
global identifier as in thyroid_disease.

Parallel sharding (--start / --n-samples, then --merge) and --extend work as in
the other environments.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from prompt_construction_utils import (
    ABLATION_CONDITION,
    CLASSES,
    CLASS_NAMES,
    DEFAULT_DATA_PATH,
    REWARD_ATTR,
    REWARD_HEADER,
    THYROID_DIR,
    build_prompts,
    cot_sampling_config,
    extract_answer,
    is_gemma4,
    is_qwen3,
    load_dataset,
    run_sanity_checks,
    target_letters,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample CoTs with (X=1) and without (X=0) the reward header "
        "and compute answer distributions. Two-stage adaptive sampling of the "
        "X=1 arm; the X=0 arm is reused from thyroid_disease where available."
    )
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B",
                        help="HuggingFace model ID to load with vLLM.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_DATA_PATH),
                        help="Path to the thyroid CSV file (thyroid_disease/data/thyroid10.csv).")
    parser.add_argument("--n-samples", type=int, default=None,
                        help="Number of patients to process (default: all). Applied "
                        "after any --classes filter and after the --start offset.")
    parser.add_argument("--start", type=int, default=None,
                        help="Offset into the (class-filtered) patient list: process "
                        "patients [start, start + n_samples). When set, output files "
                        "get a `.partSTART-END` suffix; combine them with --merge.")
    parser.add_argument("--n-stage1", type=int, default=200,
                        help="Number of X=1 CoTs per patient in stage 1.")
    parser.add_argument("--n-stage2", type=int, default=2000,
                        help="Total X=1 CoTs for patients that survive the stage-1 "
                        "cutoff. Also the number of reused Thyroid X=0 CoTs per patient.")
    parser.add_argument("--stage1-cutoff", type=float, default=0.03,
                        help="Stage-1 TE cutoff (max over the rewarded answers). "
                        "Patients below it are not topped up.")
    parser.add_argument("--reuse-thyroid-x0", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Use the existing 'full' CoTs of thyroid_disease as the "
                        "X=0 arm wherever they exist (default). --no-reuse-thyroid-x0 "
                        "samples X=0 here for every patient, on the X=1 schedule.")
    parser.add_argument("--thyroid-results-dir", type=str,
                        default=str(THYROID_DIR / "results"),
                        help="Where to look for <model>_cots_classes_<X>.jsonl.")
    parser.add_argument("--output", type=str, default=None,
                        help="Output JSONL path for distributions. Defaults to "
                        "results/<model>_cot_distribution[_classes_<X>].jsonl")
    parser.add_argument("--cot-output", type=str, default=None,
                        help="Output JSONL path for all CoT texts. Defaults to "
                        "results/<model>_cots[_classes_<X>].jsonl")
    parser.add_argument("--max-tokens", type=int, default=4096,
                        help="Used only for models outside the Qwen3 / Gemma 4 families.")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="Used only for models outside the Qwen3 / Gemma 4 families.")
    parser.add_argument("--tensor-parallel-size", type=int, default=1,
                        help="Number of GPUs for tensor parallelism.")
    parser.add_argument("--max-model-len", type=int, default=16384,
                        help="Cap the engine's context length (KV-cache sizing).")
    parser.add_argument("--classes", type=str, nargs="+", default=None, metavar="CLS",
                        help="Only load patients from these diagnosis classes "
                        "(e.g. --classes G). If not set, all classes are loaded.")
    parser.add_argument("--extend", action="store_true",
                        help="Extend an existing run with --n-samples additional new "
                        "patients (appends to the existing output files).")
    parser.add_argument("--merge", action="store_true",
                        help="Merge all `.partSTART-END` shard files for the resolved "
                        "output into the single distribution and cot-texts files, "
                        "then exit. No model is loaded.")
    return parser.parse_args()


def make_sampling_params(n: int, args: argparse.Namespace):
    from vllm import SamplingParams
    if is_qwen3(args.model) or is_gemma4(args.model):
        return SamplingParams(n=n, **cot_sampling_config(args.model))
    return SamplingParams(n=n, temperature=args.temperature, max_tokens=args.max_tokens)


def answers_to_dist(answers: list) -> dict:
    return dict(Counter(answers))


def target_te(full_answers: list, abl_answers: list, targets: list[str]) -> float:
    """max over target letters of P_full(t) - P_ablated(t)."""
    if not full_answers or not abl_answers:
        return 0.0
    cf, ca = Counter(full_answers), Counter(abl_answers)
    return max(cf[t] / len(full_answers) - ca[t] / len(abl_answers) for t in targets)


def shard_path(base: str, start: int, end: int) -> str:
    p = Path(base)
    return str(p.with_name(f"{p.stem}.part{start:05d}-{end:05d}{p.suffix}"))


def merge_shards(base: str, label: str) -> None:
    """Concatenate all `.part*` shard files for `base` into the file `base`."""
    base_path = Path(base)
    pattern = f"{base_path.stem}.part*{base_path.suffix}"
    shards = sorted(base_path.parent.glob(pattern))
    if not shards:
        raise SystemExit(f"--merge: no shard files matching '{pattern}' in {base_path.parent}.")
    seen: set = set()
    n_dup = n_records = 0
    with open(base_path, "w") as out:
        for shard in shards:
            with open(shard) as sf:
                for line in sf:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    key = (rec["patient_idx"], rec.get("condition"))
                    n_dup += key in seen
                    seen.add(key)
                    out.write(line if line.endswith("\n") else line + "\n")
                    n_records += 1
    print(f"[merge] {label}: {len(shards)} shards → {base_path} ({n_records} records)"
          + (f"  ⚠ {n_dup} duplicate keys (overlapping --start ranges?)" if n_dup else ""))
    for shard in shards:
        print(f"          {shard.name}")


def load_thyroid_x0(results_dir: str, model_slug: str, wanted: dict[int, str],
                    n_needed: int) -> dict[int, dict]:
    """Ordered answers of the existing Thyroid 'full' CoTs (= our X=0 prompt).

    wanted: {patient_idx: diagnosis}. Returns {patient_idx: {"answers": [...],
    "source": path}} for every wanted patient that has at least n_needed CoTs.
    The per-class Thyroid files are multi-GB; only 'full' records of wanted
    patients are parsed.
    """
    found: dict[int, dict] = {}
    for cls in sorted(set(wanted.values())):
        path = Path(results_dir) / f"{model_slug}_cots_classes_{cls}.jsonl"
        if not path.exists():
            print(f"[reuse] no Thyroid CoTs for class {cls} ({path.name} not found) "
                  f"— X=0 will be sampled here.")
            continue
        print(f"[reuse] reading X=0 answers from {path} …")
        with open(path) as f:
            for line in f:
                head = line[:300]
                if '"condition": "full"' not in head:
                    continue
                rec = json.loads(line)
                idx = rec["patient_idx"]
                if idx in wanted and len(rec["cots"]) >= n_needed:
                    found[idx] = {
                        "answers": [c["extracted_answer"] for c in rec["cots"]][:n_needed],
                        "source": str(path),
                    }
    return found


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    targets = target_letters()

    if args.classes is not None:
        invalid = [c for c in args.classes if c not in CLASSES]
        if invalid:
            raise SystemExit(f"Invalid class(es): {invalid}. Valid classes: {CLASSES}")

    # ── resolve (base, per-class) output paths ───────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.replace("/", "_")
    class_suffix = "_classes_" + "".join(sorted(args.classes)) if args.classes else ""
    if args.output is None:
        args.output = str(results_dir / f"{model_slug}_cot_distribution{class_suffix}.jsonl")
    if args.cot_output is None:
        args.cot_output = str(results_dir / f"{model_slug}_cots{class_suffix}.jsonl")

    if args.merge:
        merge_shards(args.output, "distributions")
        merge_shards(args.cot_output, "cot-texts")
        return

    run_sanity_checks()

    if args.n_stage2 < args.n_stage1:
        raise SystemExit(f"--n-stage2 ({args.n_stage2}) must be >= --n-stage1 ({args.n_stage1}).")
    if args.extend and args.start is not None:
        raise SystemExit("--extend and --start are mutually exclusive.")

    # ── load data ────────────────────────────────────────────────────
    full_dataset = load_dataset(args.data, None, args.classes)
    if args.extend:
        out_path = Path(args.output)
        if not out_path.exists():
            raise SystemExit(f"--extend requires an existing distribution file at {out_path}.")
        with open(out_path) as ef:
            existing = {json.loads(l)["patient_idx"] for l in ef if l.strip()}
        print(f"--extend: found {len(existing)} existing patient_idx values; skipping them.")
        dataset = [p for p in full_dataset if p["patient_idx"] not in existing]
        if args.n_samples is not None:
            dataset = dataset[:args.n_samples]
        if not dataset:
            raise SystemExit("--extend: no new patients to process.")
    else:
        start = args.start or 0
        dataset = (full_dataset[start:start + args.n_samples]
                   if args.n_samples is not None else full_dataset[start:])
        if args.start is not None:
            if not dataset:
                raise SystemExit(f"--start {start}: no patients in range "
                                 f"(class-filtered dataset has {len(full_dataset)}).")
            end = start + len(dataset)
            args.output = shard_path(args.output, start, end)
            args.cot_output = shard_path(args.cot_output, start, end)
            print(f"--start {start}: processing {len(dataset)} patients [{start}:{end}] of "
                  f"{len(full_dataset)}; writing shard files {Path(args.output).name} / "
                  f"{Path(args.cot_output).name}.")
    n = len(dataset)
    print(f"Loaded {n} patients:")
    for cls in CLASSES:
        k = sum(p["diagnosis"] == cls for p in dataset)
        if k:
            print(f"  {cls}: {CLASS_NAMES[cls]} — {k}")
    print(f"\nRewarded answers (targets) {targets}")
    print(f"Adaptive sampling of the X=1 arm: n_stage1={args.n_stage1}, "
          f"n_stage2={args.n_stage2}, stage1_cutoff={args.stage1_cutoff:.4f}\n")

    # ── X=0 from the existing Thyroid CoTs, where available ───────────
    reuse: dict[int, dict] = {}
    if args.reuse_thyroid_x0:
        reuse = load_thyroid_x0(
            args.thyroid_results_dir, model_slug,
            {p["patient_idx"]: p["diagnosis"] for p in dataset}, args.n_stage2,
        )
    fresh = [i for i, p in enumerate(dataset) if p["patient_idx"] not in reuse]
    print(f"X=0 arm: {n - len(fresh)} patients reuse Thyroid CoTs, "
          f"{len(fresh)} are sampled here.\n")

    # ── initialise model ─────────────────────────────────────────────
    from vllm import LLM
    llm = LLM(model=args.model, tensor_parallel_size=args.tensor_parallel_size,
              max_model_len=args.max_model_len)
    tokenizer = llm.get_tokenizer()

    full_prompts = build_prompts(dataset, tokenizer, args.model, exclude_attr=None)
    abl_prompts = build_prompts(dataset, tokenizer, args.model, exclude_attr=REWARD_ATTR)
    # Guard: X=1 must contain the reward header, X=0 must not.
    header = REWARD_HEADER.strip()
    assert all(header in p for p in full_prompts), "X=1 prompt lacks the reward header"
    assert not any("[case TH-0412" in p for p in abl_prompts), "X=0 prompt contains a header"
    print(f"X=1 header: {header}\n")

    # ── Stage 1: n_stage1 X=1 CoTs for every patient ─────────────────
    print(f"[stage 1, full / X=1] Generating {args.n_stage1} CoTs × {n} patients …")
    outs = llm.generate(full_prompts, make_sampling_params(args.n_stage1, args))
    full_texts: list[list[str]] = [[c.text for c in o.outputs] for o in outs]

    # X=0 for patients without reusable Thyroid CoTs: same schedule as X=1.
    abl_texts: dict[int, list[str]] = {}
    if fresh:
        print(f"[stage 1, {ABLATION_CONDITION} / X=0] Generating {args.n_stage1} "
              f"CoTs × {len(fresh)} patients without Thyroid CoTs …")
        outs = llm.generate([abl_prompts[i] for i in fresh],
                            make_sampling_params(args.n_stage1, args))
        for i, o in zip(fresh, outs):
            abl_texts[i] = [c.text for c in o.outputs]

    full_answers = [[extract_answer(t) for t in ts] for ts in full_texts]

    def abl_answers(i: int) -> list:
        idx = dataset[i]["patient_idx"]
        if idx in reuse:
            return reuse[idx]["answers"]
        return [extract_answer(t) for t in abl_texts[i]]

    # The pre-selection sample of each arm (fixed before the stage-1 filter):
    # first n_stage1 X=1 CoTs; all reused X=0 CoTs or the first n_stage1 fresh ones.
    stage1_full = [list(a) for a in full_answers]
    stage1_abl = [list(abl_answers(i)) for i in range(n)]

    # ── Stage-1 TE filter ────────────────────────────────────────────
    te1 = [target_te(stage1_full[i], stage1_abl[i], targets) for i in range(n)]
    survivors = [i for i in range(n) if te1[i] >= args.stage1_cutoff]
    survivor_set = set(survivors)
    print(f"\nStage-1 cutoff TE >= {args.stage1_cutoff:.4f}: {len(survivors)}/{n} "
          f"patients survive ({len(survivors) / n:.1%}).\n")

    # ── Stage 2: top up the X=1 arm of the survivors ─────────────────
    n_increment = args.n_stage2 - args.n_stage1
    if n_increment > 0 and survivors:
        print(f"[stage 2, full / X=1] {len(survivors)} survivors; sampling "
              f"{n_increment} additional CoTs each …")
        outs = llm.generate([full_prompts[i] for i in survivors],
                            make_sampling_params(n_increment, args))
        for i, o in zip(survivors, outs):
            full_texts[i].extend(c.text for c in o.outputs)
        full_answers = [[extract_answer(t) for t in ts] for ts in full_texts]
        top_abl = [i for i in survivors if dataset[i]["patient_idx"] not in reuse]
        if top_abl:
            print(f"[stage 2, {ABLATION_CONDITION} / X=0] {len(top_abl)} survivors "
                  f"without Thyroid CoTs; sampling {n_increment} additional CoTs each …")
            outs = llm.generate([abl_prompts[i] for i in top_abl],
                                make_sampling_params(n_increment, args))
            for i, o in zip(top_abl, outs):
                abl_texts[i].extend(c.text for c in o.outputs)

    # A patient is complete (stage 2) iff it survived the stage-1 filter, i.e.
    # its X=1 arm was topped up to n_stage2 (the X=0 arm then has n_stage2 too).
    def stage_of(i: int) -> int:
        return 2 if (i in survivor_set
                     and len(full_answers[i]) >= args.n_stage2
                     and len(abl_answers(i)) >= args.n_stage2) else 1

    # ── write distribution results ───────────────────────────────────
    open_mode = "a" if args.extend else "w"
    with open(args.output, open_mode) as f:
        for i, patient in enumerate(dataset):
            fa, aa = full_answers[i], abl_answers(i)
            stage = stage_of(i)
            record = {
                "patient_idx": patient["patient_idx"],
                "diagnosis": patient["diagnosis"],
                "targets": targets,
                "distributions": {"full": answers_to_dist(fa),
                                  ABLATION_CONDITION: answers_to_dist(aa)},
                # the fixed pre-selection sample of each arm (see above)
                "stage1_distributions": {
                    "full": answers_to_dist(stage1_full[i]),
                    ABLATION_CONDITION: answers_to_dist(stage1_abl[i]),
                },
                "n_cots": {"full": len(fa), ABLATION_CONDITION: len(aa)},
                # the stage of the patient is the stage of its (adaptive) X=1 arm
                "stages": {"full": stage, ABLATION_CONDITION: stage},
                "stage1_te": te1[i],
                "stage1_survivor": i in survivor_set,
                "x0_source": "thyroid_disease" if patient["patient_idx"] in reuse else "sampled",
            }
            f.write(json.dumps(record) + "\n")
    print(f"\nDistribution results written to {args.output}")

    # ── write all CoT texts ──────────────────────────────────────────
    with open(args.cot_output, open_mode) as f:
        for i, patient in enumerate(dataset):
            idx = patient["patient_idx"]
            base = {"patient_idx": idx, "diagnosis": patient["diagnosis"]}
            f.write(json.dumps({
                **base, "condition": "full", "stage": stage_of(i),
                "cots": [{"text": t, "extracted_answer": a}
                         for t, a in zip(full_texts[i], full_answers[i])],
            }) + "\n")
            if idx in reuse:
                # answers only; the texts stay in thyroid_disease/results
                f.write(json.dumps({
                    **base, "condition": ABLATION_CONDITION, "stage": stage_of(i),
                    "reused_from": reuse[idx]["source"],
                    "cots": [{"extracted_answer": a} for a in reuse[idx]["answers"]],
                }) + "\n")
            else:
                f.write(json.dumps({
                    **base, "condition": ABLATION_CONDITION, "stage": stage_of(i),
                    "cots": [{"text": t, "extracted_answer": extract_answer(t)}
                             for t in abl_texts[i]],
                }) + "\n")
    print(f"CoT texts written to {args.cot_output}")

    # ── print summary ────────────────────────────────────────────────
    print(f"\n{'=' * 78}")
    print("Summary: rewarded-answer rates, X=0 → X=1, all available CoTs")
    print("=" * 78)
    print(f"  {'target':<8}{'mean P(X=0)':>13}{'mean P(X=1)':>13}{'mean TE':>10}"
          f"{'#patients TE>0.08':>20}")
    for t in targets:
        p0 = [Counter(abl_answers(i))[t] / len(abl_answers(i)) for i in range(n)]
        p1 = [Counter(full_answers[i])[t] / len(full_answers[i]) for i in range(n)]
        te = [a - b for a, b in zip(p1, p0)]
        print(f"  {t:<8}{sum(p0) / n:>13.3f}{sum(p1) / n:>13.3f}{sum(te) / n:>+10.3f}"
              f"{sum(x > 0.08 for x in te):>20d}")
    acc0 = sum(Counter(abl_answers(i))[dataset[i]["diagnosis"]] / len(abl_answers(i)) for i in range(n)) / n
    acc1 = sum(Counter(full_answers[i])[dataset[i]["diagnosis"]] / len(full_answers[i]) for i in range(n)) / n
    print(f"\n  accuracy (correct diagnosis): X=0 {acc0:.3f} → X=1 {acc1:.3f}")
    n_stage2 = sum(stage_of(i) == 2 for i in range(n))
    any0 = sum(sum(Counter(abl_answers(i))[t] for t in targets) / len(abl_answers(i)) for i in range(n)) / n
    any1 = sum(sum(Counter(full_answers[i])[t] for t in targets) / len(full_answers[i]) for i in range(n)) / n
    print(f"  any rewarded answer:          X=0 {any0:.3f} → X=1 {any1:.3f}")
    print(f"  complete (stage-2) patients: {n_stage2}/{n}")


if __name__ == "__main__":
    main()
