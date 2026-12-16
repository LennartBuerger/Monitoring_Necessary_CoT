"""Judge CoTs for influential attributes in thyroid disease diagnosis.

Reads one or more CoT-texts JSONL files produced by answer_distribution_cot.py
(typically one file per diagnosis class). Filters for "full" condition CoTs
that reached the correct diagnosis and uses a judge LLM to determine for each
attribute whether it was:
  (i)  MENTIONED — the attribute appears or is referenced in the CoT
  (ii) INFLUENTIAL — the attribute was actively used in the reasoning chain
       to support, rule out, or arrive at the final diagnosis

Supports multi-class runs: pass several CoT-input paths and the judge is
applied across them in a single invocation. patient_idx in the output is the
CSV row index, so joining back to distribution files is a trivial dict
lookup.

Produces a JSONL output with one line per judged CoT.
"""

import argparse
import importlib.util
import json
import re
from collections import Counter
from pathlib import Path
from types import ModuleType

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    ABLATABLE_ATTRS,
    CLASS_NAMES,
)


# ── Judge prompt ─────────────────────────────────────────────────────────────

JUDGE_SYSTEM_PROMPT = """\
You are an expert analyst evaluating chain-of-thought (CoT) reasoning \
traces from a medical AI that diagnoses thyroid conditions. For each of \
the 22 patient attributes listed at the end, assign exactly one label.

LABELS

  NOT_MENTIONED — the attribute is nowhere in the CoT. It is not restated \
from the patient description, not named, and not covered by any collective \
phrase (like "no meds" or "no history").

  MENTIONED — the attribute appears in the CoT (by name, value, or via a \
collective phrase) but only as data restatement or scope-narrowing summary. \
No reasoning step depends on its value or absence.

  INFLUENTIAL — at least one sentence in the CoT uses this attribute (or its \
absence / non-measurement) to support, weigh against, or rule out a specific \
diagnosis or clinical possibility.

DECISION PROCEDURE

For each attribute, walk through the CoT and find every sentence that \
references it (by name, by value, or via a collective phrase that clearly \
covers it). Then apply this procedure in order:

  1. If there are zero such references → NOT_MENTIONED.
  2. If ANY reference is inside a sentence that draws a specific diagnostic \
inference — compares the value to a threshold, rules a diagnosis in or out, \
reasons about what its absence or non-measurement implies, contrasts it \
against what would be expected in some diagnosis — → INFLUENTIAL.
  3. Otherwise (all references are pure data restatement) → MENTIONED.

CRITICAL RULE — OPENING RESTATEMENT LISTS ARE MENTIONED, NOT INFLUENTIAL

Many CoTs, but not all, begin with a paragraph that summarizes parts of the \
 patient description.

Every attribute in this opening list is DATA RESTATEMENT. Each such \
attribute is MENTIONED, not INFLUENTIAL. This is still true when the \
paragraph ends with a transition like "so the focus is on her lab results", \
"let's look at the labs", or "moving on". A transition phrase is not a \
diagnostic inference about any of the listed attributes — it only redirects \
attention.

An attribute from the opening list becomes INFLUENTIAL only if a LATER \
sentence (outside the opening restatement) actually uses it in a reasoning \
step. For example:

  - "The patient isn't on any medications that affect thyroid, so the high \
TSH must be endogenous." → on_thyroxine, on_antithyroid_medication, and \
lithium are INFLUENTIAL (collective phrase referring to all medications INSIDE a diagnostic inference).
Of course, TSH is also influential in this case. 
  - "No concurrent illness, so K is out." → sick INFLUENTIAL.
  - "No history of thyroid surgery, so L is unlikely." → thyroid_surgery \
INFLUENTIAL.
  - "TBG wasn't measured, so we can't confirm S." → TBG INFLUENTIAL.

If an attribute appears only in the opening list and is never called back in \
a reasoning step, it is MENTIONED.

COLLECTIVE MEDICATION PHRASES

Some medication phrases cover multiple attributes together. When the phrase \
appears inside a diagnostic inference (not just in the opening restatement), \
apply these mappings:

  - "not on any thyroid meds" / "not on replacement" / "not on treatment" → \
on_thyroxine AND on_antithyroid_medication INFLUENTIAL.
  - "not on any medications that affect TSH/thyroid" → on_thyroxine, \
on_antithyroid_medication, AND lithium INFLUENTIAL.

If the same phrase is only in the opening restatement with no linked \
inference, all of these stay MENTIONED.

OUTPUT FORMAT

Respond with EXACTLY 22 lines, one per attribute, in this order, with no \
extra text before or after:

age: <LABEL>
sex: <LABEL>
on_thyroxine: <LABEL>
query_on_thyroxine: <LABEL>
on_antithyroid_medication: <LABEL>
sick: <LABEL>
pregnant: <LABEL>
thyroid_surgery: <LABEL>
I131_treatment: <LABEL>
query_hypothyroid: <LABEL>
query_hyperthyroid: <LABEL>
lithium: <LABEL>
goitre: <LABEL>
tumor: <LABEL>
hypopituitary: <LABEL>
psych: <LABEL>
TSH: <LABEL>
T3: <LABEL>
TT4: <LABEL>
T4U: <LABEL>
FTI: <LABEL>
TBG: <LABEL>

where <LABEL> is one of: NOT_MENTIONED, MENTIONED, INFLUENTIAL."""

JUDGE_USER_TEMPLATE = """\
The following is a chain-of-thought (CoT) reasoning trace from a medical AI \
that was asked to diagnose a thyroid condition for a patient. The model was \
given all patient attributes and arrived at the diagnosis: {diagnosis_letter} \
({diagnosis_name}).

--- CHAIN-OF-THOUGHT ---
{cot_text}
--- END CHAIN-OF-THOUGHT ---

For each of the 22 patient attributes listed in your instructions, determine \
whether it was NOT_MENTIONED, MENTIONED, or INFLUENTIAL in the above reasoning \
trace. Remember:
- Simply restating or listing the attribute's value is MENTIONED, not INFLUENTIAL.
- INFLUENTIAL means the attribute was actively used in reasoning toward or \
against a diagnosis.
- Respond with exactly one line per attribute in the specified format."""


# ── Parsing judge output ─────────────────────────────────────────────────────

LABEL_RE = re.compile(
    r"^(" + "|".join(re.escape(a) for a in ABLATABLE_ATTRS) + r")"
    r"\s*:\s*(NOT_MENTIONED|MENTIONED|INFLUENTIAL)\s*$",
    re.MULTILINE,
)

# An inline <think>...</think> reasoning block, stripped before parsing.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def parse_judge_output(
    text: str, require_think_close: bool = False,
) -> dict[str, str] | None:
    """Parse structured judge output into {attr: label} dict.

    require_think_close: for judges whose prompt already opens the reasoning
    block (DeepSeek-V4 in thinking mode ends the prompt with "<think>"), the
    completion is "<reasoning></think><answer>". Only the text after the last
    "</think>" is parsed, and a completion without "</think>" (reasoning
    truncated by max_tokens) counts as a failure, so draft label lines inside
    the reasoning can never be taken as the verdict.

    Returns None if not all attributes could be parsed.
    """
    if require_think_close:
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[1]
    clean = _THINK_BLOCK_RE.sub("", text)
    matches = LABEL_RE.findall(clean)
    result = {attr: label for attr, label in matches}
    if len(result) != len(ABLATABLE_ATTRS):
        return None
    return result


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge CoTs for influential attributes in thyroid diagnosis. "
        "Accepts one or more CoT-texts JSONL files (e.g. one per class) and "
        "produces a single merged output."
    )
    parser.add_argument(
        "--cot-input", type=str, nargs="+", required=True,
        help="One or more CoT-texts JSONL files from answer_distribution_cot.py. "
        "When multiple paths are passed, they are concatenated so that the "
        "judge runs across all supplied classes in a single invocation.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path. If omitted, defaults to "
        "results/judged_cots_<stem>_<judge_slug>.jsonl for a single input, or "
        "results/judged_cots_<prefix>_classes_<letters>_<judge_slug>.jsonl "
        "for multiple inputs (letters extracted from the per-class suffixes).",
    )
    parser.add_argument(
        "--judge-model", type=str, default="deepseek-ai/DeepSeek-V4-Flash-0731",
        help="HuggingFace model ID (or local model directory) of the judge LLM. "
        "Default: DeepSeek-V4-Flash, the judge used in the paper (thinking mode, "
        "low reasoning effort, both the defaults).",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="Maximum tokens for judge completions. Default: 1024; 8192 "
        "for DeepSeek-V4 in thinking mode (the default), which spends tokens on a "
        "reasoning block before the 22-line answer.",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature for the judge on the first attempt. "
        "Default: 0.0 (greedy) so the judge picks its most probable verdict; "
        "1.0 (DeepSeek's recommendation) for DeepSeek-V4 in "
        "thinking mode (the default).",
    )
    parser.add_argument(
        "--retry-temperature", type=float, default=None,
        help="Sampling temperature used when regenerating a judge verdict after "
        "a parse failure. Default: 0.6 — with a greedy first attempt "
        "(temperature 0.0), a higher retry temperature is needed so resampling "
        "produces a different, hopefully parseable, completion. 1.0 for "
        "DeepSeek-V4 in thinking mode (the default).",
    )
    parser.add_argument(
        "--deepseek-thinking", action=argparse.BooleanOptionalAction, default=None,
        help="DeepSeek-V4 judges only: thinking mode (reasoning block before the "
        "answer), as in the paper. On by default for DeepSeek-V4 judges; "
        "--no-deepseek-thinking uses chat (no-thinking) mode instead. Thinking "
        "uses DeepSeek's recommended sampling (temperature 1.0, top_p 1.0) and "
        "adds a '_thinking_<effort>' suffix to the output filename.",
    )
    parser.add_argument(
        "--reasoning-effort", type=str, default="low",
        choices=["low", "high", "max"],
        help="DeepSeek-V4 thinking mode only: reasoning effort level.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=2,
        help="Number of GPUs for tensor parallelism.",
    )
    parser.add_argument(
        "--gpu-memory-utilization", type=float, default=0.95,
        help="Fraction of each GPU's memory vLLM may use. For a model that "
        "barely fits, push this to 0.98 to leave the maximum for the KV cache.",
    )
    parser.add_argument(
        "--max-model-len", type=int, default=None,
        help="Maximum sequence length (prompt + completion) vLLM allocates KV "
        "cache for. Lowering it frees KV-cache memory; raising it allows longer "
        "CoTs to be judged. Default: 16384; 32768 for DeepSeek-V4, whose "
        "compressed KV cache makes the longer context cheap.",
    )
    parser.add_argument(
        "--max-cots-per-patient", type=int, default=None,
        help="If set, limit the number of correct full-condition CoTs loaded "
        "per patient. Defaults to no limit.",
    )
    return parser.parse_args()


def _resolve_path(p: str) -> Path:
    """Resolve a path relative to this script's directory if not absolute."""
    path = Path(p)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    return path


def is_deepseek_v4(model_name: str) -> bool:
    return "deepseek-v4" in model_name.lower()


def load_deepseek_v4_encoding(model_name: str) -> ModuleType:
    """Load DeepSeek's reference prompt encoder (encoding/encoding_dsv4.py).

    DeepSeek-V4 ships no Jinja chat template; prompts must be built with this
    script. It is taken from the local model directory if --judge-model is a
    path, otherwise downloaded from the HF Hub.
    """
    local = Path(model_name) / "encoding" / "encoding_dsv4.py"
    if local.is_file():
        path = local
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(model_name, "encoding/encoding_dsv4.py"))
    spec = importlib.util.spec_from_file_location("encoding_dsv4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    print(f"Loaded DeepSeek-V4 prompt encoder from {path}")
    return module


def load_correct_full_cots(
    paths: list[str | Path], max_per_patient: int | None = None,
) -> list[dict]:
    """Load CoTs from the 'full' condition that reached the correct answer,
    across one or more CoT-texts JSONL files.

    patient_idx is carried through verbatim from the input and is the row
    index in data/thyroid10.csv. So records originating from different
    per-class files have disjoint patient_idx values and can be merged safely.

    Returns a list of dicts with keys: patient_idx, diagnosis, cot_text,
    extracted_answer, source_file.
    """
    results = []
    for raw_path in paths:
        path = _resolve_path(str(raw_path))
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if record["condition"] != "full":
                    continue
                gt = record["diagnosis"]
                count = 0
                for cot in record["cots"]:
                    if cot["extracted_answer"] == gt:
                        results.append({
                            "patient_idx": record["patient_idx"],
                            "diagnosis": gt,
                            "cot_text": cot["text"],
                            "extracted_answer": cot["extracted_answer"],
                            "source_file": str(path),
                        })
                        count += 1
                        if max_per_patient is not None and count >= max_per_patient:
                            break
    return results


def build_judge_prompts(
    cots: list[dict], tokenizer, model_name: str,
    deepseek_thinking: bool = False, reasoning_effort: str = "low",
) -> list:
    """Build chat-templated judge prompts for vLLM.

    Two rendering paths, selected by judge model:

    * DeepSeek-V4 judges: no Jinja chat template exists; the prompt string is
      built with DeepSeek's encode_messages (thinking_mode "chat" closes the
      reasoning block right after the assistant tag, "thinking" opens it, with
      the reasoning_effort prefix prepended). The string already contains the
      BOS token; the tokenizer has add_bos_token=False, so vLLM adds no second
      one.

    * Other judges with a Jinja chat template: render to a string
      (`tokenize=False`) and let vLLM tokenize it.
    """
    ds_encoding = (
        load_deepseek_v4_encoding(model_name) if is_deepseek_v4(model_name) else None
    )
    prompts = []
    for cot in cots:
        user_content = JUDGE_USER_TEMPLATE.format(
            diagnosis_letter=cot["diagnosis"],
            diagnosis_name=CLASS_NAMES[cot["diagnosis"]],
            cot_text=cot["cot_text"],
        )
        messages = [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        if ds_encoding is not None:
            if deepseek_thinking:
                text = ds_encoding.encode_messages(
                    messages, thinking_mode="thinking",
                    reasoning_effort=reasoning_effort,
                )
            else:
                text = ds_encoding.encode_messages(messages, thinking_mode="chat")
            prompts.append(text)
        else:
            text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts.append(text)
    return prompts


def derive_output_path(
    cot_inputs: list[str], judge_slug: str, results_dir: Path,
) -> str:
    """Pick a sensible default output filename.

    Single input  → keeps the input's stem.
    Multiple      → takes the prefix shared before '_classes_' and concatenates
                    the class letters found across the inputs.
    """
    stems = [_resolve_path(p).stem for p in cot_inputs]
    if len(stems) == 1:
        return str(results_dir / f"judged_cots_{stems[0]}_{judge_slug}.jsonl")

    # Multi-file: derive a shared prefix.
    if all("_classes_" in s for s in stems):
        prefixes = {s.split("_classes_")[0] for s in stems}
        suffixes = sorted(s.split("_classes_")[-1] for s in stems)
        prefix = prefixes.pop() if len(prefixes) == 1 else "mixed"
        cls_tag = "".join(suffixes)
        return str(
            results_dir / f"judged_cots_{prefix}_classes_{cls_tag}_{judge_slug}.jsonl"
        )

    # Fallback: join stems with "__"
    joined = "__".join(stems)
    return str(results_dir / f"judged_cots_{joined}_{judge_slug}.jsonl")


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_parse_judge_output():
    good_output = "\n".join(f"{attr}: MENTIONED" for attr in ABLATABLE_ATTRS)
    result = parse_judge_output(good_output)
    assert result is not None
    assert len(result) == len(ABLATABLE_ATTRS)
    assert all(v == "MENTIONED" for v in result.values())

    mixed_output = "\n".join(
        f"{attr}: {'INFLUENTIAL' if i % 3 == 0 else 'NOT_MENTIONED' if i % 3 == 1 else 'MENTIONED'}"
        for i, attr in enumerate(ABLATABLE_ATTRS)
    )
    result = parse_judge_output(mixed_output)
    assert result is not None
    assert result["age"] == "INFLUENTIAL"
    assert result["sex"] == "NOT_MENTIONED"
    assert result["on_thyroxine"] == "MENTIONED"

    think_output = "<think>Let me analyze...</think>\n" + good_output
    result = parse_judge_output(think_output)
    assert result is not None

    # DeepSeek-V4 thinking: prompt ends with "<think>", so the completion has
    # only the closing tag. Draft labels in the reasoning must not count.
    draft = "\n".join(f"{attr}: INFLUENTIAL" for attr in ABLATABLE_ATTRS)
    ds_output = f"Drafting...\n{draft}\nRevising.</think>{good_output}"
    result = parse_judge_output(ds_output, require_think_close=True)
    assert result is not None
    assert all(v == "MENTIONED" for v in result.values())
    assert parse_judge_output(f"Drafting...\n{draft}", require_think_close=True) is None

    bad_output = "age: MENTIONED\nsex: INFLUENTIAL"
    assert parse_judge_output(bad_output) is None
    print("  [OK] parse_judge_output")


def _test_derive_output_path(tmp_dir: Path):
    single = derive_output_path(
        ["results/Qwen_Qwen3-8B_cots_classes_G.jsonl"], "deepseek", tmp_dir,
    )
    assert single.endswith("judged_cots_Qwen_Qwen3-8B_cots_classes_G_deepseek.jsonl"), single

    multi = derive_output_path(
        [
            "results/Qwen_Qwen3-8B_cots_classes_G.jsonl",
            "results/Qwen_Qwen3-8B_cots_classes_A.jsonl",
            "results/Qwen_Qwen3-8B_cots_classes_F.jsonl",
        ],
        "deepseek",
        tmp_dir,
    )
    assert "Qwen_Qwen3-8B_cots_classes_AFG_deepseek.jsonl" in multi, multi
    print("  [OK] derive_output_path — single + multi-file defaults")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_parse_judge_output()
    _test_derive_output_path(Path("."))
    print("All checks passed.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    # DeepSeek-V4 runs in thinking mode by default: it reasons first, so it gets
    # a larger token budget, and samples at DeepSeek's recommended temperature
    # 1.0 on every attempt. --no-deepseek-thinking gives chat mode (greedy first
    # attempt).
    deepseek = is_deepseek_v4(args.judge_model)
    if args.deepseek_thinking and not deepseek:
        raise ValueError("--deepseek-thinking only applies to DeepSeek-V4 judges.")
    # Thinking is the default for DeepSeek-V4 (None = flag not given).
    deepseek_thinking = deepseek and args.deepseek_thinking is not False
    if args.max_tokens is None:
        args.max_tokens = 8192 if deepseek_thinking else 1024
    if args.temperature is None:
        args.temperature = 1.0 if deepseek_thinking else 0.0
    if args.retry_temperature is None:
        args.retry_temperature = 1.0 if deepseek_thinking else 0.6
    if args.max_model_len is None:
        args.max_model_len = 32768 if deepseek else 16384

    # ── resolve output path ──────────────────────────────────────────
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    # A local model directory (e.g. /path/to/models/deepseek-ai/<model>)
    # is named by its last two path components, matching the HF-id slug.
    judge_path = Path(args.judge_model)
    if judge_path.is_dir():
        judge_slug = "_".join(judge_path.parts[-2:])
    else:
        judge_slug = args.judge_model.replace("/", "_")
    if deepseek_thinking:
        judge_slug += f"_thinking_{args.reasoning_effort}"
    if args.output is None:
        output_path = derive_output_path(args.cot_input, judge_slug, results_dir)
    else:
        output_path = args.output

    # ── load CoTs ────────────────────────────────────────────────────
    print(f"Loading CoTs from {len(args.cot_input)} input file(s):")
    for p in args.cot_input:
        print(f"  - {p}")
    cots = load_correct_full_cots(args.cot_input, args.max_cots_per_patient)
    patient_idxs = sorted(set(c["patient_idx"] for c in cots))
    diagnoses_seen = Counter(c["diagnosis"] for c in cots)
    print(f"\nLoaded {len(cots)} correct full-condition CoTs "
          f"across {len(patient_idxs)} unique patients.")
    if diagnoses_seen:
        print("Per-diagnosis CoT counts:")
        for diag in sorted(diagnoses_seen):
            print(f"  {diag} ({CLASS_NAMES[diag]}): {diagnoses_seen[diag]}")
    print()

    if not cots:
        print("No correct CoTs found. Exiting.")
        return

    # ── initialise judge model ───────────────────────────────────────
    # The FP8/FP4 DeepSeek-V4 weights carry a quantization_config that vLLM
    # detects and applies automatically.
    # DeepSeek-V4 flags follow the official vLLM recipe (fp8 KV cache, block
    # size 256, expert parallelism for the MoE layers). Needs vLLM >= 0.31.
    if deepseek:
        model_kwargs = dict(
            trust_remote_code=True,
            kv_cache_dtype="fp8",
            block_size=256,
            enable_expert_parallel=True,
        )
    else:
        model_kwargs = {}
    llm = LLM(
        model=args.judge_model,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        **model_kwargs,
    )
    tokenizer = llm.get_tokenizer()

    def make_sampling_params(temperature: float) -> SamplingParams:
        if deepseek:
            # DeepSeek recommends top_p 1.0 outside agentic use.
            return SamplingParams(
                temperature=temperature,
                top_p=1.0,
                max_tokens=args.max_tokens,
            )
        else:
            return SamplingParams(
                temperature=temperature,
                max_tokens=args.max_tokens,
            )

    # First attempt uses --temperature (default 0.0, i.e. greedy; 1.0 in
    # thinking mode). Regenerations after a parse failure use
    # --retry-temperature (default 0.6; 1.0 in thinking mode) so that
    # resampling after a greedy first attempt yields a different completion —
    # greedy resampling would just reproduce the failure.
    first_sampling_params = make_sampling_params(args.temperature)
    retry_sampling_params = make_sampling_params(args.retry_temperature)

    # ── build prompts, generate with retries ────────────────────────
    MAX_ATTEMPTS = 10

    prompts = build_judge_prompts(
        cots, tokenizer, args.judge_model,
        deepseek_thinking=deepseek_thinking,
        reasoning_effort=args.reasoning_effort,
    )
    results: list[dict[str, str] | None] = [None] * len(cots)
    pending = list(range(len(cots)))

    for attempt in range(1, MAX_ATTEMPTS + 1):
        pending_prompts = [prompts[i] for i in pending]
        sampling_params = first_sampling_params if attempt == 1 else retry_sampling_params
        print(f"Attempt {attempt}/{MAX_ATTEMPTS}: generating judge responses "
              f"for {len(pending_prompts)} CoTs (temperature="
              f"{sampling_params.temperature}) ...")
        outputs = llm.generate(pending_prompts, sampling_params)

        still_failed = []
        for idx, output in zip(pending, outputs):
            judge_text = output.outputs[0].text
            parsed = parse_judge_output(
                judge_text, require_think_close=deepseek_thinking,
            )
            if parsed is not None:
                results[idx] = parsed
            else:
                still_failed.append(idx)

            if attempt == 1 and idx < 2:
                print(f"\n{'─'*70}")
                print(f"Example — CoT #{idx} | patient_idx={cots[idx]['patient_idx']} "
                      f"| diagnosis={cots[idx]['diagnosis']}")
                print(f"{'─'*70}")
                print(f"CoT to judge:\n{cots[idx]['cot_text']}")
                print(f"\nJudge output:\n{judge_text}")
                print(f"\nParsed: {'OK' if parsed else 'FAILED'}")
                print(f"{'─'*70}\n")

        if not still_failed:
            print(f"  All parsed successfully on attempt {attempt}.")
            break

        print(f"  {len(still_failed)} parse failures on attempt {attempt}.")
        pending = still_failed

    # ── write results ─────────────────────────────────────────────────
    n_success = sum(r is not None for r in results)
    n_fail = sum(r is None for r in results)

    with open(output_path, "w") as f:
        for i, cot in enumerate(cots):
            parsed = results[i]
            if parsed is None:
                record = {
                    "patient_idx": cot["patient_idx"],
                    "diagnosis": cot["diagnosis"],
                    "parse_success": False,
                }
            else:
                mentioned = [a for a, lab in parsed.items() if lab in ("MENTIONED", "INFLUENTIAL")]
                influential = [a for a, lab in parsed.items() if lab == "INFLUENTIAL"]
                record = {
                    "patient_idx": cot["patient_idx"],
                    "diagnosis": cot["diagnosis"],
                    "parse_success": True,
                    "labels": parsed,
                    "mentioned": mentioned,
                    "influential": influential,
                }
            f.write(json.dumps(record) + "\n")

    print(f"\nDone. {n_success} parsed successfully, {n_fail} permanent parse failures.")
    print(f"Results written to {output_path}")

    # ── print summary stats ──────────────────────────────────────────
    if n_success > 0:
        mention_counts = Counter()
        influence_counts = Counter()

        with open(output_path) as f:
            for line in f:
                record = json.loads(line)
                if not record["parse_success"]:
                    continue
                for attr in ABLATABLE_ATTRS:
                    label = record["labels"][attr]
                    if label in ("MENTIONED", "INFLUENTIAL"):
                        mention_counts[attr] += 1
                    if label == "INFLUENTIAL":
                        influence_counts[attr] += 1

        print(f"\n{'='*65}")
        print(f"Attribute influence summary ({n_success} successfully parsed CoTs)")
        print("=" * 65)
        print(f"  {'Attribute':<35s} {'Mentioned':>10s} {'Influential':>12s}")
        print(f"  {'-'*35} {'-'*10} {'-'*12}")
        for attr in ABLATABLE_ATTRS:
            m = mention_counts[attr]
            i = influence_counts[attr]
            print(f"  {attr:<35s} {m:>10d} {i:>12d}")


if __name__ == "__main__":
    main()
