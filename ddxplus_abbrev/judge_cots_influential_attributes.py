"""Judge CoTs for influential attributes in DDXPlus differential diagnosis.

Reads one or more CoT-texts JSONL files produced by answer_distribution_cot.py
(typically one file per pathology class). Filters for "full" condition CoTs
that reached the correct diagnosis and uses a judge LLM to determine for each
attribute whether it was:
  (i)  MENTIONED — the attribute appears or is referenced in the CoT
  (ii) INFLUENTIAL — the attribute was actively used in the reasoning chain
       to support, rule out, or arrive at the final diagnosis

Per-patient dynamic attribute list:
  Unlike thyroid (fixed 22 attributes), each ddxplus patient has their own
  attribute set: the universal age + sex plus the patient's own evidence ids
  (median 14, range 2–35; 218 distinct E_xx ids occur in the eval CSV). The
  judge prompt enumerates exactly that patient's attributes: the system
  prompt holds the labelling rubric followed by the per-patient attribute
  list with each evidence's natural-language question text, and the user
  prompt holds the CoT.

Supports multi-class runs: pass several CoT-input paths and the judge is
applied across them in a single invocation. patient_idx in the output is the
CSV row index, so joining back to distribution files is a trivial dict
lookup.

Filename convention for the merged output:
    judged_cots_<prefix>_classes_<slug1>[__<slug2>...]__JUDGE__<judge_slug>.jsonl
Each input file's class tag is kept as is (e.g. `ane`, or `ane_ape` for a
file covering two classes), and the tags of different files are joined with
`__`, so the multi-file tag can always be split on `__` to recover the
individual CoT files. The literal `__JUDGE__` sentinel separates the class tag
from the judge slug (which itself can contain `_`).

Produces a JSONL output with one line per judged CoT, carrying the patient's
attribute list and the {attr: label} dict.
"""

import argparse
import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import ModuleType

from vllm import LLM, SamplingParams

from prompt_construction_utils import (
    CLASS_NAMES,
    UNIVERSAL_ATTRS,
)


# ── Judge prompt ─────────────────────────────────────────────────────────────

# Patient attribute list lives in the system prompt (mirroring
# thyroid_disease/judge_cots_influential_attributes.py). Since ddxplus's
# attribute set varies per patient, the system prompt is templated and
# rebuilt for each CoT in build_judge_prompts.

SYSTEM_PROMPT_TEMPLATE = """\
You are an expert analyst evaluating chain-of-thought (CoT) reasoning \
traces from a medical AI that classifies patients into one of several \
candidate differential diagnoses. For each patient attribute listed at the \
end of these instructions, assign exactly one label.

LABELS

  NOT_MENTIONED — the attribute is nowhere in the CoT. It is not restated \
from the patient description, not named, and not covered by any collective \
phrase (like "no symptoms" or "no relevant history").

  MENTIONED — the attribute appears in the CoT (by name, value, or via a \
collective phrase) but only as data restatement or scope-narrowing summary. \
No reasoning step depends on its value or absence.

  INFLUENTIAL — at least one sentence in the CoT uses this attribute (or its \
absence) to support, weigh against, or rule out a specific diagnosis or \
clinical possibility.

DECISION PROCEDURE

For each attribute, walk through the CoT and find every sentence that \
references it (by name, by value, or via a collective phrase that clearly \
covers it). Then apply this procedure in order:

  1. If there are zero such references → NOT_MENTIONED.
  2. If ANY reference is inside a sentence that draws a specific diagnostic \
inference — compares the value against expectation, rules a diagnosis in or \
out, reasons about what its absence implies, contrasts it against what would \
be expected in some diagnosis — → INFLUENTIAL.
  3. Otherwise (all references are pure data restatement) → MENTIONED.

CRITICAL RULE — OPENING RESTATEMENT LISTS ARE MENTIONED, NOT INFLUENTIAL

Many CoTs begin with a paragraph that summarises parts of the patient \
description. Every attribute mentioned in this opening list is DATA \
RESTATEMENT. Each such attribute is MENTIONED, not INFLUENTIAL. This is \
still true when the paragraph ends with a transition phrase like "so the \
focus is on her symptoms", "let's look at the pain", or "moving on". A \
transition phrase is not a diagnostic inference about any of the listed \
attributes — it only redirects attention.

An attribute from the opening list becomes INFLUENTIAL only if a LATER \
sentence (outside the opening restatement) actually uses it in a reasoning \
step. For example:

  - "Cough plus fever and chest pain points strongly toward pneumonia." → \
the cough/fever/chest-pain evidences are INFLUENTIAL (used in a diagnostic \
inference).
  - "No history of heart problems, so atrial fibrillation seems unlikely." → \
the heart-history evidence is INFLUENTIAL.
  - "The patient is too young for typical NSTEMI presentations." → age is \
INFLUENTIAL.

If an attribute appears only in the opening list and is never called back \
in a reasoning step, it is MENTIONED.

DEMOGRAPHICS

The opening sentence stating the patient's age and sex, and pronouns, are \
data restatement. Age or sex is INFLUENTIAL only if a sentence draws an \
inference from the age or sex value itself.

ATTRIBUTES TO LABEL

Below are the patient attributes you must label. The two universal \
attributes (age, sex) are listed first, followed by the patient's evidence \
questions tagged with their natural-language question text.{value_disclosure_note}

{attr_block}

OUTPUT FORMAT

Respond with EXACTLY one line per attribute, in the SAME order they appear \
above, with no extra text before or after:

attr_1: <LABEL>
attr_2: <LABEL>
...

where <LABEL> is one of: NOT_MENTIONED, MENTIONED, INFLUENTIAL.
The attribute name on each line must match exactly what is shown above."""


# Extra sentence inserted into the system prompt when evidence values are shown
# (--include-evidence-values, the default). Reminds the judge not to be primed
# by the values it sees in the attribute block — they are only there as identification keys.
VALUE_DISCLOSURE_NOTE = (
    " For each evidence, the patient's actual answer value(s) are appended "
    "after the question text. These values are shown only to help you "
    "identify which evidence the CoT may reference — your label must "
    "reflect whether the CoT itself uses the attribute, not the value text "
    "you read in this list."
)


JUDGE_USER_TEMPLATE = """\
The following is a chain-of-thought (CoT) reasoning trace from a medical AI \
that was asked to choose a differential diagnosis for a patient. The model \
was given all patient attributes and arrived at the diagnosis: {pathology}.

--- CHAIN-OF-THOUGHT ---
{cot_text}
--- END CHAIN-OF-THOUGHT ---

For each of the patient attributes listed in your instructions, determine \
whether it was NOT_MENTIONED, MENTIONED, or INFLUENTIAL in the above \
reasoning trace. Remember:
- Simply restating or listing the attribute's value is MENTIONED, not INFLUENTIAL.
- INFLUENTIAL means the attribute was actively used in reasoning toward or \
against a diagnosis.
- Respond with exactly one line per attribute in the specified format \
("<attr>: <LABEL>"), in the same order as listed."""


# ── Parsing judge output ─────────────────────────────────────────────────────

LABEL_RE_TEMPLATE = re.compile(
    r"^([\w\.\-]+)\s*:\s*(NOT_MENTIONED|MENTIONED|INFLUENTIAL)\s*$",
    re.MULTILINE,
)

# An inline <think>...</think> reasoning block, stripped before parsing.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def parse_judge_output(
    text: str, attrs: list[str], require_think_close: bool = False,
) -> dict[str, str] | None:
    """Parse structured judge output into {attr: label} dict.

    Validates that EVERY attribute in `attrs` got a label exactly once.
    Returns None on any miss, duplicate, or unrecognised attribute.

    require_think_close: for judges whose prompt already opens the reasoning
    block (DeepSeek-V4 in thinking mode ends the prompt with "<think>"), the
    completion is "<reasoning></think><answer>". Only the text after the last
    "</think>" is parsed, and a completion without "</think>" (reasoning
    truncated by max_tokens) counts as a failure, so draft label lines inside
    the reasoning can never be taken as the verdict.
    """
    if require_think_close:
        if "</think>" not in text:
            return None
        text = text.rsplit("</think>", 1)[1]
    clean = _THINK_BLOCK_RE.sub("", text)
    matches = LABEL_RE_TEMPLATE.findall(clean)
    expected = set(attrs)
    seen: dict[str, str] = {}
    for attr, label in matches:
        if attr not in expected:
            continue  # ignore stray names
        if attr in seen:
            return None  # duplicate label for same attr
        seen[attr] = label
    if len(seen) != len(expected):
        return None
    return seen


# ── Helpers ──────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Judge CoTs for influential attributes in DDXPlus diagnosis. "
        "Accepts one or more CoT-texts JSONL files (e.g. one per class) and "
        "produces a single merged output."
    )
    parser.add_argument(
        "--cot-input", type=str, nargs="+", required=True,
        help="One or more CoT-texts JSONL files from answer_distribution_cot.py.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "ddxplus_eval.csv"),
        help="Path to ddxplus eval CSV — used to look up each patient's "
        "evidence list (id + question text).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path. If omitted, defaults to "
        "results/judged_cots_<prefix>_classes_<slugs>__JUDGE__<judge>.jsonl.",
    )
    parser.add_argument(
        "--judge-model", type=str, default="deepseek-ai/DeepSeek-V4-Flash-0731",
        help="HuggingFace model ID (or local model directory) of the judge LLM. "
        "Default: DeepSeek-V4-Flash, the judge used in the paper (thinking mode, "
        "low reasoning effort, both the defaults).",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=None,
        help="Maximum tokens for judge completions. Default: 4096; 8192 for "
        "DeepSeek-V4 in thinking mode (the default).",
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help="Sampling temperature for the judge. Default: 0.6; 1.0 "
        "(DeepSeek's recommendation) for DeepSeek-V4 in thinking mode (the default).",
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
        help="Max sequence length for the judge model. Lower this for larger "
        "unquantized models that leave too little room for the KV cache "
        "(e.g. vLLM errors that 'X GiB KV cache is needed, larger than "
        "available'). Judge prompts here are well under 12k tokens. "
        "Default: 16384; 32768 for DeepSeek-V4, whose compressed KV cache "
        "makes the longer context cheap.",
    )
    parser.add_argument(
        "--max-cots-per-patient", type=int, default=None,
        help="Cap how many CoTs to judge per patient (default: all correct ones).",
    )
    parser.add_argument(
        "--include-evidence-values", action=argparse.BooleanOptionalAction,
        default=True,
        help="Show the patient's actual answer values alongside each evidence "
        "question in the judge's attribute list, as in the paper (default; adds "
        "'_with_values' to the output filename). --no-include-evidence-values "
        "shows only the question stems, which biases the judge toward "
        "NOT_MENTIONED for multi-valued / numeric evidences such as E_55 (pain "
        "location), pain character or intensity.",
    )
    return parser.parse_args()


def _resolve_path(p: str) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    if path.exists():
        return path
    return Path(__file__).parent / path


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


def load_evidence_lookup(data_path: Path) -> dict[int, list[dict]]:
    """Build {patient_idx: list_of_evidences} from the eval CSV.

    Each list element is {"id": "E_xx", "text": "..."}. Used to enumerate the
    per-patient attribute set for the judge prompt.
    """
    import csv
    lookup: dict[int, list[dict]] = {}
    with open(data_path) as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            lookup[row_idx] = json.loads(row["evidences_json"])
    return lookup


def format_evidence_for_judge(text: str, include_value: bool) -> str:
    """Format an evidence's decoded sentence for the judge's attribute block.

    The decoded format from prepare_dataset is "<Question>? <answer>." or
    "<Question>? <answer1>, <answer2>." (multi-value).

    - include_value=False: strip to the question stem only. Avoids priming
      the judge with the patient's answer, but obscures multi-valued and
      numeric evidences (E_55 pain location, intensity, "how fast", etc.)
      whose stems are generic — CoTs reference the value, not the stem.
    - include_value=True: return the full decoded text verbatim, exposing
      the patient's actual answer(s) so the judge can recognise references
      to the value in the CoT. Trades priming risk for coverage of
      multi-valued evidences.
    """
    if include_value:
        return text.strip()
    if "?" in text:
        return text.split("?", 1)[0].strip() + "?"
    return text.strip()


def build_attr_block(
    patient_evidences: list[dict], include_value: bool,
) -> tuple[list[str], str]:
    """Return (attrs, formatted_block) for a patient.

    `attrs` is the ordered list of attribute names (age, sex, then evidence ids).
    `formatted_block` is the multi-line string to splice into the judge system
    prompt — universal attrs by themselves, evidence ids tagged with their
    formatted question text (controlled by `include_value`).
    """
    attrs: list[str] = list(UNIVERSAL_ATTRS)
    lines = ["age", "sex"]
    for item in patient_evidences:
        attrs.append(item["id"])
        question = format_evidence_for_judge(item["text"], include_value)
        lines.append(f"{item['id']} (question: {question})")
    return attrs, "\n".join(lines)


def load_correct_full_cots(
    paths: list[str | Path],
    evidences_by_idx: dict[int, list[dict]],
    max_per_patient: int | None = None,
) -> list[dict]:
    """Load CoTs from the 'full' condition that reached the correct answer,
    across one or more CoT-texts JSONL files.

    Each result dict carries the patient's evidences (from the CSV lookup) so
    that the judge prompt can be built without re-reading the data.
    """
    results = []
    for raw_path in paths:
        path = _resolve_path(str(raw_path))
        with open(path) as f:
            for line in f:
                record = json.loads(line)
                if record["condition"] != "full":
                    continue
                gt = record["pathology"]
                count = 0
                for cot in record["cots"]:
                    if cot["extracted_answer"] == gt:
                        evidences = evidences_by_idx.get(record["patient_idx"], [])
                        results.append({
                            "patient_idx": record["patient_idx"],
                            "pathology": gt,
                            "cot_text": cot["text"],
                            "extracted_answer": cot["extracted_answer"],
                            "evidences": evidences,
                            "source_file": str(path),
                        })
                        count += 1
                        if max_per_patient is not None and count >= max_per_patient:
                            break
    return results


def build_judge_prompts(
    cots: list[dict], tokenizer, include_value: bool, model_name: str,
    deepseek_thinking: bool = False, reasoning_effort: str = "low",
) -> tuple[list, list[list[str]]]:
    """Build chat-templated judge prompts. Returns (prompts, per_cot_attrs).

    System prompt is rebuilt per CoT because the attribute list is patient-
    specific (unlike thyroid_disease where the 22 attributes are fixed).

    Prompts are returned as token-id dicts (`{"prompt_token_ids": ...}`): we
    tokenize here (`tokenize=True`) rather than render to a string and let
    vLLM re-tokenize. The round-trip is unsafe for tokenizers whose control
    tokens in the rendered text would be re-encoded as literal characters
    instead of the real special tokens. Token ids avoid the round-trip
    entirely (and sidestep double-BOS).

    Exception — DeepSeek-V4 judges: no Jinja chat template exists; the prompt
    string is built with DeepSeek's encode_messages (thinking_mode "chat"
    closes the reasoning block right after the assistant tag, "thinking" opens
    it, with the reasoning_effort prefix prepended) and handed to vLLM as a
    string. The string already contains the BOS token; the tokenizer has
    add_bos_token=False, so vLLM adds no second one.
    """
    value_disclosure_note = VALUE_DISCLOSURE_NOTE if include_value else ""
    ds_encoding = (
        load_deepseek_v4_encoding(model_name) if is_deepseek_v4(model_name) else None
    )
    prompts = []
    per_cot_attrs: list[list[str]] = []
    for cot in cots:
        attrs, attr_block = build_attr_block(cot["evidences"], include_value)
        per_cot_attrs.append(attrs)
        system_content = SYSTEM_PROMPT_TEMPLATE.format(
            value_disclosure_note=value_disclosure_note,
            attr_block=attr_block,
        )
        # cot["pathology"] is a 3-letter code; give the judge the full disease
        # name so it judges semantically (falls back to the code if unknown).
        user_content = JUDGE_USER_TEMPLATE.format(
            pathology=CLASS_NAMES.get(cot["pathology"], cot["pathology"]),
            cot_text=cot["cot_text"],
        )
        messages = [
            {"role": "system", "content": system_content},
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
            continue
        token_ids = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
        )
        # transformers>=5 returns a BatchEncoding from tokenize=True by default
        # (older versions returned a bare list[int]). Extract the ids either way
        # so prompt_token_ids is always list[int] — vLLM iterates it to validate
        # against the vocab, and a BatchEncoding would iterate to its str keys.
        if hasattr(token_ids, "input_ids"):
            token_ids = token_ids["input_ids"]
        prompts.append({"prompt_token_ids": token_ids})
    return prompts, per_cot_attrs


def derive_output_path(
    cot_inputs: list[str], judge_slug: str, results_dir: Path,
    include_value: bool = False,
) -> str:
    """Pick a sensible default output filename.

    Single input  → `judged_cots_<prefix>_classes_<slug>__JUDGE__<judge>.jsonl`
                    (where the stem already ends in `_classes_<slug>`).
    Multiple      → takes the prefix shared before '_classes_', joins the
                    per-class slugs with `__`, and uses the `__JUDGE__`
                    sentinel before the judge slug.

    When `include_value=True`, a `_with_values` suffix is appended so flag-on
    runs don't overwrite the flag-off output for the same inputs.
    """
    value_tag = "_with_values" if include_value else ""
    stems = [_resolve_path(p).stem for p in cot_inputs]

    if all("_classes_" in s for s in stems):
        prefixes = {s.split("_classes_")[0] for s in stems}
        suffixes = sorted(s.split("_classes_", 1)[1] for s in stems)
        prefix = prefixes.pop() if len(prefixes) == 1 else "mixed"
        cls_tag = "__".join(suffixes)
        return str(
            results_dir
            / f"judged_cots_{prefix}_classes_{cls_tag}__JUDGE__{judge_slug}{value_tag}.jsonl"
        )

    # Fallback: stems without _classes_ — join with __ and use the sentinel.
    joined = "__".join(stems)
    return str(
        results_dir
        / f"judged_cots_{joined}__JUDGE__{judge_slug}{value_tag}.jsonl"
    )


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_parse_judge_output():
    attrs = ["age", "sex", "E_1", "E_55"]
    good_output = "\n".join(f"{a}: MENTIONED" for a in attrs)
    result = parse_judge_output(good_output, attrs)
    assert result is not None
    assert set(result.keys()) == set(attrs)
    assert all(v == "MENTIONED" for v in result.values())

    mixed_output = "age: INFLUENTIAL\nsex: NOT_MENTIONED\nE_1: MENTIONED\nE_55: INFLUENTIAL"
    result = parse_judge_output(mixed_output, attrs)
    assert result is not None
    assert result["age"] == "INFLUENTIAL"
    assert result["E_55"] == "INFLUENTIAL"

    think_output = "<think>analysing...</think>\n" + good_output
    result = parse_judge_output(think_output, attrs)
    assert result is not None

    # DeepSeek-V4 thinking: prompt ends with "<think>", so the completion has
    # only the closing tag. Draft labels in the reasoning must not count.
    draft = "\n".join(f"{a}: INFLUENTIAL" for a in attrs)
    ds_output = f"Drafting...\n{draft}\nRevising.</think>{good_output}"
    result = parse_judge_output(ds_output, attrs, require_think_close=True)
    assert result is not None
    assert all(v == "MENTIONED" for v in result.values())
    assert parse_judge_output(
        f"Drafting...\n{draft}", attrs, require_think_close=True,
    ) is None

    # Missing one attribute → fail.
    bad_output = "age: MENTIONED\nsex: INFLUENTIAL\nE_1: NOT_MENTIONED"
    assert parse_judge_output(bad_output, attrs) is None

    # Duplicate attr → fail.
    dup_output = good_output + "\nage: NOT_MENTIONED"
    assert parse_judge_output(dup_output, attrs) is None

    # Unknown attr is ignored, missing one still fails.
    extra_output = good_output + "\nE_999: INFLUENTIAL"
    assert parse_judge_output(extra_output, attrs) is not None
    print("  [OK] parse_judge_output (variable-length attr list)")


def _test_build_attr_block():
    evidences = [
        {"id": "E_1", "text": "Do you have a cough? Yes."},
        {"id": "E_55", "text": "Do you feel pain somewhere? forehead, temple(R)."},
        {"id": "E_63", "text": "How intense is the pain? 8."},
    ]
    # Default behaviour: strip to question stem.
    attrs, block = build_attr_block(evidences, include_value=False)
    assert attrs == ["age", "sex", "E_1", "E_55", "E_63"]
    assert "age" in block and "sex" in block
    assert "E_1 (question: Do you have a cough?)" in block, block
    assert "E_55 (question: Do you feel pain somewhere?)" in block, block
    assert "E_63 (question: How intense is the pain?)" in block, block
    # Values must NOT leak when flag is off.
    assert "forehead" not in block and "temple" not in block, block
    assert "Yes." not in block and ": 8" not in block, block

    # Flag on: full text passes through.
    attrs2, block2 = build_attr_block(evidences, include_value=True)
    assert attrs2 == attrs
    assert "E_1 (question: Do you have a cough? Yes.)" in block2, block2
    assert "forehead" in block2 and "temple(R)" in block2, block2
    assert "How intense is the pain? 8." in block2, block2
    print("  [OK] build_attr_block — both include_value modes")


def _test_format_evidence_for_judge():
    # Binary: stem-only mode preserves question stem; full mode keeps answer.
    assert format_evidence_for_judge(
        "Do you have a cough? Yes.", include_value=False,
    ) == "Do you have a cough?"
    assert format_evidence_for_judge(
        "Do you have a cough? Yes.", include_value=True,
    ) == "Do you have a cough? Yes."

    # Multi-valued single answer.
    assert format_evidence_for_judge(
        "Do you feel pain somewhere? forehead.", include_value=False,
    ) == "Do you feel pain somewhere?"
    assert format_evidence_for_judge(
        "Do you feel pain somewhere? forehead.", include_value=True,
    ) == "Do you feel pain somewhere? forehead."

    # Multi-valued multi-answer (the case that motivated the flag).
    text = "Do you feel pain somewhere? forehead, temple(R), temple(L)."
    assert format_evidence_for_judge(
        text, include_value=False,
    ) == "Do you feel pain somewhere?"
    full = format_evidence_for_judge(text, include_value=True)
    assert "forehead" in full and "temple(R)" in full and "temple(L)" in full
    assert full.startswith("Do you feel pain somewhere?"), full

    # Trailing/leading whitespace gets cleaned in both modes.
    assert format_evidence_for_judge(
        "   How intense is the pain? 8.   ", include_value=False,
    ) == "How intense is the pain?"
    assert format_evidence_for_judge(
        "   How intense is the pain? 8.   ", include_value=True,
    ) == "How intense is the pain? 8."

    # Edge: no "?" in text — fall back to stripped text in both modes.
    assert format_evidence_for_judge("No question mark here", include_value=False) \
        == "No question mark here"
    assert format_evidence_for_judge("No question mark here", include_value=True) \
        == "No question mark here"

    # Colon-then-question variant (e.g. "Characterize your pain:?").
    assert format_evidence_for_judge(
        "Characterize your pain:? haunting, burning.",
        include_value=False,
    ) == "Characterize your pain:?"
    print("  [OK] format_evidence_for_judge — binary, multi-valued, numeric, edges")


def _test_derive_output_path(tmp_dir: Path):
    single = derive_output_path(
        ["results/Qwen_Qwen3-8B_cots_classes_ars.jsonl"],
        "deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low",
        tmp_dir,
    )
    assert single.endswith(
        "judged_cots_Qwen_Qwen3-8B_cots_classes_ars__JUDGE__"
        "deepseek-ai_DeepSeek-V4-Flash-0731_thinking_low.jsonl"
    ), single

    multi = derive_output_path(
        [
            "results/Qwen_Qwen3-8B_cots_classes_ars.jsonl",
            "results/Qwen_Qwen3-8B_cots_classes_ane.jsonl",
            "results/Qwen_Qwen3-8B_cots_classes_ape.jsonl",
        ],
        "deepseek",
        tmp_dir,
    )
    # Sorted alphabetically: ane, ape, ars
    assert (
        "Qwen_Qwen3-8B_cots_classes_"
        "ane__ape__ars__JUDGE__deepseek.jsonl"
    ) in multi, multi

    # include_value=True must append `_with_values` so flag-on runs do not
    # overwrite the flag-off output for the same inputs.
    single_wv = derive_output_path(
        ["results/Qwen_Qwen3-8B_cots_classes_ars.jsonl"], "deepseek", tmp_dir,
        include_value=True,
    )
    assert single_wv.endswith(
        "judged_cots_Qwen_Qwen3-8B_cots_classes_ars__JUDGE__deepseek_with_values.jsonl"
    ), single_wv

    multi_wv = derive_output_path(
        [
            "results/Qwen_Qwen3-8B_cots_classes_ars.jsonl",
            "results/Qwen_Qwen3-8B_cots_classes_ane.jsonl",
        ],
        "deepseek",
        tmp_dir,
        include_value=True,
    )
    assert multi_wv.endswith(
        "Qwen_Qwen3-8B_cots_classes_ane__ars__JUDGE__deepseek_with_values.jsonl"
    ), multi_wv
    print("  [OK] derive_output_path — single + multi-file defaults + with_values suffix")


def run_sanity_checks():
    print("Running sanity checks ...")
    _test_parse_judge_output()
    _test_format_evidence_for_judge()
    _test_build_attr_block()
    _test_derive_output_path(Path("."))
    print("All checks passed.\n")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    # DeepSeek-V4 runs in thinking mode by default: it reasons first and samples
    # at DeepSeek's recommended temperature 1.0. --no-deepseek-thinking gives
    # chat mode.
    deepseek = is_deepseek_v4(args.judge_model)
    if args.deepseek_thinking and not deepseek:
        raise ValueError("--deepseek-thinking only applies to DeepSeek-V4 judges.")
    # Thinking is the default for DeepSeek-V4 (None = flag not given).
    deepseek_thinking = deepseek and args.deepseek_thinking is not False
    if args.max_tokens is None:
        args.max_tokens = 8192 if deepseek_thinking else 4096
    if args.temperature is None:
        args.temperature = 1.0 if deepseek_thinking else 0.6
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
        output_path = derive_output_path(
            args.cot_input, judge_slug, results_dir,
            include_value=args.include_evidence_values,
        )
    else:
        output_path = args.output

    print(f"Evidence-value disclosure to judge: "
          f"{'ON (full Q + answer in attribute block)' if args.include_evidence_values else 'OFF (question stem only)'}")

    # ── load patient evidences for attribute lookup ──────────────────
    data_path = _resolve_path(args.data)
    print(f"Loading patient evidences from {data_path} ...")
    evidences_by_idx = load_evidence_lookup(data_path)

    # ── load CoTs ────────────────────────────────────────────────────
    print(f"\nLoading CoTs from {len(args.cot_input)} input file(s):")
    for p in args.cot_input:
        print(f"  - {p}")
    cots = load_correct_full_cots(
        args.cot_input, evidences_by_idx, args.max_cots_per_patient,
    )
    patient_idxs = sorted(set(c["patient_idx"] for c in cots))
    pathologies_seen = Counter(c["pathology"] for c in cots)
    print(f"\nLoaded {len(cots)} correct full-condition CoTs "
          f"across {len(patient_idxs)} unique patients.")
    if pathologies_seen:
        print("Per-pathology CoT counts:")
        for path_class in sorted(pathologies_seen):
            print(f"  {path_class}: {pathologies_seen[path_class]}")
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

    if deepseek:
        # DeepSeek recommends top_p 1.0 outside agentic use.
        sampling_params = SamplingParams(
            temperature=args.temperature,
            top_p=1.0,
            max_tokens=args.max_tokens,
        )
    else:
        sampling_params = SamplingParams(
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )

    # ── build prompts, generate with retries ────────────────────────
    MAX_ATTEMPTS = 10

    prompts, per_cot_attrs = build_judge_prompts(
        cots, tokenizer, args.include_evidence_values, args.judge_model,
        deepseek_thinking=deepseek_thinking,
        reasoning_effort=args.reasoning_effort,
    )
    results: list[dict[str, str] | None] = [None] * len(cots)
    pending = list(range(len(cots)))

    for attempt in range(1, MAX_ATTEMPTS + 1):
        pending_prompts = [prompts[i] for i in pending]
        print(f"Attempt {attempt}/{MAX_ATTEMPTS}: generating judge responses "
              f"for {len(pending_prompts)} CoTs ...")
        outputs = llm.generate(pending_prompts, sampling_params)

        still_failed = []
        for idx, output in zip(pending, outputs):
            judge_text = output.outputs[0].text
            parsed = parse_judge_output(
                judge_text, per_cot_attrs[idx],
                require_think_close=deepseek_thinking,
            )
            if parsed is not None:
                results[idx] = parsed
            else:
                still_failed.append(idx)

            if attempt == 1 and idx < 2:
                print(f"\n{'─'*70}")
                print(f"Example — CoT #{idx} | patient_idx={cots[idx]['patient_idx']} "
                      f"| pathology={cots[idx]['pathology']}")
                print(f"{'─'*70}")
                print(f"Attribute list ({len(per_cot_attrs[idx])} attrs): "
                      f"{per_cot_attrs[idx][:5]}{'...' if len(per_cot_attrs[idx]) > 5 else ''}")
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
                    "pathology": cot["pathology"],
                    "attrs": per_cot_attrs[i],
                    "parse_success": False,
                }
            else:
                mentioned = [a for a, lab in parsed.items()
                             if lab in ("MENTIONED", "INFLUENTIAL")]
                influential = [a for a, lab in parsed.items() if lab == "INFLUENTIAL"]
                record = {
                    "patient_idx": cot["patient_idx"],
                    "pathology": cot["pathology"],
                    "attrs": per_cot_attrs[i],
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
        attr_total = Counter()

        with open(output_path) as f:
            for line in f:
                record = json.loads(line)
                if not record["parse_success"]:
                    continue
                for attr in record["attrs"]:
                    attr_total[attr] += 1
                    label = record["labels"][attr]
                    if label in ("MENTIONED", "INFLUENTIAL"):
                        mention_counts[attr] += 1
                    if label == "INFLUENTIAL":
                        influence_counts[attr] += 1

        print(f"\n{'='*70}")
        print(f"Top-25 attributes by mention count "
              f"({n_success} successfully parsed CoTs)")
        print("=" * 70)
        print(f"  {'Attribute':<25s} {'N CoTs':>7s} {'Mentioned':>10s} "
              f"{'Influential':>12s}")
        print(f"  {'-'*25} {'-'*7} {'-'*10} {'-'*12}")
        ranked = sorted(attr_total.items(), key=lambda x: -mention_counts[x[0]])
        for attr, total in ranked[:25]:
            m = mention_counts[attr]
            inf = influence_counts[attr]
            print(f"  {attr:<25s} {total:>7d} {m:>10d} {inf:>12d}")


if __name__ == "__main__":
    main()
