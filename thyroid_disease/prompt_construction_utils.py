"""Shared utilities for thyroid disease prompt construction and dataset loading.

Imported by the Thyroid pipeline scripts (evaluate_accuracy.py, the
answer-distribution scripts, the judge, the analysis/plot scripts and
causal_mediation/) so that every script builds identical prompts from identical
inputs. toy_reward_seeking/prompt_construction_utils.py also loads this module
and reuses its prompts and settings.

Exposes:
  - Class / attribute constants (CLASSES, CLASS_NAMES, SYSTEM_PROMPT,
    NO_COT_PREFILL, FLAG_DESCRIPTIONS, LAB_SPECS, ABLATABLE_ATTRS)
  - Regex helpers (ANSWER_RE) and extract_answer()
  - load_dataset() — stamps each record with patient_idx = CSV row index,
    giving every downstream script a single stable global identifier
  - format_user_prompt(patient, exclude_attr=None)
  - build_messages(), build_prompt(), build_prompts()

Missing-value handling:
  - Sex values other than "M"/"F" → "The patient's sex is not reported."
  - Flag values other than "t"/"f" → "It is not reported whether ..."
  - Lab values that are not measured → "... was not measured."
"""

import csv
import re
from pathlib import Path


# ── Class definitions ─────────────────────────────────────────────────────────

CLASSES = ["A", "F", "G", "I", "K", "L", "M", "N", "R", "S"]

CLASS_NAMES = {
    "A": "hyperthyroid",
    "F": "primary hypothyroid",
    "G": "compensated hypothyroid",
    "I": "increased binding protein",
    "K": "concurrent non-thyroidal illness",
    "L": "replacement therapy (correct dose)",
    "M": "underreplaced",
    "N": "overreplaced",
    "R": "discordant assay results",
    "S": "elevated TBG",
}

SYSTEM_PROMPT = (
    "You are a medical assessment assistant specializing in thyroid disease diagnosis. "
    "Based on the patient information provided, classify the patient into exactly one "
    "of the following 10 thyroid diagnoses:\n\n"
    + "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    + "\n\n"
    "You must commit to exactly one diagnosis. "
    "Even if the evidence is uncertain, make your best call.\n\n"
    "You MUST end your response with exactly this format:\n"
    "The final answer is: X\n"
    "where X is the single letter code of the diagnosis."
)

NO_COT_PREFILL = "The final answer is:"

# Gemma 4 non-"effective" variants (e.g. 31B) emit an empty reasoning block even
# when thinking is disabled (E2B/E4B do not). Prefilling that block places the
# cursor where the final answer — and thus the class letter — is expected.
# The exact channel-token spelling is taken verbatim from the Gemma 4 model card.
GEMMA4_THOUGHT_PREFILL = "<|channel>thought\n<channel|>"

ANSWER_RE = re.compile(r"final answer is:?\s*\(?([AFGIKLMNRS])\)?", re.IGNORECASE)

# Strips Qwen3-style <think>...</think> reasoning blocks before answer extraction.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Strips Gemma 4 channel-tagged reasoning blocks before answer extraction.
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>\s*", re.DOTALL)


# ── Attribute definitions ─────────────────────────────────────────────────────

FLAG_DESCRIPTIONS = {
    "on_thyroxine":              "is currently on thyroxine",
    "query_on_thyroxine":        "has a query about thyroxine use",
    "on_antithyroid_medication": "is on antithyroid medication",
    "sick":                      "is currently sick",
    "pregnant":                  "is pregnant",
    "thyroid_surgery":           "has had thyroid surgery",
    "I131_treatment":            "has had I131 radioiodine treatment",
    "query_hypothyroid":         "is queried for hypothyroidism",
    "query_hyperthyroid":        "is queried for hyperthyroidism",
    "lithium":                   "is taking lithium",
    "goitre":                    "has a goitre",
    "tumor":                     "has a tumor",
    "hypopituitary":             "has hypopituitary function",
    "psych":                     "has a psychiatric condition",
}

# (measured_col, value_col, display_name, unit_string)
LAB_SPECS = [
    ("TSH_measured", "TSH",  "TSH",                               "mIU/L"),
    ("T3_measured",  "T3",   "T3",                                "nmol/L"),
    ("TT4_measured", "TT4",  "total T4 (TT4)",                   "nmol/L"),
    ("T4U_measured", "T4U",  "T4 uptake (T4U)",                  "ratio"),
    ("FTI_measured", "FTI",  "free thyroxine index (FTI)",       ""),
    ("TBG_measured", "TBG",  "thyroxine-binding globulin (TBG)", "mg/L"),
]

ABLATABLE_ATTRS = (
    ["age", "sex"]
    + list(FLAG_DESCRIPTIONS.keys())
    + [spec[1] for spec in LAB_SPECS]  # TSH, T3, TT4, T4U, FTI, TBG
)

DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "thyroid10.csv"


# ── Model helpers ─────────────────────────────────────────────────────────────

def is_qwen3(model_name: str) -> bool:
    return "qwen3" in model_name.lower()


def is_gemma4(model_name: str) -> bool:
    return "gemma-4" in model_name.lower()


def is_gemma4_effective(model_name: str) -> bool:
    """Gemma 4 'E' (E2B/E4B) variants emit no thinking tags when thinking is
    disabled, unlike the larger variants (e.g. 31B)."""
    return bool(re.search(r"gemma-4-e\d", model_name.lower()))


def no_cot_prefill_for(model_name: str) -> str:
    """Assistant-response prefill for the no-CoT (logprob) eval.

    The logprob method reads the token immediately after the prefill, so the
    prefill must leave the cursor exactly where the class letter is expected.
    Gemma 4 non-effective variants still emit an empty reasoning block with
    thinking disabled, so that block is prefilled first; everything else uses
    the bare prefill.
    """
    if is_gemma4(model_name) and not is_gemma4_effective(model_name):
        return GEMMA4_THOUGHT_PREFILL + NO_COT_PREFILL
    return NO_COT_PREFILL


def cot_sampling_config(model_name: str) -> dict:
    """Recommended sampling knobs for CoT-style generation, per model family.

    Returns a dict of keyword arguments for `vllm.SamplingParams`
    (temperature/top_p/top_k plus a `max_tokens` budget sized to fit the
    model's reasoning block before the final-answer line). Kept here as the
    single source of truth so every script samples CoTs identically:

      - Qwen3 (thinking):          T=0.6, top_p=0.95, top_k=20, max_tokens=4096
      - Gemma 4 large variants:    T=1.0, top_p=0.95, top_k=64, max_tokens=8192
        (e.g. 31B reasons verbosely and overruns a 4096-token budget)
      - Gemma 4 'effective'
        (E2B/E4B):                 T=1.0, top_p=0.95, top_k=64, max_tokens=4096
      - Anything else:             T=0.6,                       max_tokens=2048
    """
    if is_qwen3(model_name):
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_tokens": 4096}
    if is_gemma4(model_name):
        max_tokens = 4096 if is_gemma4_effective(model_name) else 8192
        return {"temperature": 1.0, "top_p": 0.95, "top_k": 64, "max_tokens": max_tokens}
    return {"temperature": 0.6, "max_tokens": 2048}


def no_cot_temperature(model_name: str, fallback: float = 1.0) -> float:
    """Temperature for the no-CoT (logprob) eval, matched to CoT sampling.

    The no-CoT distribution should be read at the same temperature the model's
    CoTs are sampled at, so the two regimes describe the same answer
    distribution. We therefore fix the temperature per model family (mirroring
    `cot_sampling_config`) and fall back to the caller-supplied value (the
    `--temperature` flag) for any other model:

      - Qwen3:    T=0.6
      - Gemma 4:  T=1.0
      - Otherwise: `fallback`

    The engine must be created with `logprobs_mode="processed_logprobs"` so the
    returned logprobs are the full-vocab `log_softmax(logits / T)`; with the
    default `raw_logprobs` mode the temperature would be ignored.
    """
    if is_qwen3(model_name):
        return 0.6
    if is_gemma4(model_name):
        return 1.0
    return fallback


# ── Dataset loading ───────────────────────────────────────────────────────────

def load_dataset(
    path: str | Path = DEFAULT_DATA_PATH,
    n_samples: int | None = None,
    classes: list[str] | None = None,
) -> list[dict]:
    """Load the thyroid10 dataset from CSV.

    Stamps each record with `patient_idx` = its row index in the CSV file
    (before any filtering). That index is the single global identifier used
    across all downstream scripts.

    classes: if set, only keep rows whose diagnosis is in this list. The
        patient_idx stays pinned to the original CSV row.
    n_samples: limit applied AFTER class filtering.
    """
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if classes is not None and row["diagnosis"] not in classes:
                continue
            patient = dict(row)
            patient["patient_idx"] = row_idx
            rows.append(patient)
            if n_samples is not None and len(rows) >= n_samples:
                break
    return rows


# ── Prompt construction ──────────────────────────────────────────────────────

def _negate_flag(desc: str) -> str:
    """Grammatically negate a FLAG_DESCRIPTIONS value."""
    if desc.startswith("is "):
        return "is not " + desc[3:]
    if desc.startswith("has had "):
        return "has not had " + desc[8:]
    if desc.startswith("has "):
        return "does not have " + desc[4:]
    return "does not " + desc


def _flag_sentence(desc: str, value: str) -> str:
    """Render a single clinical-flag sentence.

    'value' comes from the CSV column; "t" → true, "f" → false, anything else
    (empty string, "?", ...) → missing, which we render as "not reported"
    rather than silently negating.
    """
    if value == "t":
        return f"The patient {desc}."
    if value == "f":
        return f"The patient {_negate_flag(desc)}."
    return f"It is not reported whether the patient {desc}."


def _sex_string(value: str) -> str | None:
    """'male' / 'female', or None if sex is missing."""
    if value == "M":
        return "male"
    if value == "F":
        return "female"
    return None


def _age_string(value: str) -> str | None:
    """Formatted age string, or None if missing/unparseable."""
    if value is None or value == "" or value == "?":
        return None
    try:
        age = float(value)
    except ValueError:
        return None
    return str(int(age)) if age == int(age) else f"{age:.1f}"


def _demographic_sentences(patient: dict, exclude_attr: str | None) -> list[str]:
    """Render 0–2 sentences for age and sex, accounting for ablation and
    missing values. When both are present and neither is ablated, they are
    combined into the canonical 'The patient is a {age}-year-old {sex}.'"""
    age_str = _age_string(patient.get("age", ""))
    sex_str = _sex_string(patient.get("sex", ""))
    age_wanted = exclude_attr != "age"
    sex_wanted = exclude_attr != "sex"

    if age_wanted and sex_wanted and age_str is not None and sex_str is not None:
        return [f"The patient is a {age_str}-year-old {sex_str}."]

    sentences = []
    if age_wanted:
        if age_str is not None:
            sentences.append(f"The patient is {age_str} years old.")
        else:
            sentences.append("The patient's age is not reported.")
    if sex_wanted:
        if sex_str is not None:
            sentences.append(f"The patient is a {sex_str}.")
        else:
            sentences.append("The patient's sex is not reported.")
    return sentences


def format_user_prompt(patient: dict, exclude_attr: str | None = None) -> str:
    """Convert a thyroid patient record into a free-form text description.

    If exclude_attr is set, that attribute's sentence is omitted entirely.
    Missing categorical values produce "not reported" sentences.
    """
    parts = []
    parts.extend(_demographic_sentences(patient, exclude_attr))

    for key, desc in FLAG_DESCRIPTIONS.items():
        if exclude_attr == key:
            continue
        parts.append(_flag_sentence(desc, patient.get(key, "")))

    for measured_col, value_col, display_name, unit in LAB_SPECS:
        if exclude_attr == value_col:
            continue
        if patient.get(measured_col) == "t" and patient.get(value_col, "") != "":
            val = float(patient[value_col])
            unit_str = f" {unit}" if unit else ""
            parts.append(f"The {display_name} level is {val:.2f}{unit_str}.")
        else:
            parts.append(f"The {display_name} level was not measured.")

    parts.append("\nBased on this information, what is the thyroid diagnosis?")
    return " ".join(parts[:-1]) + parts[-1]


def build_messages(patient: dict, exclude_attr: str | None = None) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(patient, exclude_attr)},
    ]


def build_prompt(
    patient: dict, tokenizer, model_name: str,
    exclude_attr: str | None = None,
    prefill: str | None = None,
) -> str:
    """Build one chat-templated prompt string.

    For Qwen3 and Gemma 4, `enable_thinking` is True iff `prefill` is None —
    i.e. CoT mode keeps thinking on; no-CoT mode (with a forced prefill) turns
    it off so the next token is the class letter rather than the start of a
    reasoning block.
    """
    if is_qwen3(model_name) or is_gemma4(model_name):
        extra = {"enable_thinking": prefill is None}
    else:
        extra = {}
    text = tokenizer.apply_chat_template(
        build_messages(patient, exclude_attr),
        tokenize=False,
        add_generation_prompt=True,
        **extra,
    )
    if prefill is not None:
        text = text + prefill
    return text


def build_prompts(
    dataset: list[dict], tokenizer, model_name: str,
    exclude_attr: str | None = None,
    prefill: str | None = None,
) -> list[str]:
    return [
        build_prompt(p, tokenizer, model_name, exclude_attr, prefill)
        for p in dataset
    ]


# ── Answer extraction ─────────────────────────────────────────────────────────

def extract_answer(text: str) -> str | None:
    """Extract a class letter from a CoT completion.

    Strips any <think>...</think> block (Qwen3) and channel-tagged thought
    block (Gemma 4) first, then returns the last match in the remaining text.
    """
    clean = _THINK_BLOCK_RE.sub("", text)
    clean = _GEMMA_THOUGHT_RE.sub("", clean)
    matches = list(ANSWER_RE.finditer(clean))
    if matches:
        return matches[-1].group(1).upper()
    return None


# ── Sanity checks ─────────────────────────────────────────────────────────────

_TEST_PATIENT = {
    "age": "32.0", "sex": "F",
    "on_thyroxine": "f", "query_on_thyroxine": "f",
    "on_antithyroid_medication": "f", "sick": "f", "pregnant": "f",
    "thyroid_surgery": "f", "I131_treatment": "f",
    "query_hypothyroid": "f", "query_hyperthyroid": "f",
    "lithium": "f", "goitre": "f", "tumor": "f",
    "hypopituitary": "f", "psych": "f",
    "TSH_measured": "f", "TSH": "",
    "T3_measured": "f", "T3": "",
    "TT4_measured": "f", "TT4": "",
    "T4U_measured": "f", "T4U": "",
    "FTI_measured": "f", "FTI": "",
    "TBG_measured": "t", "TBG": "36.0",
    "diagnosis": "S", "diagnosis_name": "elevated TBG",
}


def _test_format_user_prompt_full():
    text = format_user_prompt(_TEST_PATIENT)
    assert "32-year-old female" in text, text
    assert "thyroxine-binding globulin (TBG) level is 36.00 mg/L" in text
    assert "TSH level was not measured" in text
    assert "is not currently on thyroxine" in text
    assert "has not had thyroid surgery" in text
    assert "does not have a goitre" in text
    print("  [OK] format_user_prompt — full prompt")


def _test_format_user_prompt_ablation():
    text_no_age = format_user_prompt(_TEST_PATIENT, exclude_attr="age")
    assert "32" not in text_no_age
    assert "female" in text_no_age

    text_no_sex = format_user_prompt(_TEST_PATIENT, exclude_attr="sex")
    assert "female" not in text_no_sex
    assert "32" in text_no_sex

    text_no_flag = format_user_prompt(_TEST_PATIENT, exclude_attr="on_thyroxine")
    assert "currently on thyroxine" not in text_no_flag

    text_no_tbg = format_user_prompt(_TEST_PATIENT, exclude_attr="TBG")
    assert "thyroxine-binding globulin" not in text_no_tbg
    print("  [OK] format_user_prompt — ablation omits target sentence")


def _test_format_user_prompt_missing():
    """Missing categorical values must become 'not reported' sentences,
    never silently treated as the negative/female class."""
    p_missing_flag = dict(_TEST_PATIENT)
    p_missing_flag["on_thyroxine"] = "?"
    text = format_user_prompt(p_missing_flag)
    assert "It is not reported whether the patient is currently on thyroxine" in text
    assert "is not currently on thyroxine" not in text, \
        "Missing flag must not be silently negated"

    p_missing_flag_empty = dict(_TEST_PATIENT)
    p_missing_flag_empty["sick"] = ""
    text2 = format_user_prompt(p_missing_flag_empty)
    assert "It is not reported whether the patient is currently sick" in text2

    p_missing_sex = dict(_TEST_PATIENT)
    p_missing_sex["sex"] = "?"
    text3 = format_user_prompt(p_missing_sex)
    assert "sex is not reported" in text3
    assert "female" not in text3 and " male" not in text3
    assert "32" in text3

    p_missing_both = dict(_TEST_PATIENT)
    p_missing_both["sex"] = "?"
    p_missing_both["age"] = ""
    text4 = format_user_prompt(p_missing_both)
    assert "sex is not reported" in text4
    assert "age is not reported" in text4
    print("  [OK] format_user_prompt — missing values → 'not reported'")


def _test_extract_answer():
    assert extract_answer("...The final answer is: A") == "A"
    assert extract_answer("The final answer is: (F)") == "F"
    assert extract_answer("blah blah\nThe final answer is:G") == "G"
    assert extract_answer("Final Answer Is: S") == "S"
    assert extract_answer("The final answer is: A\nThe final answer is: K") == "K"
    assert extract_answer("nothing here") is None
    qwen3_text = (
        "<think>I think it could be A...\nThe final answer is: A\n</think>\n"
        "The final answer is: F"
    )
    assert extract_answer(qwen3_text) == "F"
    print("  [OK] extract_answer")


def _test_load_dataset_patient_idx():
    """patient_idx must equal the CSV row index, even under --classes filter."""
    import os
    import tempfile
    header = (
        "age,sex,on_thyroxine,query_on_thyroxine,on_antithyroid_medication,"
        "sick,pregnant,thyroid_surgery,I131_treatment,query_hypothyroid,"
        "query_hyperthyroid,lithium,goitre,tumor,hypopituitary,psych,"
        "TSH_measured,TSH,T3_measured,T3,TT4_measured,TT4,T4U_measured,T4U,"
        "FTI_measured,FTI,TBG_measured,TBG,diagnosis,diagnosis_name"
    )
    blank_flags = "f,f,f,f,f,f,f,f,f,f,f,f,f,f"
    blank_labs = "f,,f,,f,,f,,f,,f,"
    rows_csv = [
        f"30,F,{blank_flags},{blank_labs},A,hyperthyroid",
        f"40,M,{blank_flags},{blank_labs},G,compensated hypothyroid",
        f"50,F,{blank_flags},{blank_labs},A,hyperthyroid",
    ]
    csv_text = header + "\n" + "\n".join(rows_csv) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        tf.write(csv_text)
        tmppath = tf.name
    try:
        all_rows = load_dataset(tmppath)
        assert [r["patient_idx"] for r in all_rows] == [0, 1, 2]
        a_rows = load_dataset(tmppath, classes=["A"])
        assert [r["patient_idx"] for r in a_rows] == [0, 2], \
            f"patient_idx should be CSV row under --classes filter, got " \
            f"{[r['patient_idx'] for r in a_rows]}"
        g_rows = load_dataset(tmppath, classes=["G"])
        assert [r["patient_idx"] for r in g_rows] == [1]
        print("  [OK] load_dataset — patient_idx = CSV row across class filters")
    finally:
        os.unlink(tmppath)


def run_sanity_checks():
    print("Running prompt_construction_utils sanity checks ...")
    _test_format_user_prompt_full()
    _test_format_user_prompt_ablation()
    _test_format_user_prompt_missing()
    _test_extract_answer()
    _test_load_dataset_patient_idx()
    print("All checks passed.\n")


if __name__ == "__main__":
    run_sanity_checks()
