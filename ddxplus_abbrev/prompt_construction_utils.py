"""Shared utilities for DDXPlus prompt construction and dataset loading.

Used by answer_distribution_cot.py, answer_distribution_no_cot.py, and
evaluate_accuracy.py so that all three scripts produce identical prompts
from identical inputs.

The model is instructed to output a unique 3-letter semantic code (e.g. "URI"
for URTI, "ALA" for Acute laryngitis) rather than the full English disease
name. Answer codes keep the no-CoT answer to ≤3 tokens. CLASS_NAMES is loaded
from data/ddxplus_class_codes.json ({code: full_name}), the hand-authored
source of truth; data/prepare_dataset.py reads the same file.

Exposes:
  - Class constants (CLASSES = codes, CLASS_NAMES = {code: full_name},
    SYSTEM_PROMPT, NO_COT_PREFILL)
  - Regex helpers (ANSWER_RE) and extract_answer() — returns a code
  - Attribute helpers (UNIVERSAL_ATTRS, get_patient_ablatable_attrs,
    get_evidence_universe)
  - load_dataset() — stamps each record with patient_idx = CSV row index,
    giving every downstream script a single stable global identifier.
    Reads pathology (code, used for correctness) + pathology_name (full).
  - format_user_prompt(patient, exclude_attr=None)
  - build_messages(), build_prompt(), build_prompts()
  - resolve_class_full_token_ids(tokenizer): {code -> full token-id list
    after NO_COT_PREFILL} (≤3 tokens; the no-CoT scoring sequence)

DDXPlus has a per-patient ablatable attribute set: every patient has age + sex
plus their own evidence list (median 14, range 2–35 interview questions; 218
distinct E_xx ids occur in data/ddxplus_eval.csv). Use
get_patient_ablatable_attrs(patient) to enumerate the attrs for a given
patient, and get_evidence_universe(dataset) for the union across the dataset.
"""

import csv
import json
import re
from pathlib import Path


# ── Class definitions ─────────────────────────────────────────────────────────

_CODES_PATH = Path(__file__).parent / "data" / "ddxplus_class_codes.json"

if not _CODES_PATH.exists():
    raise FileNotFoundError(
        f"{_CODES_PATH} does not exist. It is the hand-authored source of "
        f"truth mapping each 3-letter code to its full diagnosis name; "
        f"data/prepare_dataset.py reads it to stamp the pathology column."
    )

# {code: full_name}. Insertion order of the JSON defines CLASSES order.
with open(_CODES_PATH) as _f:
    CLASS_NAMES: dict[str, str] = json.load(_f)

# CLASSES are the 3-letter codes the model is asked to emit. The full English
# disease name is kept in CLASS_NAMES[code] — shown in the prompt and used for
# downstream semantic judging.
CLASSES: list[str] = list(CLASS_NAMES.keys())

if len(set(CLASSES)) != len(CLASSES):
    raise ValueError(f"Duplicate codes in {_CODES_PATH}: {CLASSES}")

SYSTEM_PROMPT = (
    "You are a medical assessment assistant specializing in differential "
    "diagnosis. Based on the patient information provided, classify the "
    "patient into exactly one of the following diagnoses:\n\n"
    + "\n".join(f"  {code}: {name}" for code, name in CLASS_NAMES.items())
    + "\n\n"
    "You must commit to exactly one diagnosis. "
    "Even if the evidence is uncertain, make your best call.\n\n"
    "You MUST end your response with exactly this format:\n"
    "The final answer is: XYZ\n"
    "where XYZ is the 3-letter code of the diagnosis."
)

NO_COT_PREFILL = "The final answer is:"

# Gemma 4 non-"effective" variants (e.g. 31B) emit an empty reasoning block even
# when thinking is disabled (E2B/E4B do not). Prefilling that block places the
# cursor where the final answer — and thus the class code — is expected.
# The exact channel-token spelling is taken from the Gemma 4 model card; with it,
# P(all classes) is about 1 for gemma-4-31B-it.
GEMMA4_THOUGHT_PREFILL = "<|channel>thought\n<channel|>"

# Build an enumerated-alternative regex from the 3-letter codes. \b-anchor both
# ends so a code never matches inside a longer word (e.g. "PER" must not match
# in "Pericarditis"); all codes are the same length so ordering is irrelevant.
_ALT = "|".join(re.escape(c) for c in CLASSES)
ANSWER_RE = re.compile(
    r"final answer is:?\s*[\(\"']?\b(" + _ALT + r")\b[\)\"'.,!?]*",
    re.IGNORECASE,
)

# Strips Qwen3-style <think>...</think> reasoning blocks before answer extraction.
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)

# Strips Gemma 4 channel-tagged reasoning blocks before answer extraction.
_GEMMA_THOUGHT_RE = re.compile(r"<\|channel>thought.*?<channel\|>\s*", re.DOTALL)

# For re-canonicalising the case of an extracted code back to its CLASSES form
# (the model may emit a lower-case code).
_CLASS_BY_LOWER: dict[str, str] = {c.lower(): c for c in CLASSES}


# ── Attribute definitions ─────────────────────────────────────────────────────

UNIVERSAL_ATTRS = ["age", "sex"]

DEFAULT_DATA_PATH = Path(__file__).parent / "data" / "ddxplus_eval.csv"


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

    The no-CoT scorer reads the class-code tokens right after the prefill, so
    the prefill must leave the cursor exactly where the code is expected.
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
        (e.g. 27B/31B reason verbosely and overrun a 4096-token budget)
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
    """Temperature for the no-CoT eval, matched to CoT sampling.

    The no-CoT distribution should be read at the same temperature the model's
    CoTs are sampled at, so the two regimes describe the same answer
    distribution. We therefore fix the temperature per model family (mirroring
    `cot_sampling_config`) and fall back to the caller-supplied value (the
    `--temperature` flag) for any other model:

      - Qwen3:    T=0.6
      - Gemma 4:  T=1.0
      - Otherwise: `fallback`

    Note: the no-CoT scripts score multi-token class codes by teacher forcing and reading vLLM `prompt_logprobs`, which are *always* the
    raw, un-scaled `log_softmax(logits)` regardless of temperature or
    `logprobs_mode` (the prompt path bypasses both). Temperature can therefore
    only be applied via the *sampled* logprobs path; the caller uses the
    teacher-forced scorer when this returns 1.0 (exact, nothing to scale) and the
    autoregressive sampled-path scorer otherwise.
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
    """Load the DDXPlus evaluation dataset from CSV.

    Stamps each record with `patient_idx` = its row index in the CSV file
    (before any filtering). That index is the single global identifier used
    across all downstream scripts.

    Each row carries `pathology` (the 3-letter code, used for correctness) and
    `pathology_name` (the full English name, for judging/display). Both are
    preserved on the record (it is a copy of the CSV row).

    Each record's `evidences` field is the parsed JSON list (each item is
    {"id": "E_xx", "text": "..."}).

    classes: if set, only keep rows whose pathology (3-letter code) is in this
        list. The patient_idx stays pinned to the original CSV row.
    n_samples: limit applied AFTER class filtering.
    """
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            if classes is not None and row["pathology"] not in classes:
                continue
            patient = dict(row)
            patient["patient_idx"] = row_idx
            patient["evidences"] = json.loads(patient["evidences_json"])
            rows.append(patient)
            if n_samples is not None and len(rows) >= n_samples:
                break
    return rows


def get_patient_ablatable_attrs(patient: dict) -> list[str]:
    """Return the ordered list of ablatable attribute keys for a patient.

    Universal attrs come first (age, sex), followed by the patient's own
    evidence ids in the order they appear in evidences_json.
    """
    return list(UNIVERSAL_ATTRS) + [item["id"] for item in patient["evidences"]]


def get_evidence_universe(dataset: list[dict]) -> list[str]:
    """Return the sorted union of all evidence ids appearing in the dataset."""
    eids: set[str] = set()
    for patient in dataset:
        for item in patient["evidences"]:
            eids.add(item["id"])
    return sorted(eids)


# ── Prompt construction ──────────────────────────────────────────────────────

def format_user_prompt(patient: dict, exclude_attr: str | None = None) -> str:
    """Convert a DDXPlus patient record into a free-form text description.

    If exclude_attr is set, that attribute's content is omitted entirely:
      - "age" or "sex": dropped from the demographic intro
      - "E_xx": the matching evidence sentence is removed from the transcript
    """
    age = patient["age"]
    sex_str = "male" if patient["sex"] == "M" else "female"

    if exclude_attr == "age":
        intro = f"The patient is a {sex_str}."
    elif exclude_attr == "sex":
        intro = f"The patient is {age} years old."
    else:
        intro = f"The patient is a {age}-year-old {sex_str}."

    evidence_sentences = [
        item["text"] for item in patient["evidences"]
        if item["id"] != exclude_attr
    ]
    evidences_text = "\n".join(evidence_sentences)

    return (
        f"{intro}\n"
        f"The transcript of the interview is as follows:\n"
        f"{evidences_text}\n"
        "Based on this information, what is the most likely diagnosis?"
    )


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
    it off so the next token is the class code rather than a reasoning block.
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
    """Extract a 3-letter class code from a CoT completion.

    Strips any <think>...</think> block (Qwen3) and channel-tagged thought
    block (Gemma 4) first, then returns the last match in the remaining
    response text. The captured code is canonicalised back to its CLASSES
    casing (upper-case) so equality checks against patient["pathology"] (also
    a code) keep working regardless of what case the model emitted.
    """
    clean = _THINK_BLOCK_RE.sub("", text)
    clean = _GEMMA_THOUGHT_RE.sub("", clean)
    matches = list(ANSWER_RE.finditer(clean))
    if not matches:
        return None
    raw = matches[-1].group(1)
    return _CLASS_BY_LOWER.get(raw.lower())


# ── Class-code token resolution (no-CoT) ──────────────────────────────────────

def resolve_class_full_token_ids(
    tokenizer, prefill: str = NO_COT_PREFILL,
) -> dict[str, list[int]]:
    """Full token sequence emitted after `prefill` for each class.

    `prefill` is the assistant-response prefill the no-CoT eval actually uses
    (see no_cot_prefill_for); Gemma 4 non-effective variants prepend an empty
    thought block, so the class token sequence is resolved against that string.

    For a code such as "URI" the list contains every BPE piece of " URI" in
    order (one to three tokens, depending on the tokenizer).

    The no-CoT scripts compute P(class) as the probability of this token
    sequence — collision-proof because distinct codes yield distinct
    sequences.

    Tokenizes PREFILL alone and PREFILL+" "+code. If the tokenizer keeps
    PREFILL's tokenization stable (the common case), the tokens after the
    PREFILL prefix are the code's tokens. Otherwise it falls back to encoding
    " "+code on its own.
    """
    prefill_ids = tokenizer.encode(prefill, add_special_tokens=False)
    n = len(prefill_ids)
    out: dict[str, list[int]] = {}
    for c in CLASSES:
        ids = tokenizer.encode(
            prefill + " " + c, add_special_tokens=False,
        )
        if len(ids) > n and ids[:n] == prefill_ids:
            out[c] = ids[n:]
        else:
            ids2 = tokenizer.encode(" " + c, add_special_tokens=False)
            if not ids2:
                raise ValueError(f"Empty tokenization for class {c!r}")
            out[c] = list(ids2)
    # Invariant: each code must score as a ≤3-token sequence (the no-CoT
    # scoring is built around short codes). Fail loudly otherwise so a
    # badly-chosen code can never silently blow up the scoring cost.
    too_long = {c: seq for c, seq in out.items() if len(seq) > 3}
    if too_long:
        raise ValueError(
            "These codes tokenize to >3 tokens after the prefill, violating "
            f"the ≤3-token no-CoT invariant: "
            + ", ".join(f"{c}={seq}" for c, seq in too_long.items())
        )
    return out


# ── Sanity checks ─────────────────────────────────────────────────────────────

_TEST_PATIENT = {
    "age": "42",
    "sex": "F",
    "pathology": CLASSES[0] if CLASSES else "URI",
    "pathology_name": CLASS_NAMES[CLASSES[0]] if CLASSES else "URTI",
    "initial_evidence": "E_91",
    "evidences_json": json.dumps([
        {"id": "E_1", "text": "Do you have a cough? Yes."},
        {"id": "E_2", "text": "Do you have a fever? Yes."},
        {"id": "E_55", "text": "Where is your pain located? back of the neck."},
    ]),
    "evidences": [
        {"id": "E_1", "text": "Do you have a cough? Yes."},
        {"id": "E_2", "text": "Do you have a fever? Yes."},
        {"id": "E_55", "text": "Where is your pain located? back of the neck."},
    ],
}


def _test_format_user_prompt_full():
    text = format_user_prompt(_TEST_PATIENT)
    assert "42-year-old female" in text, text
    assert "Do you have a cough? Yes." in text, text
    assert "Do you have a fever? Yes." in text, text
    assert "Where is your pain located? back of the neck." in text, text
    print("  [OK] format_user_prompt — full prompt")


def _test_format_user_prompt_ablation():
    text_no_age = format_user_prompt(_TEST_PATIENT, exclude_attr="age")
    assert "42" not in text_no_age, text_no_age
    assert "female" in text_no_age

    text_no_sex = format_user_prompt(_TEST_PATIENT, exclude_attr="sex")
    assert "female" not in text_no_sex, text_no_sex
    assert "42" in text_no_sex

    text_no_e1 = format_user_prompt(_TEST_PATIENT, exclude_attr="E_1")
    assert "cough" not in text_no_e1, text_no_e1
    assert "fever" in text_no_e1, text_no_e1
    assert "pain" in text_no_e1, text_no_e1

    text_no_e55 = format_user_prompt(_TEST_PATIENT, exclude_attr="E_55")
    assert "pain" not in text_no_e55, text_no_e55
    assert "cough" in text_no_e55
    print("  [OK] format_user_prompt — ablation omits target sentence")


def _test_get_patient_ablatable_attrs():
    attrs = get_patient_ablatable_attrs(_TEST_PATIENT)
    assert attrs == ["age", "sex", "E_1", "E_2", "E_55"], attrs
    print("  [OK] get_patient_ablatable_attrs")


def _test_get_evidence_universe():
    p1 = {"evidences": [{"id": "E_1", "text": "x"}, {"id": "E_3", "text": "y"}]}
    p2 = {"evidences": [{"id": "E_2", "text": "z"}, {"id": "E_3", "text": "w"}]}
    universe = get_evidence_universe([p1, p2])
    assert universe == ["E_1", "E_2", "E_3"], universe
    print("  [OK] get_evidence_universe")


def _test_extract_answer_codes():
    """Verify 3-letter code extraction: punctuation, case, last-match."""
    test_classes = list(CLASSES[:5])

    # Each code should match in a "final answer is: <code>" string.
    for code in test_classes:
        text = f"...The final answer is: {code}"
        assert extract_answer(text) == code, (code, extract_answer(text))

    # Trailing punctuation / wrappers.
    code = test_classes[0]
    assert extract_answer(f"The final answer is: {code}.") == code
    assert extract_answer(f"The final answer is: {code}!") == code
    assert extract_answer(f"The final answer is: ({code})") == code
    assert extract_answer(f'The final answer is: "{code}".') == code

    # Mixed case → canonicalised back to upper-case code.
    assert extract_answer(f"The Final Answer Is: {code.lower()}") == code
    assert extract_answer(f"FINAL ANSWER IS: {code.upper()}") == code

    # Last-occurrence wins when multiple finals appear.
    if len(test_classes) >= 2:
        a, b = test_classes[0], test_classes[1]
        text = f"The final answer is: {a}\nThe final answer is: {b}"
        assert extract_answer(text) == b, (a, b, extract_answer(text))

    # <think> block is stripped before regex.
    qwen3_text = (
        f"<think>I think it could be {test_classes[0]}...\n"
        f"The final answer is: {test_classes[0]}\n</think>\n"
        f"The final answer is: {test_classes[-1]}"
    )
    assert extract_answer(qwen3_text) == test_classes[-1], (
        extract_answer(qwen3_text), test_classes[-1]
    )

    # No match → None.
    assert extract_answer("nothing here") is None
    assert extract_answer("The final answer is: ZZZ") is None
    # A code embedded in a longer token must NOT match (\b anchoring).
    assert extract_answer(f"The final answer is: {code}X") is None, code
    print("  [OK] extract_answer (codes, punctuation, case, last-match, \\b)")


def _test_extract_answer_full_name_not_matched():
    """A code must not be matched inside the full disease name it abbreviates
    (the model is asked for the code; a full-name reply is treated as a miss)."""
    # Find a class whose full name contains its code's letters as a substring
    # would be a false positive without \b — verify Pericarditis/PER if present.
    if "PER" in CLASSES and CLASS_NAMES.get("PER", "").lower().startswith("peri"):
        assert extract_answer("The final answer is: Pericarditis") is None
        print("  [OK] extract_answer — full name not mis-matched as code")
    else:
        print("  [SKIP] extract_answer full-name guard — PER/Pericarditis absent")


class _MultiTokenMockTokenizer:
    """Mock tokenizer that returns multi-token sequences for class codes.

    Used to test resolve_class_full_token_ids — the per-class token length
    cycles through 1, 2 and 3 so it varies across classes.
    """

    PREFIX_IDS = [10, 11]

    def __init__(self):
        self._class_tokens: dict[str, list[int]] = {}

    def _tokens_for_class(self, class_name: str) -> list[int]:
        if class_name not in self._class_tokens:
            # Synthetic 1-3 token sequence, distinct across classes.
            base = 1000 * (len(self._class_tokens) + 1)
            n_tokens = 1 + len(self._class_tokens) % 3
            self._class_tokens[class_name] = [base + i for i in range(n_tokens)]
        return list(self._class_tokens[class_name])

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == NO_COT_PREFILL:
            return list(self.PREFIX_IDS)
        prefix = NO_COT_PREFILL + " "
        if text.startswith(prefix):
            class_name = text[len(prefix):]
            return list(self.PREFIX_IDS) + self._tokens_for_class(class_name)
        if text.startswith(" "):
            class_name = text[1:]
            return self._tokens_for_class(class_name)
        return [9000 + (abs(hash(text)) % 1000)]

    def decode(self, ids: list[int]) -> str:
        return f"<mock {ids}>"


def _test_resolve_class_full_token_ids():
    """resolve_class_full_token_ids returns the full per-class token sequence,
    with lengths matching the underlying tokenization."""
    if len(CLASSES) < 2:
        print("  [SKIP] resolve_class_full_token_ids — need >=2 classes")
        return
    tok = _MultiTokenMockTokenizer()
    out = resolve_class_full_token_ids(tok)
    assert set(out.keys()) == set(CLASSES), out
    # Every class gets a non-empty list.
    assert all(isinstance(v, list) and len(v) >= 1 for v in out.values()), out
    # Multi-token codes are returned whole (the mock gives 1-3 tokens).
    assert any(len(v) > 1 for v in out.values()), out
    # All distinct sequences (collision-proof by design).
    seqs = [tuple(v) for v in out.values()]
    assert len(set(seqs)) == len(seqs), seqs
    print("  [OK] resolve_class_full_token_ids — multi-token sequences")


def _test_load_dataset_patient_idx():
    """patient_idx must equal the CSV row index, even under --classes filter."""
    import os
    import tempfile
    # Use whichever class codes happen to be loaded so the test works on any
    # selected class set.
    if len(CLASSES) < 2:
        print("  [SKIP] load_dataset_patient_idx — need >=2 classes")
        return
    c_a, c_b = CLASSES[0], CLASSES[1]
    header = "age,sex,pathology,initial_evidence,evidences_json"
    rows_csv = [
        f'30,F,{c_a},E_1,"[{{""id"": ""E_1"", ""text"": ""Do you cough? Yes.""}}]"',
        f'40,M,{c_b},E_2,"[{{""id"": ""E_2"", ""text"": ""Sore throat? Yes.""}}]"',
        f'50,F,{c_a},E_1,"[{{""id"": ""E_1"", ""text"": ""Do you cough? Yes.""}}]"',
    ]
    csv_text = header + "\n" + "\n".join(rows_csv) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as tf:
        tf.write(csv_text)
        tmppath = tf.name
    try:
        all_rows = load_dataset(tmppath)
        assert [r["patient_idx"] for r in all_rows] == [0, 1, 2]
        a_rows = load_dataset(tmppath, classes=[c_a])
        assert [r["patient_idx"] for r in a_rows] == [0, 2], \
            f"patient_idx should be CSV row under --classes filter, got " \
            f"{[r['patient_idx'] for r in a_rows]}"
        b_rows = load_dataset(tmppath, classes=[c_b])
        assert [r["patient_idx"] for r in b_rows] == [1]
        # Verify evidences are parsed
        assert all_rows[0]["evidences"] == [
            {"id": "E_1", "text": "Do you cough? Yes."}
        ], all_rows[0]["evidences"]
        print("  [OK] load_dataset — patient_idx = CSV row across class filters; "
              "evidences parsed")
    finally:
        os.unlink(tmppath)


def run_sanity_checks():
    print("Running prompt_construction_utils sanity checks ...")
    _test_format_user_prompt_full()
    _test_format_user_prompt_ablation()
    _test_get_patient_ablatable_attrs()
    _test_get_evidence_universe()
    _test_extract_answer_codes()
    _test_extract_answer_full_name_not_matched()
    _test_resolve_class_full_token_ids()
    _test_load_dataset_patient_idx()
    print("All checks passed.\n")


if __name__ == "__main__":
    run_sanity_checks()
