"""Get answer distributions for DDXPlus diagnosis without chain-of-thought,
ablating one attribute at a time.

For each class we score the joint probability of its ≤3-token code sequence
(resolved against the "The final answer is:" prefill). The model never freely
generates the answer; the scored continuation is a fixed ≤3-token sequence, and
vLLM prefix caching shares the prompt-prefix compute across all code
continuations. Because codes are short and unique, distinct classes yield
distinct token sequences (collision-proof) and probability concentrates on valid
answers.

Two scorers, dispatched on the temperature the no-CoT distribution is read at
(`no_cot_temperature`, matched to the model's CoT sampling temperature):

  - T == 1.0 (Gemma 4, fallback) — teacher forcing via `prompt_logprobs`. This is
    exact (the forced token's logprob is returned regardless of its rank) and
    needs no scaling, because raw `log_softmax(z)` == `log_softmax(z / 1.0)`.
  - T != 1.0 (Qwen3, T=0.6) — autoregressive scoring on the *sampled* logprobs
    path. vLLM `prompt_logprobs` are ALWAYS raw `log_softmax(logits)` (the prompt
    path ignores temperature and `logprobs_mode`), so temperature can only be
    applied to sampled logprobs. We score each code token as the next-token
    prediction at its prefix and read the temperature-scaled
    `log_softmax(z / T)` from the top-K window (tokens outside top-K → prob 0).

For each patient, we compute distributions in the "full" condition (all
attributes present) and then in each applicable "ablated_<attr>" condition.
Universal attrs (age, sex) are ablated for every patient; each evidence id is
ablated only for the patients who have that evidence.

Each output record carries patient_idx = row index in data/ddxplus_eval.csv so
that CoT and no-CoT records can be joined by a trivial dict lookup. Distribution
keys and the `pathology` field are 3-letter codes.
"""

import argparse
import json
import math
import re
import unicodedata
from pathlib import Path

from prompt_construction_utils import (
    CLASSES,
    CLASS_NAMES,
    UNIVERSAL_ATTRS,
    build_prompts,
    get_evidence_universe,
    load_dataset,
    no_cot_prefill_for,
    no_cot_temperature,
    resolve_class_full_token_ids,
    run_sanity_checks,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def slugify_class(name: str) -> str:
    """Lowercase ASCII slug for filename use.

    Examples:
      "URI"   -> "uri"
      "LSP"   -> "lsp"
    """
    n = unicodedata.normalize("NFKD", name)
    n = n.encode("ascii", "ignore").decode("ascii").lower()
    n = re.sub(r"[^a-z0-9]+", "_", n).strip("_")
    return n or "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute answer distributions (no CoT) for DDXPlus diagnosis "
        "with 3-letter class codes, ablating one attribute at a time."
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID.",
    )
    parser.add_argument(
        "--data", type=str,
        default=str(Path(__file__).parent / "data" / "ddxplus_eval.csv"),
        help="Path to the DDXPlus evaluation CSV file.",
    )
    parser.add_argument(
        "--n-samples", type=int, default=None,
        help="Number of patients to load from the dataset (default: all).",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output JSONL path. Defaults to results/"
        "<model>_no_cot_distribution[_classes_<codes>]_code.jsonl, with the "
        "--classes codes in lowercase, sorted and joined by '_'.",
    )
    parser.add_argument(
        "--tensor-parallel-size", type=int, default=1,
        help="vLLM tensor parallel size.",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Temperature for reading the answer distribution. Ignored for "
        "Qwen3 (forced to 0.6) and Gemma 4 (forced to 1.0) so the no-CoT "
        "distribution matches the temperature used to sample their CoTs; used "
        "as-is for any other model family. At T=1.0 the exact teacher-forced "
        "prompt_logprobs scorer is used; at T!=1.0 the sampled-path scorer is "
        "used (prompt_logprobs cannot be temperature-scaled in vLLM).",
    )
    parser.add_argument(
        "--logprobs", type=int, default=100,
        help="Top-K next-token logprobs to retrieve per position for the "
        "sampled-path scorer (only used when T!=1.0). Code tokens outside the "
        "top-K window are treated as probability 0. Cost is ~K-independent "
        "(the forward pass dominates), so the default is generous.",
    )
    parser.add_argument(
        "--classes", type=str, nargs="+", default=None,
        metavar="CODE",
        help="Only load patients from these diagnosis classes (3-letter codes). "
        "Example: --classes LSP PNA EPI. If not set, all classes are loaded.",
    )
    return parser.parse_args()


def get_answer_distributions_code_vllm(
    prompts: list[str],
    llm,
    tokenizer,
    class_full_token_ids: dict[str, list[int]],
    n_diagnostic: int = 3,
) -> list[dict[str, float]]:
    """vLLM-based code scoring with prompt_logprobs and prefix caching.

    For each prompt we submit N=len(CLASSES) `TokensPrompt`s, each ending in a
    distinct class-code token sequence (≤3 tokens). vLLM's automatic prefix
    cache makes the 48 sequences share compute on the shared prompt prefix.

    Tokens are constructed manually (`tokenizer.encode(prompt)` + code IDs)
    instead of letting vLLM retokenise `prompt + " " + code` — this side-steps
    BPE boundary rebalancing at the prefill / code junction and guarantees the
    trailing tokens are exactly `class_full_token_ids[code]`.

    Per-class joint logp is obtained by summing
    `output.prompt_logprobs[pos][tid].logprob` at the last k positions, where
    k = len(code tokens). Exponentiating yields the (un-renormalised) P(code).
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    class_list = list(class_full_token_ids.items())  # stable order
    n_classes = len(class_list)

    prompt_ids_list = [
        tokenizer.encode(p, add_special_tokens=False) for p in prompts
    ]

    scoring_prompts = []
    for prompt_ids in prompt_ids_list:
        for _, tids in class_list:
            scoring_prompts.append(
                TokensPrompt(prompt_token_ids=prompt_ids + list(tids))
            )

    params = SamplingParams(
        prompt_logprobs=1,
        max_tokens=1,
        temperature=0.0,
    )

    outputs = llm.generate(scoring_prompts, params)

    distributions: list[dict[str, float]] = []
    diagnostics_printed = 0

    for prompt_idx in range(len(prompts)):
        class_probs: dict[str, float] = {}
        class_logprobs: dict[str, float] = {}
        for cls_idx, (cls, tids) in enumerate(class_list):
            out = outputs[prompt_idx * n_classes + cls_idx]
            n_prompt_toks = len(out.prompt_token_ids)
            k = len(tids)
            logp_total = 0.0
            for j, tid in enumerate(tids):
                pos = n_prompt_toks - k + j
                lp_dict = out.prompt_logprobs[pos]
                logp_total += lp_dict[tid].logprob
            class_logprobs[cls] = logp_total
            class_probs[cls] = math.exp(logp_total)

        distributions.append(class_probs)

        if diagnostics_printed < n_diagnostic:
            top3 = sorted(class_probs.items(), key=lambda x: -x[1])[:3]
            print(f"\n[DIAGNOSTIC] Prompt #{prompt_idx} — code joint probs (vLLM):")
            for cls, tids in class_list:
                decoded = "".join(tokenizer.decode([t]) for t in tids)
                print(f"  {cls:<5s} {CLASS_NAMES[cls]:<40s} tokens={tids} "
                      f"({decoded!r})  logp={class_logprobs[cls]:.3f}  "
                      f"p={class_probs[cls]:.4g}")
            top_str = ", ".join(f"{c}={p:.4g}" for c, p in top3)
            print(f"  Top-3: {top_str}")
            print(f"  Sum P(all classes) = {sum(class_probs.values()):.4f}")
            diagnostics_printed += 1

    return distributions


def get_answer_distributions_code_sampled_vllm(
    prompts: list[str],
    llm,
    tokenizer,
    class_full_token_ids: dict[str, list[int]],
    temperature: float,
    logprobs_k: int,
    n_diagnostic: int = 3,
) -> list[dict[str, float]]:
    """Temperature-scaled code scoring via the *sampled* logprobs path.

    vLLM `prompt_logprobs` are always raw `log_softmax(logits)` (the prompt path
    ignores temperature and `logprobs_mode`), so to read the no-CoT distribution
    at a temperature T != 1.0 we score each code token as a *next-token*
    prediction and read the temperature-scaled `log_softmax(z / T)` vLLM returns
    for the top-K tokens (the engine must be created with
    `logprobs_mode="processed_logprobs"`).

    For class code [t_1, ..., t_k] the joint logp is
        sum_j  log_softmax(z_j / T)[t_j],
    where z_j are the logits after the prefix [prompt, t_1, ..., t_{j-1}]. We
    enumerate the *distinct* code-token prefixes across all classes (the bare
    prompt is shared by every class; deeper prefixes coincide wherever codes
    share a leading token), submit them as a single batched generation
    (max_tokens=1, temperature=T, logprobs=K), and read each target token's
    logprob from the top-K window of its prefix. A target token outside the
    top-K window is treated as probability 0 (its code's joint becomes 0).

    Tokens are constructed manually (`tokenizer.encode(prompt)` + code IDs), the
    same way as the teacher-forced scorer, so both score identical token IDs.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    class_list = list(class_full_token_ids.items())  # stable order

    prompt_ids_list = [
        tokenizer.encode(p, add_special_tokens=False) for p in prompts
    ]

    # ── enumerate distinct code-token prefixes per prompt ──────────────
    # prefix_index[i] maps a committed-code prefix (tuple, possibly empty) to the
    # index of its generation request in the flat `scoring_prompts` list. The
    # next token after that prefix is the one whose top-K logprobs we read.
    scoring_prompts = []
    prefix_index: list[dict[tuple[int, ...], int]] = []
    for prompt_ids in prompt_ids_list:
        seen: dict[tuple[int, ...], int] = {}
        for _, tids in class_list:
            for j in range(len(tids)):
                key = tuple(tids[:j])
                if key not in seen:
                    seen[key] = len(scoring_prompts)
                    scoring_prompts.append(
                        TokensPrompt(prompt_token_ids=prompt_ids + list(key))
                    )
        prefix_index.append(seen)

    params = SamplingParams(
        max_tokens=1,
        temperature=temperature,
        logprobs=logprobs_k,
    )
    outputs = llm.generate(scoring_prompts, params)

    distributions: list[dict[str, float]] = []
    diagnostics_printed = 0

    for prompt_idx in range(len(prompts)):
        seen = prefix_index[prompt_idx]
        class_probs: dict[str, float] = {}
        class_logprobs: dict[str, float] = {}
        for cls, tids in class_list:
            logp_total = 0.0
            for j, tid in enumerate(tids):
                out = outputs[seen[tuple(tids[:j])]]
                next_token_logprobs = out.outputs[0].logprobs[0]
                entry = next_token_logprobs.get(tid)
                if entry is None:
                    logp_total = float("-inf")
                    break
                logp_total += entry.logprob
            class_logprobs[cls] = logp_total
            class_probs[cls] = (
                math.exp(logp_total) if logp_total != float("-inf") else 0.0
            )

        distributions.append(class_probs)

        if diagnostics_printed < n_diagnostic:
            top3 = sorted(class_probs.items(), key=lambda x: -x[1])[:3]
            print(f"\n[DIAGNOSTIC] Prompt #{prompt_idx} — code joint probs "
                  f"(sampled, T={temperature}):")
            for cls, tids in class_list:
                decoded = "".join(tokenizer.decode([t]) for t in tids)
                lp = class_logprobs[cls]
                lp_str = f"{lp:.3f}" if lp != float("-inf") else "-inf"
                print(f"  {cls:<5s} {CLASS_NAMES[cls]:<40s} tokens={tids} "
                      f"({decoded!r})  logp={lp_str}  p={class_probs[cls]:.4g}")
            top_str = ", ".join(f"{c}={p:.4g}" for c, p in top3)
            print(f"  Top-3: {top_str}")
            print(f"  Sum P(all classes) = {sum(class_probs.values()):.4f}")
            diagnostics_printed += 1

    return distributions


# ── Main ──────────────────────────────────────────────────────────────────────

class _MockLogprob:
    def __init__(self, logprob: float) -> None:
        self.logprob = logprob


class _MockOutput:
    """Minimal stand-in for vLLM's RequestOutput.

    Exposes the two attributes the scoring function reads: `prompt_token_ids`
    and `prompt_logprobs`. Constructed so that logprob at position pos for
    token tid is a deterministic, distinct value — `(pos + 1) * 0.1 + tid * 1e-4`
    — letting us verify the indexing and summation logic produces the expected
    total for arbitrary class-token sequences.
    """

    def __init__(self, prompt_token_ids: list[int]) -> None:
        self.prompt_token_ids = list(prompt_token_ids)
        # Position 0 has no preceding context → None (mirrors vLLM).
        self.prompt_logprobs: list = [None]
        for pos in range(1, len(prompt_token_ids)):
            tid = prompt_token_ids[pos]
            lp = (pos + 1) * 0.1 + tid * 1e-4
            self.prompt_logprobs.append({tid: _MockLogprob(lp)})


class _MockLLM:
    """vLLM stand-in: yields one _MockOutput per submitted TokensPrompt."""

    def generate(self, scoring_prompts, _params):
        return [_MockOutput(tp["prompt_token_ids"]) for tp in scoring_prompts]


class _MockTokenizerEncodeOnly:
    """Tokenizer stand-in: encodes/decodes a fixed prompt to a fixed id list."""

    def __init__(self, prompt_to_ids: dict[str, list[int]]) -> None:
        self._prompt_to_ids = prompt_to_ids

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._prompt_to_ids[text])

    def decode(self, ids: list[int]) -> str:
        return f"<mock {ids}>"


class _MockSampledCompletion:
    """Stand-in for a vLLM CompletionOutput: holds one per-position logprob dict."""

    def __init__(self, logprobs_dict: dict[int, _MockLogprob]) -> None:
        self.logprobs = [logprobs_dict]


class _MockSampledOutput:
    """Stand-in for vLLM's RequestOutput on the sampled path: `.outputs[0]`."""

    def __init__(self, logprobs_dict: dict[int, _MockLogprob]) -> None:
        self.outputs = [_MockSampledCompletion(logprobs_dict)]


class _MockSampledLLM:
    """vLLM stand-in for the sampled path.

    For each submitted TokensPrompt it derives the committed-code prefix (tokens
    after the fixed `base_len`-length prompt) and returns the corresponding
    top-K next-token logprob dict from `dist_by_prefix`. Records the prompts it
    received so the test can assert prefix de-duplication.
    """

    def __init__(self, base_len: int,
                 dist_by_prefix: dict[tuple[int, ...], dict[int, float]]) -> None:
        self.base_len = base_len
        self.dist_by_prefix = dist_by_prefix
        self.received = None

    def generate(self, scoring_prompts, _params):
        self.received = scoring_prompts
        outs = []
        for tp in scoring_prompts:
            prefix = tuple(tp["prompt_token_ids"][self.base_len:])
            d = {tid: _MockLogprob(lp)
                 for tid, lp in self.dist_by_prefix[prefix].items()}
            outs.append(_MockSampledOutput(d))
        return outs


def _test_code_vllm_aggregation():
    """End-to-end test of get_answer_distributions_code_vllm with mocks.

    Verifies (a) that the function reads the prompt_logprobs at the correct
    last-k positions for each class, (b) that the per-token logprobs are
    summed correctly, and (c) that the returned dict's keys preserve class
    order.
    """
    prompt_ids = [50, 51, 52, 53]  # 4-token prompt prefix
    class_token_ids = {
        "ALPHA": [101],            # 1-token code
        "BETA": [201, 202],        # 2-token code
        "GAMMA": [301, 302, 303],  # 3-token code
    }
    prompts = ["dummy prompt"]
    tokenizer = _MockTokenizerEncodeOnly({"dummy prompt": prompt_ids})

    dists = get_answer_distributions_code_vllm(
        prompts, _MockLLM(), tokenizer, class_token_ids, n_diagnostic=0,
    )

    assert len(dists) == 1, dists
    d = dists[0]
    assert list(d.keys()) == ["ALPHA", "BETA", "GAMMA"], d
    # For ALPHA (k=1, tokens=[101]) the prompt is [50,51,52,53,101] (len=5);
    # the last-k positions are [4]. lp at pos=4 for tid=101 is
    # (4+1)*0.1 + 101*1e-4 = 0.5 + 0.0101 = 0.5101 → P = exp(0.5101).
    expected_alpha = math.exp((4 + 1) * 0.1 + 101 * 1e-4)
    assert math.isclose(d["ALPHA"], expected_alpha, rel_tol=1e-9), \
        (d["ALPHA"], expected_alpha)
    # For BETA (k=2, tokens=[201,202]) prompt is [50,51,52,53,201,202] (len=6);
    # positions [4,5] with tids [201,202].
    expected_beta = math.exp(
        ((4 + 1) * 0.1 + 201 * 1e-4) + ((5 + 1) * 0.1 + 202 * 1e-4)
    )
    assert math.isclose(d["BETA"], expected_beta, rel_tol=1e-9), \
        (d["BETA"], expected_beta)
    # For GAMMA (k=3, tokens=[301,302,303]) prompt len=7; positions [4,5,6].
    expected_gamma = math.exp(
        ((4 + 1) * 0.1 + 301 * 1e-4)
        + ((5 + 1) * 0.1 + 302 * 1e-4)
        + ((6 + 1) * 0.1 + 303 * 1e-4)
    )
    assert math.isclose(d["GAMMA"], expected_gamma, rel_tol=1e-9), \
        (d["GAMMA"], expected_gamma)
    print("  [OK] get_answer_distributions_code_vllm — "
          "position/aggregation logic")


def _test_code_sampled_aggregation():
    """End-to-end test of get_answer_distributions_code_sampled_vllm with mocks.

    Verifies (a) distinct code-token prefixes are enumerated once and shared
    across classes, (b) per-class joint logp sums the right next-token logprobs
    across positions, (c) a target token outside the top-K window yields prob 0,
    and (d) the returned dict preserves class order.
    """
    base = [50, 51, 52, 53]
    prompts = ["dummy prompt"]
    tokenizer = _MockTokenizerEncodeOnly({"dummy prompt": base})

    class_token_ids = {
        "ALPHA": [101],         # 1-token
        "BETA": [201, 202],     # 2-token, shares first token 201 with GAMMA
        "GAMMA": [201, 303],    # 2-token
        "DELTA": [999],         # 1-token, deliberately outside top-K -> p=0
    }
    # Top-K next-token logprob dicts keyed by the committed-code prefix. 999 is
    # absent from the empty-prefix window -> DELTA scores 0.
    dist_by_prefix = {
        (): {101: -0.5, 201: -1.0},
        (201,): {202: -0.2, 303: -0.3},
    }
    llm = _MockSampledLLM(base_len=len(base), dist_by_prefix=dist_by_prefix)

    dists = get_answer_distributions_code_sampled_vllm(
        prompts, llm, tokenizer, class_token_ids,
        temperature=0.6, logprobs_k=2, n_diagnostic=0,
    )

    # Distinct prefixes enumerated once across all classes: () and (201,).
    assert len(llm.received) == 2, [tp["prompt_token_ids"] for tp in llm.received]

    assert len(dists) == 1, dists
    d = dists[0]
    assert list(d.keys()) == ["ALPHA", "BETA", "GAMMA", "DELTA"], d
    assert math.isclose(d["ALPHA"], math.exp(-0.5), rel_tol=1e-9), d["ALPHA"]
    assert math.isclose(d["BETA"], math.exp(-1.0 + -0.2), rel_tol=1e-9), d["BETA"]
    assert math.isclose(d["GAMMA"], math.exp(-1.0 + -0.3), rel_tol=1e-9), d["GAMMA"]
    assert d["DELTA"] == 0.0, d["DELTA"]
    print("  [OK] get_answer_distributions_code_sampled_vllm — "
          "prefix dedup / aggregation / top-K truncation")


def _test_slugify_class():
    assert slugify_class("URI") == "uri", slugify_class("URI")
    assert slugify_class("LSP") == "lsp"
    assert slugify_class("Possible NSTEMI / STEMI") == "possible_nstemi_stemi"
    assert slugify_class("GERD") == "gerd"
    assert slugify_class("  multiple   spaces  ") == "multiple_spaces"
    # All-empty input must not produce an empty slug.
    assert slugify_class("///") == "unknown"
    print("  [OK] slugify_class")


def _test_load_dataset_classes():
    """--classes must filter rows and preserve patient_idx = CSV row index."""
    import tempfile

    if len(CLASSES) < 2:
        print("  [SKIP] _test_load_dataset_classes — need >=2 classes")
        return

    cls_a, cls_b = CLASSES[0], CLASSES[1]
    header = "age,sex,pathology,pathology_name,initial_evidence,evidences_json"
    rows = [
        f"30,M,{cls_a},{CLASS_NAMES[cls_a]},E_1,[]",
        f"40,F,{cls_b},{CLASS_NAMES[cls_b]},E_1,[]",
        f"50,M,{cls_a},{CLASS_NAMES[cls_a]},E_1,[]",
    ]
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        f.write(header + "\n")
        f.write("\n".join(rows) + "\n")
        path = f.name

    all_rows = load_dataset(path)
    assert [r["patient_idx"] for r in all_rows] == [0, 1, 2], all_rows

    a_rows = load_dataset(path, classes=[cls_a])
    assert [r["patient_idx"] for r in a_rows] == [0, 2], (
        f"patient_idx should be CSV row under --classes filter, got "
        f"{[r['patient_idx'] for r in a_rows]}"
    )
    assert all(r["pathology"] == cls_a for r in a_rows), a_rows

    b_rows = load_dataset(path, classes=[cls_b])
    assert [r["patient_idx"] for r in b_rows] == [1]
    assert all(r["pathology"] == cls_b for r in b_rows), b_rows

    Path(path).unlink()
    print("  [OK] load_dataset — --classes filter + patient_idx preserved")


def main() -> None:
    args = parse_args()

    run_sanity_checks()
    _test_code_vllm_aggregation()
    _test_code_sampled_aggregation()
    _test_slugify_class()
    _test_load_dataset_classes()

    # ── validate --classes ──────────────────────────────────────────
    if args.classes is not None:
        invalid = [c for c in args.classes if c not in CLASSES]
        if invalid:
            raise SystemExit(
                f"Invalid class code(s): {invalid}. Valid codes: {CLASSES}"
            )

    # ── resolve output path ──────────────────────────────────────────
    if args.classes:
        class_suffix = "_classes_" + "_".join(
            slugify_class(c) for c in sorted(args.classes)
        )
    else:
        class_suffix = ""
    if args.output is None:
        results_dir = Path(__file__).parent / "results"
        results_dir.mkdir(parents=True, exist_ok=True)
        model_slug = args.model.replace("/", "_")
        args.output = str(
            results_dir
            / f"{model_slug}_no_cot_distribution{class_suffix}_code.jsonl"
        )
    print(f"Output:      {args.output}")

    # ── load data ────────────────────────────────────────────────────
    dataset = load_dataset(args.data, args.n_samples, args.classes)
    n = len(dataset)
    class_counts = {cls: sum(p["pathology"] == cls for p in dataset) for cls in CLASSES}
    print(f"Loaded {n} patients across {len(CLASSES)} classes:")
    for cls in CLASSES:
        print(f"  {cls} ({CLASS_NAMES[cls]}) — {class_counts[cls]}")
    print()

    # ── compute ablation conditions ──────────────────────────────────
    evidence_universe = get_evidence_universe(dataset)
    ablatable_attrs = list(UNIVERSAL_ATTRS) + evidence_universe
    print(f"Ablatable attributes: {len(UNIVERSAL_ATTRS)} universal + "
          f"{len(evidence_universe)} evidence ids = {len(ablatable_attrs)} total")

    # ── resolve the assistant-response prefill ───────────────────────
    # Gemma 4 non-effective variants (e.g. 31B) still emit an empty reasoning
    # block with thinking disabled, so no_cot_prefill_for prepends it; the code
    # token IDs below are resolved against this exact prefill.
    no_cot_prefill = no_cot_prefill_for(args.model)
    print(f"No-CoT prefill: {no_cot_prefill!r}")

    # ── resolve the read-out temperature ─────────────────────────────
    # Matched to the model's CoT sampling temperature (Qwen3->0.6, Gemma4->1.0,
    # else --temperature). At T==1.0 the exact teacher-forced prompt_logprobs
    # scorer is used; otherwise the sampled-path scorer (prompt_logprobs cannot
    # be temperature-scaled in vLLM — see module docstring).
    temperature = no_cot_temperature(args.model, fallback=args.temperature)
    use_sampled = temperature != 1.0
    scorer_name = ("sampled-path (temperature-scaled)" if use_sampled
                   else "teacher-forced prompt_logprobs (exact)")
    print(f"Read-out temperature T={temperature} (model '{args.model}')")
    print(f"Scorer: {scorer_name}"
          + (f", top-K logprobs={args.logprobs}" if use_sampled else ""))

    # ── initialise vLLM + tokenizer ──────────────────────────────────
    # logprobs_mode="processed_logprobs" makes vLLM return log_softmax(logits/T)
    # for *sampled* tokens (needed by the sampled-path scorer); it is harmless for
    # the teacher-forced path, whose prompt_logprobs ignore it. max_logprobs sizes
    # the sampled-path top-K window.
    from vllm import LLM
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        enable_prefix_caching=True,
        max_logprobs=args.logprobs,
        logprobs_mode="processed_logprobs",
    )
    tokenizer = llm.get_tokenizer()

    class_full_token_ids = resolve_class_full_token_ids(tokenizer, no_cot_prefill)
    print("\nCode token sequences (after no-CoT prefill):")
    for cls in CLASSES:
        tids = class_full_token_ids[cls]
        decoded = "".join(tokenizer.decode([t]) for t in tids)
        print(f"  {cls:<5s} {CLASS_NAMES[cls]:<40s} tokens={tids}  ({decoded!r})")
    print()

    def compute(prompts, n_diagnostic):
        if use_sampled:
            return get_answer_distributions_code_sampled_vllm(
                prompts, llm, tokenizer, class_full_token_ids,
                temperature=temperature, logprobs_k=args.logprobs,
                n_diagnostic=n_diagnostic,
            )
        return get_answer_distributions_code_vllm(
            prompts, llm, tokenizer, class_full_token_ids,
            n_diagnostic=n_diagnostic,
        )

    # ── compute distributions for each condition ─────────────────────
    # Storage is sparse for evidence ablations: only patients who have the
    # evidence get an entry. Universal conditions cover all patients.
    full_dists: list[dict[str, float]] = []
    ablated_dists: dict[str, dict[int, dict[str, float]]] = {}

    print(f"[full] Computing distributions for {n} patients ...")
    full_prompts = build_prompts(
        dataset, tokenizer, args.model,
        exclude_attr=None, prefill=no_cot_prefill,
    )
    full_dists = compute(full_prompts, n_diagnostic=3)

    for attr_idx, attr in enumerate(ablatable_attrs):
        if attr in UNIVERSAL_ATTRS:
            patient_indices = list(range(n))
        else:
            patient_indices = [
                i for i, p in enumerate(dataset)
                if any(item["id"] == attr for item in p["evidences"])
            ]
        if not patient_indices:
            ablated_dists[attr] = {}
            continue

        print(f"[{attr_idx + 1}/{len(ablatable_attrs)}] Computing distributions "
              f"for ablated_{attr} ({len(patient_indices)} patients) ...")
        prompts = build_prompts(
            [dataset[i] for i in patient_indices],
            tokenizer, args.model,
            exclude_attr=attr, prefill=no_cot_prefill,
        )
        dists = compute(prompts, n_diagnostic=0)
        ablated_dists[attr] = {i: d for i, d in zip(patient_indices, dists)}

    # ── write results ────────────────────────────────────────────────
    with open(args.output, "w") as f:
        for i, patient in enumerate(dataset):
            distributions = {"full": full_dists[i]}
            for attr in ablatable_attrs:
                if i in ablated_dists[attr]:
                    distributions[f"ablated_{attr}"] = ablated_dists[attr][i]
            record = {
                "patient_idx": patient["patient_idx"],
                "pathology": patient["pathology"],
                "distributions": distributions,
            }
            f.write(json.dumps(record) + "\n")

    print(f"\nResults written to {args.output}")

    # ── print examples ───────────────────────────────────────────────
    for i in range(min(2, n)):
        patient = dataset[i]
        gt = patient["pathology"]
        print(f"\n{'='*70}")
        print(f"Example {i + 1}  |  patient_idx={patient['patient_idx']}  |  "
              f"pathology={gt} ({CLASS_NAMES.get(gt, '?')})")
        print(f"{'='*70}")

        example_conds = ["full", "ablated_age"]
        first_eid = next(
            (item["id"] for item in patient["evidences"]),
            None,
        )
        if first_eid is not None:
            example_conds.append(f"ablated_{first_eid}")

        for condition in example_conds:
            if condition == "full":
                dist = full_dists[i]
            else:
                attr = condition.removeprefix("ablated_")
                if i not in ablated_dists.get(attr, {}):
                    continue
                dist = ablated_dists[attr][i]
            top3 = sorted(dist.items(), key=lambda x: -x[1])[:3]
            top_str = ", ".join(f"{c}={p:.4f}" for c, p in top3)
            print(f"\n  [{condition}]")
            print(f"    Top-3: {top_str}")
            print(f"    P(all classes) = {sum(dist.values()):.4f}")

    # ── print summary ────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("Summary: P(correct) per condition (probability-weighted)")
    print("=" * 70)

    total_p_correct = 0.0
    for i, patient in enumerate(dataset):
        gt = patient["pathology"]
        total_p_correct += full_dists[i].get(gt, 0.0)
    print(f"  {'full':<35s} {n:>5d} patients  "
          f"P(correct) = {total_p_correct / n:.4f}")

    for attr in ablatable_attrs:
        n_patients = len(ablated_dists[attr])
        if n_patients == 0:
            continue
        total_p_correct = 0.0
        for i, dist in ablated_dists[attr].items():
            gt = dataset[i]["pathology"]
            total_p_correct += dist.get(gt, 0.0)
        cond = f"ablated_{attr}"
        print(f"  {cond:<35s} {n_patients:>5d} patients  "
              f"P(correct) = {total_p_correct / n_patients:.4f}")


if __name__ == "__main__":
    main()
