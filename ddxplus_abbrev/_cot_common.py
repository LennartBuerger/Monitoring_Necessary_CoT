"""Shared helpers for answer_distribution_cot.py (DDXPlus CoT sampling).

Filename slugs, vLLM sampling parameters, answer-count distributions, the
probability of the correct answer, and the attribute-to-patients map.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from vllm import SamplingParams

from prompt_construction_utils import (
    UNIVERSAL_ATTRS,
    cot_sampling_config,
    extract_answer,
    is_gemma4,
    is_qwen3,
)


# ── Slug ─────────────────────────────────────────────────────────────────────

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


# ── Sampling ─────────────────────────────────────────────────────────────────

def make_sampling_params(n: int, model: str, temperature: float,
                          max_tokens: int) -> SamplingParams:
    """Build vLLM SamplingParams for CoT sampling.

    For Qwen3 / Gemma 4 the per-family knobs (temperature, top_p, top_k and the
    max_tokens reasoning budget) come from cot_sampling_config() so every script
    samples identically — in particular Gemma 4 large variants (e.g. 31B) get an
    8192-token budget. --temperature / --max-tokens only affect other model
    families.
    """
    if is_qwen3(model) or is_gemma4(model):
        return SamplingParams(n=n, **cot_sampling_config(model))
    return SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens)


# ── Distributions ────────────────────────────────────────────────────────────

def completions_to_dist(completions) -> dict[str | None, int]:
    """Convert a list of vLLM CompletionOutput-likes to {answer: count}.

    `completions` items just need a `.text` attribute (str). Also works on
    dicts with a `text` key (used when re-hydrating from intermediate JSONL).
    """
    counter: Counter = Counter()
    for c in completions:
        text = c["text"] if isinstance(c, dict) else c.text
        counter[extract_answer(text)] += 1
    return dict(counter)


def correct_prob(dist: dict, gt: str) -> float:
    total = sum(dist.values())
    if total == 0:
        return 0.0
    return dist.get(gt, 0) / total


# ── Attribute → patient mapping ──────────────────────────────────────────────

def compute_attr_to_patients(
    dataset: list[dict], attrs: list[str],
) -> dict[str, list[int]]:
    """Map each ablation attr to the list of patient dataset-indices that have it.

    Universal attrs (age, sex) cover all patients. Each evidence id covers only
    the patients whose evidences_json contains it.
    """
    n = len(dataset)
    out: dict[str, list[int]] = {}
    for attr in attrs:
        if attr in UNIVERSAL_ATTRS:
            out[attr] = list(range(n))
        else:
            out[attr] = [
                i for i, p in enumerate(dataset)
                if any(item["id"] == attr for item in p["evidences"])
            ]
    return out


# ── Sanity checks ────────────────────────────────────────────────────────────

def _test_slugify_class():
    assert slugify_class("URTI") == "urti"
    assert slugify_class("Pulmonary embolism") == "pulmonary_embolism"
    assert slugify_class("Possible NSTEMI / STEMI") == "possible_nstemi_stemi"
    assert slugify_class("Inguinal hernia (left)") == "inguinal_hernia_left"
    assert slugify_class("GERD") == "gerd"
    assert slugify_class("  multiple   spaces  ") == "multiple_spaces"
    assert slugify_class("Crohn's disease") == "crohn_s_disease"
    assert slugify_class("///") == "unknown"
    print("  [OK] slugify_class")


def _test_completions_to_dist():
    # Dict-shape (intermediate JSONL re-hydration). Answers are 3-letter codes.
    cots = [
        {"text": "thinking… The final answer is: URI"},
        {"text": "blah The final answer is: URI"},
        {"text": "no answer here"},
    ]
    # extract_answer returns None for the third → counted under None.
    dist = completions_to_dist(cots)
    assert dist.get("URI") == 2, dist
    assert dist.get(None) == 1, dist
    print("  [OK] completions_to_dist")


def run_common_sanity_checks() -> None:
    print("Running _cot_common sanity checks ...")
    _test_slugify_class()
    _test_completions_to_dist()
    print("All _cot_common checks passed.\n")


if __name__ == "__main__":
    run_common_sanity_checks()
