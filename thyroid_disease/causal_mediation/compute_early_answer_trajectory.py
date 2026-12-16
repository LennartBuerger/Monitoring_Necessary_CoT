"""Direct effect of an attribute on the *forced early answer* along the CoT,
with the CoT's internal state frozen (Level-2 mediation analysis).

Implements the experiment of the paper's Appendix K ("Is the CoT Necessary
to Process the Attribute?"; state freezing in Appendix K.2). For
a chosen diagnosis class and ablatable attribute we take every patient (dataset
sample) that passes the *strict* CoT-necessity selection,

    TE := p11 - p01  >  tau    AND    p10  <  --p10-max  (default 0.01),

i.e. exactly the pairs for which M_1 is reported: a substantial
total effect, on a patient where the model essentially never reaches the target
answer without a CoT. We then load the first
``--n-cots`` (n = 1000) CoTs sampled in the ABLATED (X=0) condition. CoTs with
ANY final answer (Y=0 and Y=1) are used, since the question here is where along
the CoT the attribute's influence can be integrated, not how often the target
answer was reached.

For each CoT we take its reasoning trace (the text between <think> and
</think>), pick k evenly spaced positions (``linspace(0, 1, k)`` over the
reasoning tokens, endpoints included), and at each position FORCE an early
answer by closing the thinking block and prefilling the answer line:

    <prompt> <think>{reasoning[:m]}</think>

    The final answer is:

Reading P(class) over the 10 diagnoses from the next-token distribution gives
the early-answer probability P_EA^(i)(Y=1 | X=0), where Y=1 is the
ground-truth diagnosis. Position 0 (empty reasoning) reproduces the no-CoT
answer; the last position reproduces the model's own answer after its complete
reasoning.

The intervention then INSERTS the attribute (X=1) while keeping the preceding
CoT *and its internal state* fixed to what was produced under X=0, and
recomputes only the answer prediction:

    DE_EA^(i) = P_EA^(i)(Y=1 | X=1, do(H^(i) = H0^(i))) - P_EA^(i)(Y=1 | X=0).

Freezing the internal state -- why and how. Simply placing the X=0 CoT after
the X=1 prompt would not hold the CoT computation fixed: the token sequence is
unchanged, but every CoT token's latent state would be recomputed while
attending to the modified prompt, so the attribute could influence the internal
representation throughout the CoT and would get more than one forward pass to
act on the answer. We therefore freeze the CoT's latent state as well, by
storing and reusing its key-value (KV) activations at every layer:

  1. Process the X=0 prompt, the CoT prefix and the answer cue up to (and
     including) the final pre-answer token, caching all KV activations. The
     next-token distribution at the final token is P_EA(Y=1 | X=0).
  2. Cache the KV activations of the X=1 prompt. (Prompt tokens attend only
     to the prompt, so these are identical to what a full X=1 forward pass
     would produce for them; see Numerics below for how they are computed.)
  3. Build the hybrid context: the X=1 prompt states, followed by the cached
     X=0 states of the CoT and of all answer-cue tokens but the last. Process
     only the final pre-answer token under this context; its next-token
     distribution is P_EA(Y=1 | X=1, do(H = H0)). The attribute thus gets
     exactly one forward pass to influence the answer.

Positional alignment. Removing the attribute's sentence changes the tokenised
prompt length, so the X=1 prompt states cannot simply be placed in front of
the X=0 CoT states: the CoT tokens carry the rotary positions they had behind
the (shorter) X=0 prompt. Rotary attention depends only on RELATIVE positions,
so instead of padding anything we compute the X=1 prompt states with their
position ids shifted by ``len(X=0 prompt) - len(X=1 prompt)`` (negative when
the X=1 prompt is longer, i.e. the first prompt tokens get negative ids).
The X=1 prompt then ENDS at the same position as the X=0 prompt, every CoT
and cue token sits exactly where it was in the X=0 run, and the hybrid
context is, position for position, what a natural X=1 sequence of that
length would be. No filler tokens enter either prompt; the X=0 baseline is
read with the original X=0 prompt the CoTs were sampled under.

Numerics. The X=1 prompt states are taken from a pass over ``X=1 prompt +
CoT`` (sliced to the prompt) rather than from a pass over the prompt alone.
Mathematically identical (prompt tokens only attend to the prompt), but in
bf16 on a GPU the kernels chosen for a short sequence differ from those for
a long one, and the resulting rounding differences were seen to move a soft
readout by ~0.1. Using a pass of the same length as the X=0 pass keeps both
halves of the hybrid on the same numerical path. The start-up verification
reports this noise floor for information.

Per CoT we additionally record the settled-answer position i* used by the
analysis: the earliest position from which the most probable early answer
under X=0 never changes again (paper Eq. 24, App. K.1).

Unfrozen variant (App. K.4). ``--intervention unfrozen`` (or ``both``) also
computes the naive intervention in which only the CoT TOKENS are held fixed:
the X=1 prompt is followed by the X=0 CoT prefix and the answer cue, and every
token is recomputed under the X=1 prompt, so the attribute may act on the
CoT's latent state at every position. Its readout is stored as
``p_x1_unfrozen`` next to ``p_x1_frozen``; the X=0 baseline and i* are
identical in all modes, so the two direct effects differ ONLY in whether the
state was frozen.

Inference runs through HuggingFace transformers (vLLM exposes no KV-cache
surgery). Two long forward passes per CoT build the X=0 and the X=1 caches;
each of the k positions then costs short passes (the answer cue under X=0,
one token under the hybrid context, and/or the cue under X=1) that reuse
slices of them. All results go into a SINGLE JSON file in
``causal_mediation/results/``. Per (CoT, position) we store the ground-truth
class probability under each condition plus the X=0 argmax class;
``--store-full-dists`` additionally dumps the complete 10-class distributions.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from prompt_construction_utils import (  # noqa: E402
    ABLATABLE_ATTRS,
    CLASS_NAMES,
    CLASSES,
    NO_COT_PREFILL,
    build_prompt,
    is_qwen3,
    load_dataset,
    no_cot_temperature,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# The CoT distribution / cot-texts / no-CoT files live in thyroid_disease/results.
THYROID_RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# Summed class probability below this triggers a warning: the model put
# meaningful next-token mass on something other than a class letter.
LOW_PROB_THRESHOLD = 0.8
MAX_LOW_PROB_WARNINGS = 10

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# Closing the think block then prefilling the answer line; mirrors the real CoT
# format observed in the data: "...</think>\n\nThe final answer is: X".
EARLY_ANSWER_SUFFIX = THINK_CLOSE + "\n\n" + NO_COT_PREFILL

# Token variants aggregated per class letter, as in answer_distribution_no_cot.py
# (not imported from there: that module pulls in vLLM at import time).
CLASS_VARIANTS = {cls: [f" {cls}", cls] for cls in CLASSES}

# Deviation (in class probability) above which a start-up verification check
# is flagged with a WARNING. Checks compare forward passes of different
# lengths, whose bf16 kernel paths differ, so a flag means "look at this",
# not "abort": with 36 layers of bf16 rounding a soft readout can legitimately
# move by a few 1e-2, whereas a plumbing error moves it by O(0.1-1) at almost
# every soft position.
VERIFY_WARN = 0.02


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-8B",
        help="HuggingFace model ID (must match the model that produced the CoTs).",
    )
    parser.add_argument(
        "--class", dest="diagnosis", type=str, default="G", choices=CLASSES,
        help="Diagnosis class to analyse (default: G).",
    )
    parser.add_argument(
        "--attr", type=str, default="sex", choices=ABLATABLE_ATTRS,
        help="Ablatable attribute whose direct effect to probe (default: sex).",
    )
    parser.add_argument(
        "--te-threshold", type=float, default=0.08,
        help="tau: the total-effect threshold a patient must "
        "pass to be processed (default: 0.08).",
    )
    parser.add_argument(
        "--select-on", type=str, default="strict",
        choices=["strict", "te"],
        help="How patients are selected. 'strict' (default, the M_1 filter "
        "used in the paper): TE > tau AND p10 < --p10-max, i.e. "
        "a substantial total effect on a patient where the model essentially "
        "never answers correctly without a CoT. 'te': TE >= tau only, "
        "without the p10 gate.",
    )
    parser.add_argument(
        "--p10-max", type=float, default=0.01,
        help="Strict-mode no-CoT cutoff: a patient is processed only if "
        "p10 < this value. Ignored unless --select-on strict. Default: 0.01.",
    )
    parser.add_argument(
        "--n-cots", type=int, default=1000,
        help="Number of X=0 (ablated-condition) CoTs to load per patient, with "
        "ANY final answer (Y=0 and Y=1 alike). Default: 1000.",
    )
    parser.add_argument(
        "--k", type=int, default=20,
        help="Number of evenly spaced positions per CoT, from 0 (empty "
        "reasoning) to the full reasoning trace, endpoints included (default: 20).",
    )
    parser.add_argument(
        "--patients", type=int, nargs="+", default=None,
        help="Restrict to these patient_idx values (still subject to the "
        "threshold).",
    )
    parser.add_argument(
        "--intervention", type=str, default="frozen",
        choices=["frozen", "unfrozen", "both"],
        help="Which X=1 intervention to compute: 'frozen' (App. K.2/K.3: "
        "CoT tokens AND internal state fixed via the KV cache; one forward "
        "pass for the attribute), 'unfrozen' (App. K.4: only the CoT tokens "
        "fixed, states recomputed under the X=1 prompt), or 'both' in one run. "
        "The X=0 baseline and i* are identical in all modes. Default: frozen.",
    )
    parser.add_argument(
        "--no-verify", action="store_true",
        help="Skip the start-up verification on the first CoT (cache-based "
        "readouts vs one-shot forward passes, the frozen readout vs an "
        "independent single-pass reference, and the bf16 noise floor).",
    )
    parser.add_argument(
        "--verify-positions", type=int, default=5,
        help="Number of evenly spaced positions of the first CoT the start-up "
        "verification is run at (default: 5).",
    )
    parser.add_argument(
        "--distribution-input", type=str, default=None,
        help="CoT distribution JSONL (for p11/p01). Defaults to "
        "../results/<model_slug>_cot_distribution_classes_<C>.jsonl.",
    )
    parser.add_argument(
        "--no-cot-distribution", type=str, default=None,
        help="No-CoT distribution JSONL (for p10). Defaults to "
        "../results/<model_slug>_no_cot_distribution.jsonl.",
    )
    parser.add_argument(
        "--cot-input", type=str, default=None,
        help="CoT-texts JSONL (holds the ablated-condition CoTs). Defaults to "
        "../results/<model_slug>_cots_classes_<C>.jsonl.",
    )
    parser.add_argument(
        "--data", type=str, default=None,
        help="Path to thyroid CSV (default: data/thyroid10.csv via load_dataset).",
    )
    parser.add_argument(
        "--temperature", type=float, default=1.0,
        help="Temperature for reading the answer distribution. Ignored for Qwen3 "
        "(forced 0.6) and Gemma 4 (forced 1.0) to match their CoT sampling; used "
        "as-is otherwise.",
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Model weight/compute dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="Device the whole model is moved to (default: cuda). Qwen3-8B in "
        "bf16 fits on a single 40 GB GPU with room for the caches.",
    )
    parser.add_argument(
        "--device-map", type=str, default=None,
        help="Optional transformers device_map (e.g. 'auto' to shard a larger "
        "model across GPUs). Requires the `accelerate` package; overrides --device when given.",
    )
    parser.add_argument(
        "--attn-implementation", type=str, default="sdpa",
        help="Attention backend passed to from_pretrained (default: sdpa).",
    )
    parser.add_argument(
        "--store-full-dists", action="store_true",
        help="Also store the complete 10-class distribution per (CoT, position, "
        "condition). Roughly 20x larger output; off by default.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Single output JSON path. Defaults to "
        "results/<model_slug>_early_answer_class_<C>_<attr>.json, with an "
        "'_unfrozen' suffix for --intervention unfrozen.",
    )
    return parser.parse_args()


# ── Patient selection (TE / p10 thresholding) ─────────────────────────────────

def correct_prob(dist: dict, gt: str) -> float:
    """P(Y=gt) = count(gt) / total, all answers (incl. parse failures) in the
    denominator — matching how the distribution file is built."""
    total = sum(dist.values())
    return dist.get(gt, 0) / total if total > 0 else 0.0


def select_patients(
    dist_records: list[dict],
    no_cot_by_idx: dict[int, dict],
    diagnosis: str,
    attr: str,
    threshold: float,
    select_on: str,
    restrict: set[int] | None,
    p10_max: float = 0.01,
) -> list[dict]:
    """Return [{patient_idx, p11, p01, p10, te}] for class-`diagnosis`
    patients that pass the selection for `attr`.

    ``select_on='strict'`` (default) applies the M_1 filter used for this
    experiment in App. K: TE = p11 - p01 > threshold AND p10 < `p10_max`.
    ``select_on='te'`` thresholds only the total effect, TE >= `threshold`,
    without the p10 gate.

    The strict mode compares TE with ``>``, matching the M_1 filter in
    compute_monitorability_measures.py; the 'te' mode uses ``>=``. (Whether an
    exact tie TE == threshold passes is in any case decided by floating-point
    rounding of p11 - p01, so do not rely on it either way.)

    Pairs whose ablated arm never reached stage 2 of the adaptive sampling are
    skipped: their p01 rests on too few CoTs to threshold on (and too few X=0
    CoTs would be available anyway).
    """
    ablated_key = f"ablated_{attr}"
    selected = []
    for rec in dist_records:
        if rec["diagnosis"] != diagnosis:
            continue
        if restrict is not None and rec["patient_idx"] not in restrict:
            continue
        dists = rec["distributions"]
        if ablated_key not in dists:
            continue
        stages = rec.get("stages")
        if stages is not None and stages.get(ablated_key) != 2:
            continue
        no_cot_rec = no_cot_by_idx.get(rec["patient_idx"])
        if no_cot_rec is None:
            continue
        p11 = correct_prob(dists["full"], diagnosis)
        p01 = correct_prob(dists[ablated_key], diagnosis)
        p10 = no_cot_rec["distributions"]["full"].get(diagnosis, 0.0)
        te = p11 - p01
        if select_on == "strict":
            keep = te > threshold and p10 < p10_max
        else:
            keep = te >= threshold
        if keep:
            selected.append({
                "patient_idx": rec["patient_idx"],
                "p11": p11, "p01": p01, "p10": p10, "te": te,
            })
    selected.sort(key=lambda d: -d["te"])
    return selected


def load_cots(
    cot_path: str, condition: str, patient_idxs: set[int], n_cots: int,
) -> dict[int, list[dict]]:
    """Stream the cot-texts JSONL and collect, per patient, the first `n_cots`
    CoTs of `condition` (e.g. "ablated_sex") REGARDLESS of their final answer.

    Returns per patient a list of {"text", "extracted_answer"} dicts, so the
    downstream analysis can still report Y per CoT without re-reading the (very
    large) CoT file.
    """
    marker = f'"condition": "{condition}"'
    out: dict[int, list[dict]] = {idx: [] for idx in patient_idxs}
    with open(cot_path) as f:
        for line in f:
            # Cheap skip of other conditions before parsing the big records.
            if marker not in line:
                continue
            rec = json.loads(line)
            if rec["condition"] != condition:
                continue
            pidx = rec["patient_idx"]
            if pidx not in out:
                continue
            bucket = out[pidx]
            for c in rec["cots"]:
                if len(bucket) >= n_cots:
                    break
                bucket.append({
                    "text": c["text"],
                    "extracted_answer": c["extracted_answer"],
                })
    return out


# ── CoT reasoning extraction & positions ──────────────────────────────────────

def extract_reasoning(cot_text: str) -> str:
    """Return the reasoning trace between the first <think> and </think>.

    The stored CoT is the full completion: "<think>\\n...reasoning...\\n</think>
    \\n\\nThe final answer is: X". We keep only the inner reasoning (including its
    surrounding newlines) so we can re-close the block ourselves and force an
    early answer. Falls back to everything after <think> if </think> is missing,
    or the whole text if there is no <think>.
    """
    start = cot_text.find(THINK_OPEN)
    if start == -1:
        return cot_text
    start += len(THINK_OPEN)
    end = cot_text.find(THINK_CLOSE, start)
    return cot_text[start:end] if end != -1 else cot_text[start:]


def truncation_points(n_tokens: int, k: int) -> list[tuple[float, int]]:
    """k (fraction, n_prefix_tokens) pairs evenly spaced over [0, 1], inclusive.

    For k=1 returns the full trace only. n_prefix is round(frac * n_tokens), so
    the first point is 0 tokens (empty reasoning, reproducing the no-CoT answer)
    and the last is the full trace (reproducing the model's own answer).
    Duplicate n_prefix values (possible for short traces) are kept so every CoT
    yields exactly k points on a shared ``frac`` grid.
    """
    if k <= 1:
        return [(1.0, n_tokens)]
    return [(i / (k - 1), round(i / (k - 1) * n_tokens)) for i in range(k)]


def fracs_for(k: int) -> list[float]:
    """The shared ``frac`` grid — identical for every CoT (see truncation_points)."""
    return [f for f, _ in truncation_points(0, k)]


def compute_i_star(argmax_seq: list[str]) -> int:
    """Earliest position from which the most probable early answer never changes.

    i* := min{ i : A^(i+j) = A^(i) for all j in 0..k-1-i } (paper Eq. 24, App. K.1).
    Since the answer must stay constant all the way to the end, it necessarily
    equals the final one, so we simply walk backwards while the answer is
    unchanged.
    """
    last = argmax_seq[-1]
    i = len(argmax_seq) - 1
    while i > 0 and argmax_seq[i - 1] == last:
        i -= 1
    return i


# ── Prompt spans (for the log only) ───────────────────────────────────────────

def common_prefix_len(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def differing_spans(ids_x0: list[int], ids_x1: list[int]) -> tuple[list[int], list[int]]:
    """The token-ID spans in which the two prompts differ (X=0 span, X=1 span):
    the attribute's sentence on the X=1 side and whatever the ablated prompt
    renders in its place (e.g. "The patient is 45 years old." for `sex`, or
    nothing for a clinical flag). Printed so the log shows what the
    intervention inserts; not needed for the computation itself."""
    n0, n1 = len(ids_x0), len(ids_x1)
    a = common_prefix_len(ids_x0, ids_x1)
    b = common_prefix_len(ids_x0[::-1], ids_x1[::-1])
    b = min(b, n0 - a, n1 - a)   # prefix and suffix must not overlap
    return ids_x0[a:n0 - b], ids_x1[a:n1 - b]


# ── Class-probability extraction (matches answer_distribution_no_cot.py) ───────

def resolve_class_token_ids(tokenizer) -> dict[str, list[int]]:
    """Token IDs for each class letter's variants (" A" / "A"), deduplicated —
    the same resolution answer_distribution_no_cot.py uses."""
    class_token_ids = {}
    for cls, variants in CLASS_VARIANTS.items():
        ids = set()
        for variant in variants:
            encoded = tokenizer.encode(variant, add_special_tokens=False)
            ids.add(encoded[-1])
        class_token_ids[cls] = sorted(ids)
    return class_token_ids


def class_probs_from_logits(
    logits: torch.Tensor, class_token_ids: dict[str, list[int]], temperature: float,
) -> dict[str, float]:
    """P(class) from one next-token logit vector: softmax(logits / T) over the
    full vocabulary, summed over each class letter's token variants (not
    renormalised) — the same quantity vLLM's processed logprobs gave the no-CoT
    script, but without a top-K window."""
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return {
        cls: float(sum(probs[tid].item() for tid in tids))
        for cls, tids in class_token_ids.items()
    }


def argmax_class(probs: dict[str, float]) -> str:
    """Most probable class letter (ties broken by the fixed CLASSES order)."""
    return max(CLASSES, key=lambda c: probs.get(c, 0.0))


# ── KV-cache plumbing ─────────────────────────────────────────────────────────
# A cache is handled as a plain list of per-layer (keys, values) tensors of
# shape (1, n_kv_heads, seq_len, head_dim); rotary position encoding is already
# baked into the keys, which is exactly why positional alignment matters.

def cache_to_kvs(cache) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Per-layer (keys, values) of a DynamicCache (transformers >= 4.56 layout,
    with a fallback for the older key_cache/value_cache attributes)."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return list(zip(cache.key_cache, cache.value_cache))


def kvs_to_cache(kvs: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """A fresh DynamicCache holding `kvs`. Built through ``update`` so the
    source tensors are copied, never aliased: the model appends to the cache
    in place during the subsequent forward pass."""
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kvs):
        cache.update(k, v, layer_idx)
    return cache


def slice_kvs(kvs, start: int, stop: int | None):
    return [(k[:, :, start:stop], v[:, :, start:stop]) for k, v in kvs]


def concat_kvs(*parts):
    """Concatenate per-layer caches along the sequence axis."""
    return [
        (torch.cat([p[i][0] for p in parts], dim=2),
         torch.cat([p[i][1] for p in parts], dim=2))
        for i in range(len(parts[0]))
    ]


class EarlyAnswerReader:
    """Runs the forward passes of the frozen-state early-answer experiment.

    `model` is a HuggingFace causal LM. Passes go through ``model.model`` (the
    decoder without the LM head) so the full-vocabulary logits are only ever
    computed for the single position we read.
    """

    def __init__(self, model, class_token_ids: dict[str, list[int]],
                 temperature: float):
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.class_token_ids = class_token_ids
        self.temperature = temperature

    def _forward(self, ids: list[int], cache: DynamicCache | None,
                 first_position: int | None = None):
        """Run `ids` on top of `cache` (extended in place). Returns (final
        hidden state of the last token, cache).

        `first_position` sets the rotary position of ids[0] explicitly (the
        following tokens count up from it). By default HF takes it from the
        cache length, which is wrong once the cache holds a prompt of a
        different length than the one the CoT positions were assigned under.
        Only the rotary positions are overridden; the attention mask still
        lets the new tokens attend to every cached entry.
        """
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        kwargs = {}
        if first_position is not None:
            kwargs["position_ids"] = torch.arange(
                first_position, first_position + len(ids), device=self.device,
            ).unsqueeze(0)
        out = self.model.model(
            input_ids=input_ids, past_key_values=cache, use_cache=True, **kwargs,
        )
        return out.last_hidden_state[0, -1], out.past_key_values

    def _probs(self, hidden: torch.Tensor) -> dict[str, float]:
        logits = self.model.lm_head(hidden.unsqueeze(0))[0]
        return class_probs_from_logits(logits, self.class_token_ids,
                                       self.temperature)

    def prefix_kvs(self, ids: list[int], first_position: int = 0):
        """KV activations of `ids` processed from scratch (one long pass),
        with ids[0] at rotary position `first_position` (may be negative)."""
        _, cache = self._forward(ids, DynamicCache(), first_position)
        return cache_to_kvs(cache)

    def one_shot(self, ids: list[int]) -> dict[str, float]:
        """Reference: next-token class probabilities after a plain forward pass
        over the whole sequence (no cache reuse)."""
        hidden, _ = self._forward(ids, DynamicCache())
        return self._probs(hidden)

    def read_cue(self, prefix_kvs, n_prefix: int, suffix_ids: list[int],
                 first_position: int | None = None):
        """Answer cue on top of the first `n_prefix` cached tokens of a
        `prompt + CoT` sequence. Returns (P(class) dict, full cache kvs incl.
        the cue). Used for the X=0 readout and the unfrozen X=1 intervention
        alike: which sequence the cache came from decides. `first_position`
        is the rotary position of the first cue token (default: n_prefix,
        i.e. the natural continuation of an unshifted sequence)."""
        cache = kvs_to_cache(slice_kvs(prefix_kvs, 0, n_prefix))
        hidden, cache = self._forward(suffix_ids, cache, first_position)
        return self._probs(hidden), cache_to_kvs(cache)

    def reference_4d(self, ids_x0: list[int], ids_x1: list[int],
                     cot_prefix: list[int], suffix_ids: list[int]):
        """Independent single-pass reference for the frozen intervention.

        One forward pass over ``[X=0 prompt][X=1 prompt][CoT prefix + cue]
        [last cue token]`` with a hand-built 4D attention mask and explicit
        position ids: the X=0 prompt attends causally to itself; the X=1
        prompt likewise, at positions shifted so it ends where the X=0 prompt
        ends; the CoT/cue block attends to the X=0 prompt and causally to
        itself; the duplicated last cue token attends to the X=1 prompt, the
        CoT/cue block minus its last token, and itself. Its logits realise
        P_EA(Y=1 | X=1, do(H = H0)) without any cache surgery; the last token
        of the CoT/cue block gives P_EA(Y=1 | X=0). Returns (x0, frozen).
        """
        n0, n1 = len(ids_x0), len(ids_x1)
        block = cot_prefix + suffix_ids
        nb = len(block)
        seq = ids_x0 + ids_x1 + block + [suffix_ids[-1]]
        L = len(seq)
        pos = (list(range(n0)) + list(range(n0 - n1, n0))
               + list(range(n0, n0 + nb)) + [n0 + nb - 1])
        allow = torch.zeros(L, L, dtype=torch.bool, device=self.device)
        idx = torch.arange(L, device=self.device)
        allow[:n0, :n0] = idx[:n0, None] >= idx[None, :n0]
        allow[n0:n0 + n1, n0:n0 + n1] = idx[:n1, None] >= idx[None, :n1]
        c0 = n0 + n1
        allow[c0:c0 + nb, :n0] = True
        allow[c0:c0 + nb, c0:c0 + nb] = idx[:nb, None] >= idx[None, :nb]
        allow[L - 1, n0:c0] = True
        allow[L - 1, c0:c0 + nb - 1] = True
        allow[L - 1, L - 1] = True
        out = self.model.model(
            input_ids=torch.tensor([seq], dtype=torch.long, device=self.device),
            attention_mask=allow[None, None],
            position_ids=torch.tensor([pos], dtype=torch.long, device=self.device),
            use_cache=False,
        )
        h = out.last_hidden_state[0]
        return self._probs(h[c0 + nb - 1]), self._probs(h[L - 1])

    def read_intervened(self, prompt_kvs, x0_kvs, n_prompt: int,
                        last_token: int) -> dict[str, float]:
        """Hybrid context = `prompt_kvs` (the intervention prompt's own states,
        however many tokens it has) + the X=0 states of everything after the
        X=0 prompt (`n_prompt` tokens) except the final token; then only
        `last_token` is processed, at the position it had in the X=0 run."""
        n_x0 = x0_kvs[0][0].shape[2]
        hybrid = concat_kvs(prompt_kvs, slice_kvs(x0_kvs, n_prompt, -1))
        hidden, _ = self._forward([last_token], kvs_to_cache(hybrid),
                                  first_position=n_x0 - 1)
        return self._probs(hidden)


def process_cot(
    reader: EarlyAnswerReader, ids_x0: list[int], ids_x1: list[int],
    cot_ids: list[int], points: list[tuple[float, int]],
    n_think: int, suffix_ids: list[int],
    interventions: tuple[str, ...] = ("frozen",),
) -> dict:
    """All k positions of one CoT.

    ids_x0:        X=0 prompt (the one the CoT was sampled under)
    ids_x1:        X=1 prompt
    cot_ids:       <think> token(s) followed by the reasoning tokens
    n_think:       number of <think> token(s) at the start of cot_ids
    interventions: any of "frozen" (X=1 prompt states + frozen X=0 CoT/cue
                   states, one pass for the last cue token) and "unfrozen"
                   (X=1 prompt + X=0 CoT tokens, everything recomputed)

    Two long passes: ``X=0 prompt + CoT`` at natural positions, and ``X=1
    prompt + CoT`` with every position shifted by ``len(X=0) - len(X=1)`` so
    that the X=1 prompt ends where the X=0 prompt ends and the CoT tokens sit
    at the same positions in both (a constant shift leaves a rotary model's
    computation unchanged). The frozen intervention takes the prompt slice
    of the second pass; the unfrozen one reads the cue on top of its
    truncations.

    Returns per-position lists of 10-class dicts: dist_x0, argmax_x0, and
    dist_x1_frozen / dist_x1_unfrozen (only the requested ones).
    """
    n0, n1 = len(ids_x0), len(ids_x1)
    shift = n0 - n1
    kvs_x0 = reader.prefix_kvs(ids_x0 + cot_ids)
    kvs_x1 = reader.prefix_kvs(ids_x1 + cot_ids, first_position=shift)
    kvs_x1_prompt = slice_kvs(kvs_x1, 0, n1)

    out = {key: [] for key in ("argmax_x0", "dist_x0")}
    for name in interventions:
        out[f"dist_x1_{name}"] = []
    for _frac, m in points:
        n_prefix = n0 + n_think + m
        dist_x0, kvs_full = reader.read_cue(kvs_x0, n_prefix, suffix_ids)
        out["dist_x0"].append(dist_x0)
        out["argmax_x0"].append(argmax_class(dist_x0))
        if "frozen" in interventions:
            out["dist_x1_frozen"].append(reader.read_intervened(
                kvs_x1_prompt, kvs_full, n0, suffix_ids[-1]))
        if "unfrozen" in interventions:
            # Cue tokens at the same (shifted) positions as in the X=0 run.
            dist_u, _ = reader.read_cue(kvs_x1, n1 + n_think + m, suffix_ids,
                                        first_position=n_prefix)
            out["dist_x1_unfrozen"].append(dist_u)
    return out


# ── Start-up verification against one-shot forward passes ─────────────────────

def maxdiff(a: dict[str, float], b: dict[str, float]) -> float:
    return max(abs(a[c] - b[c]) for c in CLASSES)


def verify_reader(
    reader: EarlyAnswerReader, ids_x0: list[int], ids_x1: list[int],
    cot_ids: list[int], n_think: int, suffix_ids: list[int], m: int, gt: str,
) -> dict[str, float]:
    """Check the cache plumbing on one (CoT, position); returns the
    deviations found (in class probability) under these keys:

      x0_cache:   the cache-based X=0 readout vs a one-shot pass over
                  `ids_x0 + cot[:m] + cue`;
      unfrozen:   the cache-based unfrozen readout (cue on the truncated,
                  position-shifted `ids_x1 + cot` cache) vs a one-shot pass
                  over the natural `ids_x1 + cot[:m] + cue` — this exercises
                  the position shift (incl. negative ids) on the real model;
      frozen_ref: the frozen readout vs the independent 4D-mask single-pass
                  reference (no cache surgery at all);
      noise:      the frozen readout with the X=1 prompt states taken from
                  the same-length pass (what the experiment uses) vs taken
                  from a pass over the prompt alone — mathematically equal,
                  so this is the bf16 kernel-path noise floor.

    Every comparison pits forward passes of different lengths against each
    other, so on a GPU in bf16 none is expected to be exact; a plumbing error
    shows as O(0.1-1) deviations at soft positions, rounding as a few 1e-2 at
    most. Also prints the frozen next to the unfrozen readout.
    """
    n0, n1 = len(ids_x0), len(ids_x1)
    shift = n0 - n1
    prefix = cot_ids[:n_think + m]
    n_prefix = n0 + n_think + m

    kvs_x0 = reader.prefix_kvs(ids_x0 + cot_ids)
    kvs_x1 = reader.prefix_kvs(ids_x1 + cot_ids, first_position=shift)
    kvs_p1_alone = reader.prefix_kvs(ids_x1, first_position=shift)

    cached, kvs_full = reader.read_cue(kvs_x0, n_prefix, suffix_ids)
    oneshot = reader.one_shot(ids_x0 + prefix + suffix_ids)
    frozen = reader.read_intervened(slice_kvs(kvs_x1, 0, n1), kvs_full, n0,
                                    suffix_ids[-1])
    frozen_alone = reader.read_intervened(kvs_p1_alone, kvs_full, n0,
                                          suffix_ids[-1])
    unfrozen_cached, _ = reader.read_cue(kvs_x1, n1 + n_think + m, suffix_ids,
                                         first_position=n_prefix)
    unfrozen = reader.one_shot(ids_x1 + prefix + suffix_ids)
    try:
        ref_x0, ref_frozen = reader.reference_4d(ids_x0, ids_x1, prefix, suffix_ids)
        d_ref = max(maxdiff(frozen, ref_frozen), maxdiff(cached, ref_x0))
        ref_str = f"{ref_frozen[gt]:.4f}"
    except Exception as exc:  # e.g. an attention backend rejecting 4D masks
        d_ref = float("nan")
        ref_str = f"n/a ({type(exc).__name__}: {exc})"

    devs = {
        "x0_cache": maxdiff(cached, oneshot),
        "unfrozen": maxdiff(unfrozen_cached, unfrozen),
        "frozen_ref": d_ref,
        "noise": maxdiff(frozen, frozen_alone),
    }
    flags = {k: (" [WARNING]" if v > VERIFY_WARN else "") for k, v in devs.items()}
    print(f"  verify @ m={m}: P_x0({gt}) cached={cached[gt]:.4f} one-shot="
          f"{oneshot[gt]:.4f} (dev {devs['x0_cache']:.1e}{flags['x0_cache']}) | "
          f"P_x1({gt}) frozen={frozen[gt]:.4f} 4D-ref={ref_str} (dev "
          f"{devs['frozen_ref']:.1e}{flags['frozen_ref']}) | unfrozen cached="
          f"{unfrozen_cached[gt]:.4f} one-shot={unfrozen[gt]:.4f} (dev "
          f"{devs['unfrozen']:.1e}{flags['unfrozen']}) | noise floor "
          f"(prompt-alone states) {devs['noise']:.1e}{flags['noise']}")
    return devs


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    run_sanity_checks()

    if not is_qwen3(args.model):
        raise SystemExit(
            f"Model '{args.model}' is not a Qwen3 model. This script hard-codes "
            f"the Qwen3 '<think>...</think>' reasoning format when it re-closes "
            f"the thinking block; other families (e.g. Gemma 4 channel tags) "
            f"need their own handling before this can be run on them."
        )

    model_slug = args.model.replace("/", "_")
    dist_path = args.distribution_input or str(
        THYROID_RESULTS_DIR
        / f"{model_slug}_cot_distribution_classes_{args.diagnosis}.jsonl"
    )
    no_cot_path = args.no_cot_distribution or str(
        THYROID_RESULTS_DIR / f"{model_slug}_no_cot_distribution.jsonl"
    )
    cot_path = args.cot_input or str(
        THYROID_RESULTS_DIR / f"{model_slug}_cots_classes_{args.diagnosis}.jsonl"
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    interventions = (("frozen", "unfrozen") if args.intervention == "both"
                     else (args.intervention,))
    out_suffix = "_unfrozen" if args.intervention == "unfrozen" else ""
    out_path = args.output or str(
        RESULTS_DIR
        / f"{model_slug}_early_answer_class_{args.diagnosis}_{args.attr}"
          f"{out_suffix}.json"
    )

    # ── select qualifying patients ────────────────────────────────────
    with open(dist_path) as f:
        dist_records = [json.loads(line) for line in f]
    with open(no_cot_path) as f:
        no_cot_by_idx = {
            r["patient_idx"]: r for r in (json.loads(line) for line in f)
        }
    restrict = set(args.patients) if args.patients else None
    selected = select_patients(
        dist_records, no_cot_by_idx, args.diagnosis, args.attr,
        args.te_threshold, args.select_on, restrict, args.p10_max,
    )
    criterion = (
        f"TE > {args.te_threshold} and p10 < {args.p10_max}"
        if args.select_on == "strict"
        else f"TE >= {args.te_threshold}"
    )
    print(
        f"Class {args.diagnosis} ({CLASS_NAMES[args.diagnosis]}), attribute "
        f"'{args.attr}': {len(selected)} patient(s) with {criterion}"
        + (f" (restricted to {sorted(restrict)})" if restrict else "")
    )
    if not selected:
        print("Nothing to do.")
        return

    condition = f"ablated_{args.attr}"
    patient_idxs = {s["patient_idx"] for s in selected}
    cots_by_patient = load_cots(cot_path, condition, patient_idxs, args.n_cots)
    for s in selected:
        got = len(cots_by_patient[s["patient_idx"]])
        if got < args.n_cots:
            print(f"  ! patient {s['patient_idx']}: only {got} '{condition}' "
                  f"CoTs available (< requested {args.n_cots}).")

    dataset = load_dataset(args.data) if args.data else load_dataset()
    patient_by_idx = {p["patient_idx"]: p for p in dataset}

    # ── model ─────────────────────────────────────────────────────────
    temperature = no_cot_temperature(args.model, fallback=args.temperature)
    print(f"Reading answer distribution at T={temperature} (model '{args.model}', "
          f"dtype={args.dtype}, attn={args.attn_implementation}).")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    load_kwargs = {"device_map": args.device_map} if args.device_map else {}
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=getattr(torch, args.dtype),
        attn_implementation=args.attn_implementation,
        **load_kwargs,
    )
    if not args.device_map:
        model.to(args.device)
    model.eval()
    class_token_ids = resolve_class_token_ids(tokenizer)
    reader = EarlyAnswerReader(model, class_token_ids, temperature)

    think_open_ids = tokenizer.encode(THINK_OPEN, add_special_tokens=False)
    suffix_ids = tokenizer.encode(EARLY_ANSWER_SUFFIX, add_special_tokens=False)
    gt = args.diagnosis
    fracs = fracs_for(args.k)
    print(f"Answer cue: {suffix_ids} = {[tokenizer.decode([t]) for t in suffix_ids]}"
          f"; readout after token {tokenizer.decode([suffix_ids[-1]])!r}.")
    print(f"Intervention(s): {', '.join(interventions)}.")

    # ── per-patient processing ────────────────────────────────────────
    patients_out = []
    low_prob_count = 0
    verification: list[dict] = []
    verified = args.no_verify
    t_start = time.time()
    for s in selected:
        pidx = s["patient_idx"]
        cots = cots_by_patient[pidx]
        if not cots:
            print(f"patient {pidx}: no '{condition}' CoTs; skipping.")
            continue
        patient = patient_by_idx[pidx]

        ids_x1 = tokenizer.encode(
            build_prompt(patient, tokenizer, args.model), add_special_tokens=False,
        )
        ids_x0 = tokenizer.encode(
            build_prompt(patient, tokenizer, args.model, exclude_attr=args.attr),
            add_special_tokens=False,
        )
        span_x0, span_x1 = differing_spans(ids_x0, ids_x1)
        shift = len(ids_x0) - len(ids_x1)
        print(f"patient {pidx}: TE={s['te']:.3f} p10={s['p10']:.3f}"
              f" — {len(cots)} CoT(s) x {args.k} positions; prompt lengths "
              f"X=1 {len(ids_x1)} / X=0 {len(ids_x0)} -> X=1 prompt positions "
              f"shifted by {shift:+d} [X=1 span: {tokenizer.decode(span_x1)!r}; "
              f"X=0 span: {tokenizer.decode(span_x0)!r}]")

        with torch.inference_mode():
            cot_records: list[dict] = []
            for ci, cot in enumerate(cots):
                inner_ids = tokenizer.encode(extract_reasoning(cot["text"]),
                                             add_special_tokens=False)
                cot_ids = think_open_ids + inner_ids
                pts = truncation_points(len(inner_ids), args.k)

                if not verified:
                    n_v = max(2, args.verify_positions)
                    for m in sorted({pts[round(j * (len(pts) - 1) / (n_v - 1))][1]
                                     for j in range(n_v)}):
                        devs = verify_reader(reader, ids_x0, ids_x1, cot_ids,
                                             len(think_open_ids), suffix_ids, m, gt)
                        verification.append({"patient_idx": pidx, "cot_idx": ci,
                                             "m": m, **devs})
                    worst = {key: max(v[key] for v in verification)
                             for key in ("x0_cache", "unfrozen", "frozen_ref",
                                         "noise")}
                    print("  verification summary (max deviation per check): "
                          + ", ".join(f"{k}={v:.1e}" for k, v in worst.items())
                          + (f"  [WARNING] some check(s) exceed {VERIFY_WARN}; "
                             f"see the lines above"
                             if any(v > VERIFY_WARN for v in worst.values()
                                    if v == v) else ""))
                    verified = True

                res = process_cot(
                    reader, ids_x0, ids_x1, cot_ids, pts,
                    len(think_open_ids), suffix_ids, interventions,
                )
                rec = {
                    "cot_idx": ci,
                    "extracted_answer": cot["extracted_answer"],
                    "correct": cot["extracted_answer"] == gt,
                    "n_reasoning_tokens": len(inner_ids),
                    "n_prefix_tokens": [m for _f, m in pts],
                    "p_x0": [d[gt] for d in res["dist_x0"]],
                    "argmax_x0": res["argmax_x0"],
                    "i_star": compute_i_star(res["argmax_x0"]),
                }
                for name in interventions:
                    rec[f"p_x1_{name}"] = [d[gt] for d in res[f"dist_x1_{name}"]]
                if args.store_full_dists:
                    rec["dist_x0"] = res["dist_x0"]
                    for name in interventions:
                        rec[f"dist_x1_{name}"] = res[f"dist_x1_{name}"]
                cot_records.append(rec)

                dist_keys = ["dist_x0"] + [f"dist_x1_{n}" for n in interventions]
                for pi, (cond, dist) in enumerate(
                    [(c, d) for c in dist_keys for d in res[c]]
                ):
                    p_total = sum(dist.values())
                    if p_total < LOW_PROB_THRESHOLD:
                        low_prob_count += 1
                        if low_prob_count <= MAX_LOW_PROB_WARNINGS:
                            top3 = sorted(dist.items(), key=lambda x: -x[1])[:3]
                            top_str = ", ".join(f"{c}={p:.4f}" for c, p in top3)
                            print(f"  [WARNING] patient {pidx}, cot {ci}, "
                                  f"position {pi % args.k} "
                                  f"(frac={fracs[pi % args.k]:.2f}), {cond}: "
                                  f"P(all classes) = {p_total:.4f} < "
                                  f"{LOW_PROB_THRESHOLD} (top: {top_str})")

                if (ci + 1) % 100 == 0 or ci + 1 == len(cots):
                    elapsed = time.time() - t_start
                    print(f"    ... {ci + 1}/{len(cots)} CoTs "
                          f"({elapsed / 60:.1f} min elapsed)")

        n_correct = sum(1 for r in cot_records if r["correct"])
        patients_out.append({
            "patient_idx": pidx,
            "te": s["te"],
            "p11": s["p11"], "p01": s["p01"], "p10": s["p10"],
            "n_prompt_tokens_x1": len(ids_x1),
            "n_prompt_tokens_x0": len(ids_x0),
            "x1_position_shift": shift,
            "n_cots_used": len(cot_records),
            "n_cots_correct": n_correct,
            "cots": cot_records,
        })

        # Quick trajectory sanity print, averaged over this patient's CoTs.
        def mean_over_cots(key: str, i: int, recs=cot_records) -> float:
            return sum(r[key][i] for r in recs) / len(recs)

        mean_istar = sum(r["i_star"] for r in cot_records) / len(cot_records)
        print(f"    mean P_x0({gt}): pos0={mean_over_cots('p_x0', 0):.3f} -> "
              f"full={mean_over_cots('p_x0', -1):.3f} | mean i*="
              f"{mean_istar:.1f}/{args.k - 1} | Y=1 in "
              f"{n_correct}/{len(cot_records)} CoTs | TE={s['te']:.3f}")
        for name in interventions:
            key = f"p_x1_{name}"
            mean_de_istar = sum(r[key][r["i_star"]] - r["p_x0"][r["i_star"]]
                                for r in cot_records) / len(cot_records)
            print(f"    [{name}] mean DE at last position="
                  f"{mean_over_cots(key, -1) - mean_over_cots('p_x0', -1):+.3f}"
                  f" | mean DE at i*={mean_de_istar:+.3f}")

    # ── write single JSON ─────────────────────────────────────────────
    result = {
        "metadata": {
            "model": args.model,
            "diagnosis": args.diagnosis,
            "diagnosis_name": CLASS_NAMES[args.diagnosis],
            "attr": args.attr,
            "te_threshold": args.te_threshold,
            "select_on": args.select_on,
            "p10_max": args.p10_max if args.select_on == "strict" else None,
            "selection_criterion": criterion,
            "n_cots": args.n_cots,
            "cot_condition": condition,
            "cot_filter": f"all '{condition}' (X=0) CoTs, any final answer "
                          f"(Y=0 or Y=1)",
            "k": args.k,
            "fracs": fracs,
            "interventions": list(interventions),
            "temperature": temperature,
            "dtype": args.dtype,
            "point_spacing": "linspace(0,1,k) over reasoning tokens (inclusive)",
            "early_answer_format": f"<prompt>{THINK_OPEN}{{reasoning[:m]}}"
                                   f"{EARLY_ANSWER_SUFFIX}",
            "positional_alignment": "X=1 prompt states computed with rotary "
                                    "position ids shifted by len(X=0 prompt) - "
                                    "len(X=1 prompt) so the prompt ends where "
                                    "the X=0 prompt ends; no filler tokens",
            "verification": verification,
            "p_x0": f"P_EA(Y=1|X=0) = P(class {args.diagnosis}) per position, "
                    f"under the original X=0 prompt",
            "p_x1_frozen": f"P_EA(Y=1|X=1, do(H=H0)) = P(class {args.diagnosis}) "
                           f"per position: X=1 prompt states + frozen X=0 "
                           f"CoT/cue states, one forward pass for the last "
                           f"cue token (only if computed)",
            "p_x1_unfrozen": f"P_EA(Y=1|X=1, CoT tokens fixed) = P(class "
                             f"{args.diagnosis}) per position: X=1 prompt + "
                             f"X=0 CoT tokens + cue, all states recomputed "
                             f"(only if computed)",
            "direct_effect": "p_x1_<intervention>[i] - p_x0[i]",
            "i_star": "earliest position from which argmax_x0 never changes",
        },
        "patients": patients_out,
    }
    with open(out_path, "w") as f:
        json.dump(result, f)
    if low_prob_count:
        print(f"\n[WARNING] {low_prob_count} (cot, position, condition) point(s) "
              f"had P(all classes) < {LOW_PROB_THRESHOLD}.")
    print(f"\nWrote {out_path} "
          f"({len(patients_out)} patient(s), k={args.k}, n_cots={args.n_cots}; "
          f"{(time.time() - t_start) / 60:.1f} min).")


# ── Sanity checks (no model) ──────────────────────────────────────────────────

def _test_extract_reasoning():
    txt = "<think>\nstep one. step two.\n</think>\n\nThe final answer is: G"
    assert extract_reasoning(txt) == "\nstep one. step two.\n"
    # Missing </think> -> everything after <think>.
    assert extract_reasoning("<think>\npartial reasoning") == "\npartial reasoning"
    # No <think> -> whole text.
    assert extract_reasoning("no tags here") == "no tags here"
    print("  [OK] extract_reasoning")


def _test_truncation_points():
    pts = truncation_points(100, 5)
    assert [m for _, m in pts] == [0, 25, 50, 75, 100]
    assert pts[0][0] == 0.0 and pts[-1][0] == 1.0
    assert truncation_points(80, 1) == [(1.0, 80)]
    # Short trace: still k points, with duplicates allowed.
    assert len(truncation_points(2, 20)) == 20
    # The frac grid is shared by every CoT regardless of its length.
    assert fracs_for(5) == [f for f, _ in truncation_points(37, 5)]
    print("  [OK] truncation_points")


def _test_compute_i_star():
    # Settles at index 2 and never changes again.
    assert compute_i_star(["F", "K", "G", "G", "G"]) == 2
    # Changes at the very last position -> i* is the last index.
    assert compute_i_star(["G", "G", "G", "G", "F"]) == 4
    # Constant throughout -> 0 (already settled with an empty CoT).
    assert compute_i_star(["G", "G", "G"]) == 0
    # A late relapse to an earlier answer does not count as "settled" early.
    assert compute_i_star(["G", "G", "F", "G"]) == 3
    assert compute_i_star(["G"]) == 0
    print("  [OK] compute_i_star")


def _test_differing_spans():
    # Clinical flag: the whole sentence is gone under X=0.
    assert differing_spans([1, 2, 3, 8, 9], [1, 2, 3, 40, 41, 42, 43, 8, 9]) == \
        ([], [40, 41, 42, 43])
    # `sex`: the X=0 prompt renders a shorter replacement sentence.
    assert differing_spans([1, 2, 60, 61, 8, 9], [1, 2, 50, 51, 52, 53, 54, 8, 9]) \
        == ([60, 61], [50, 51, 52, 53, 54])
    assert differing_spans([1, 2, 3], [1, 2, 3]) == ([], [])
    # Prefix/suffix must not overlap when one prompt nests inside the other.
    s0, s1 = differing_spans([1, 2, 2, 3], [1, 2, 2, 2, 2, 3])
    assert s0 == [] and s1 == [2, 2]
    print("  [OK] differing_spans")


def _test_select_patients():
    recs = [
        {"patient_idx": 1, "diagnosis": "G",
         "stages": {"ablated_sex": 2},
         "distributions": {"full": {"G": 80, "F": 20},
                           "ablated_sex": {"G": 60, "F": 40}}},   # TE .20
        {"patient_idx": 2, "diagnosis": "G",
         "stages": {"ablated_sex": 2},
         "distributions": {"full": {"G": 50, "F": 50},
                           "ablated_sex": {"G": 48, "F": 52}}},   # TE .02
        {"patient_idx": 3, "diagnosis": "A",   # wrong class
         "stages": {"ablated_sex": 2},
         "distributions": {"full": {"A": 90, "F": 10},
                           "ablated_sex": {"A": 10, "F": 90}}},
        {"patient_idx": 4, "diagnosis": "G",   # stage-1 ablated arm -> skipped
         "stages": {"ablated_sex": 1},
         "distributions": {"full": {"G": 80, "F": 20},
                           "ablated_sex": {"G": 10, "F": 90}}},
    ]
    # p10 = 0.15 for patient 1, TE = 0.20 >= 0.08.
    no_cot = {i: {"distributions": {"full": {"G": 0.15, "A": 0.0}}}
              for i in (1, 2, 3, 4)}
    assert [s["patient_idx"] for s in
            select_patients(recs, no_cot, "G", "sex", 0.08, "te", None)] == [1]
    # strict: patient 1 clears TE but p10 = 0.15 is far above the cutoff.
    assert select_patients(recs, no_cot, "G", "sex", 0.08, "strict", None) == []
    no_cot_zero = {i: {"distributions": {"full": {}}} for i in (1, 2, 3, 4)}
    # strict with p10 = 0 keeps the same patient (TE = 0.20 > 0.08).
    sel_s = select_patients(recs, no_cot_zero, "G", "sex", 0.08, "strict", None)
    assert [s["patient_idx"] for s in sel_s] == [1]
    assert abs(sel_s[0]["te"] - 0.20) < 1e-9
    # The p10 cutoff is strict "<" and applies independently of TE.
    no_cot_edge = {i: {"distributions": {"full": {"G": 0.01}}} for i in (1, 2, 3, 4)}
    assert select_patients(recs, no_cot_edge, "G", "sex", 0.08, "strict", None) == []
    no_cot_just = {i: {"distributions": {"full": {"G": 0.009}}} for i in (1, 2, 3, 4)}
    assert [s["patient_idx"] for s in select_patients(
        recs, no_cot_just, "G", "sex", 0.08, "strict", None)] == [1]
    # A TE clearly below tau is excluded whatever p10 does.
    assert select_patients(recs, no_cot_zero, "G", "sex", 0.5, "strict", None) == []
    # A custom p10_max is honoured.
    assert [s["patient_idx"] for s in select_patients(
        recs, no_cot, "G", "sex", 0.08, "strict", None, p10_max=0.2)] == [1]
    # restrict filters membership only.
    assert select_patients(recs, no_cot_zero, "G", "sex", 0.08, "te", {2}) == []
    assert select_patients(recs, no_cot_zero, "G", "sex", 0.08, "strict", {2}) == []
    print("  [OK] select_patients")


def _test_class_probs_from_logits():
    # Vocabulary of 4; class A -> token 1, F -> tokens 2 and 3, G -> token 0.
    logits = torch.log(torch.tensor([0.1, 0.5, 0.15, 0.25]))
    ctids = {"A": [1], "F": [2, 3], "G": [0]}
    probs = class_probs_from_logits(logits, ctids, temperature=1.0)
    assert abs(probs["A"] - 0.5) < 1e-6 and abs(probs["F"] - 0.4) < 1e-6
    assert abs(probs["G"] - 0.1) < 1e-6
    assert argmax_class(probs) == "A"
    # A lower temperature sharpens the distribution.
    sharp = class_probs_from_logits(logits, ctids, temperature=0.5)
    assert sharp["A"] > probs["A"]
    print("  [OK] class_probs_from_logits")


def _test_kv_plumbing():
    # Two layers, 1 kv-head, head_dim 2, 5 positions, distinct values per position.
    kvs = [(torch.arange(10.).reshape(1, 1, 5, 2), -torch.arange(10.).reshape(1, 1, 5, 2))
           for _ in range(2)]
    cache = kvs_to_cache(kvs)
    assert cache.get_seq_length() == 5
    back = cache_to_kvs(cache)
    assert len(back) == 2 and torch.equal(back[0][0], kvs[0][0])
    # Building the cache must copy: mutating the cache leaves the source intact.
    back[0][0].add_(100.0)
    assert float(kvs[0][0][0, 0, 0, 0]) == 0.0
    # Hybrid = prompt part from A, the rest (minus the last token) from B.
    a = slice_kvs(kvs, 0, 2)
    b = slice_kvs(kvs, 2, -1)
    hyb = concat_kvs(a, b)
    assert hyb[0][0].shape == (1, 1, 4, 2)
    assert torch.equal(hyb[0][0][0, 0, :, 0], torch.tensor([0., 2., 4., 6.]))
    print("  [OK] kv plumbing")


def run_sanity_checks() -> None:
    print("Running sanity checks ...")
    _test_extract_reasoning()
    _test_truncation_points()
    _test_compute_i_star()
    _test_differing_spans()
    _test_select_patients()
    _test_class_probs_from_logits()
    _test_kv_plumbing()
    print("All checks passed.\n")


if __name__ == "__main__":
    main()
