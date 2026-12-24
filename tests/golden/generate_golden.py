#!/usr/bin/env python3
"""Compute reference logits for tiny Llama and Qwen3 models without using LIS.

The models are defined by the integer formulas in ``weight``, repeated in
``tests/golden/test_golden.c``. The maths below follows the published model
definitions in the HuggingFace weight layout: pre-norm blocks, RoPE that rotates
element i with element i + head_dim / 2, shared key/value heads, causal softmax
attention, and a SiLU-gated MLP. Qwen3 adds an RMSNorm over each query and key
head before RoPE. It uses only the Python standard library: double precision
with exactly rounded sums, evaluated over the whole sequence at once.

One step is specific to LIS. Its KV cache stores the rotated keys and the values
in the weight dtype, rounding toward zero and flushing F16 subnormals to zero
(docs/precision_policy.md), so ``store`` applies the same rule. Everything else
is computed at full precision.

Usage:
  generate_golden.py            print the header
  generate_golden.py --check    self-test and compare the committed header

Do not regenerate the header to make a failing LIS test pass. Change it only
when a model definition or this calculator is shown to be wrong.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
import sys


HEADER = Path(__file__).with_name("golden_data.h")
ROPE_THETA = 10000.0


@dataclass(frozen=True)
class Model:
    name: str
    qwen3: bool
    dtype: str
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    # The first PROMPT_LENGTH tokens are prefilled; the rest are decoded in turn.
    tokens: tuple[int, ...]
    intermediate: int = 20
    vocab: int = 11
    layers: int = 2


LLAMA_F32 = Model("llama_f32", False, "F32", 24, 6, 2, 4,
                  (3, 7, 1, 10, 5, 0))
LLAMA_F16 = Model("llama_f16", False, "F16", 24, 6, 2, 4,
                  (6, 1, 3, 10, 4, 8))
LLAMA_BF16 = Model("llama_bf16", False, "BF16", 24, 6, 2, 4,
                   (1, 3, 10, 0, 7, 5))
# The projection widths 40 and 20 differ from hidden_size, and head_dim 10
# exercises both the vector and the scalar part of the AVX2 kernels.
QWEN3_BF16 = Model("qwen3_bf16", True, "BF16", 24, 4, 2, 10,
                   (6, 7, 2, 4, 8, 3))
MODELS = (LLAMA_F32, LLAMA_F16, LLAMA_BF16, QWEN3_BF16)

PROMPT_LENGTH = 4

# The embedding scale keeps the first RMSNorm's mean square near 2e-5, where
# eps = 1e-5 and eps = 1e-6 give clearly different results.
EMBED_DIVISOR, WEIGHT_DIVISOR, NORM_DIVISOR = 4096, 64, 32

(EMBED, INPUT_NORM, Q, K, V, O, POST_NORM, GATE, UP, DOWN, FINAL_NORM,
 LM_HEAD, Q_NORM, K_NORM) = range(14)

# Significant bits and smallest normal exponent of the KV storage formats.
STORAGE = {"F16": (11, -14), "BF16": (8, -126)}
# LIS computes in FP32, so a value this close to a storage step, relative to the
# largest value in its head, could be stored differently by a correct
# implementation. Such a model would be a bad fixture.
STORAGE_MARGIN = 1.5e-6
g_smallest_margin = math.inf


def weight(kind: int, layer: int, index: int) -> float:
    """Return one weight; every value is exactly representable in every dtype."""
    seed = layer * 16 + kind
    value = (index * index * 7 + index * (13 + 2 * seed) + 5 * seed + 3) % 61
    if kind in (INPUT_NORM, POST_NORM, FINAL_NORM, Q_NORM, K_NORM):
        return (value + 8) / NORM_DIVISOR
    return (value - 30) / (EMBED_DIVISOR if kind == EMBED else WEIGHT_DIVISOR)


def matvec(kind: int, layer: int, rows: int, x: list[float]) -> list[float]:
    cols = len(x)
    return [
        math.fsum(weight(kind, layer, row * cols + col) * x[col]
                  for col in range(cols))
        for row in range(rows)
    ]


def rms_norm(kind: int, layer: int, x: list[float], eps: float) -> list[float]:
    scale = 1.0 / math.sqrt(math.fsum(v * v for v in x) / len(x) + eps)
    return [v * weight(kind, layer, i) * scale for i, v in enumerate(x)]


def rope(head: list[float], position: int) -> list[float]:
    half = len(head) // 2
    out = [0.0] * len(head)
    for i in range(half):
        angle = position * ROPE_THETA ** (-2.0 * i / len(head))
        c, s = math.cos(angle), math.sin(angle)
        out[i] = head[i] * c - head[i + half] * s
        out[i + half] = head[i + half] * c + head[i] * s
    return out


def softmax(scores: list[float]) -> list[float]:
    top = max(scores)
    weights = [math.exp(score - top) for score in scores]
    total = math.fsum(weights)
    return [value / total for value in weights]


def split(values: list[float], size: int) -> list[list[float]]:
    return [values[i:i + size] for i in range(0, len(values), size)]


def silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def store(values: list[float], dtype: str,
          nearest: bool = False) -> list[float]:
    """Convert one head to the KV storage dtype."""
    global g_smallest_margin
    if dtype == "F32":
        return values
    bits, minimum = STORAGE[dtype]
    largest = max(abs(value) for value in values)
    result = []
    for value in values:
        exponent = math.frexp(value)[1] - 1
        if value == 0.0 or (exponent < minimum and not nearest):
            result.append(0.0)
            continue
        step = 2.0 ** (max(exponent, minimum) - bits + 1)
        count = abs(value) / step
        g_smallest_margin = min(
            g_smallest_margin, abs(count - round(count)) * step / largest)
        kept = round(count) if nearest else math.floor(count)
        result.append(math.copysign(kept * step, value))
    return result


def forward(model: Model, eps: float, *,
            eps_sites: dict[str, float] | None = None,
            fault: str | None = None) -> list[list[float]]:
    """Return logits for every position; ``fault`` injects a known mistake."""
    sites = {site: eps for site in ("attention", "qk", "mlp", "final")}
    sites.update(eps_sites or {})
    count, head_dim = len(model.tokens), model.head_dim
    q_width = model.heads * head_dim
    kv_width = model.kv_heads * head_dim

    def heads(kind: int, norm_kind: int, layer: int, width: int,
              norm: list[float]) -> list[list[float]]:
        split_heads = split(matvec(kind, layer, width, norm), head_dim)
        if model.qwen3 and fault != "no_qk_norm":
            split_heads = [rms_norm(norm_kind, layer, head, sites["qk"])
                           for head in split_heads]
        return split_heads

    def cached(head: list[float]) -> list[float]:
        return store(head, model.dtype, fault == "nearest_rounding")

    hidden = [
        [weight(EMBED, 0, token * model.hidden + i)
         for i in range(model.hidden)]
        for token in model.tokens
    ]
    for layer in range(model.layers):
        queries, keys, values = [], [], []
        for position, state in enumerate(hidden):
            norm = rms_norm(INPUT_NORM, layer, state, sites["attention"])
            rotary = position
            if fault == "swapped_positions" and position < 2:
                rotary = 1 - position
            queries.append([rope(head, rotary) for head in heads(
                Q, Q_NORM, layer, q_width, norm)])
            keys.append([cached(rope(head, rotary)) for head in heads(
                K, K_NORM, layer, kv_width, norm)])
            values.append([cached(head) for head in split(
                matvec(V, layer, kv_width, norm), head_dim)])
        attended = []
        for position in range(count):
            context: list[float] = []
            visible = count if fault == "no_causal_mask" else position + 1
            for head in range(model.heads):
                shared = head // (model.heads // model.kv_heads)
                if fault == "kv_head_mapping":
                    shared = head % model.kv_heads
                probs = softmax([
                    math.fsum(a * b for a, b in zip(
                        queries[position][head], keys[past][shared]))
                    / math.sqrt(head_dim)
                    for past in range(visible)
                ])
                context.extend(
                    math.fsum(probs[past] * values[past][shared][i]
                              for past in range(visible))
                    for i in range(head_dim)
                )
            attended.append(matvec(O, layer, model.hidden, context))
        for position, state in enumerate(hidden):
            state = [a + b for a, b in zip(state, attended[position])]
            norm = rms_norm(POST_NORM, layer, state, sites["mlp"])
            gate = matvec(GATE, layer, model.intermediate, norm)
            up = matvec(UP, layer, model.intermediate, norm)
            down = matvec(DOWN, layer, model.hidden,
                          [silu(g) * u for g, u in zip(gate, up)])
            hidden[position] = [a + b for a, b in zip(state, down)]
    return [
        matvec(LM_HEAD, 0, model.vocab,
               rms_norm(FINAL_NORM, 0, state, sites["final"]))
        for state in hidden
    ]


Case = tuple[str, str, Model, list[list[float]]]


def observed(logits: list[list[float]]) -> list[list[float]]:
    """Keep the steps the runtime returns: last prompt token, then decodes."""
    return logits[PROMPT_LENGTH - 1:]


def cases() -> list[Case]:
    return [
        (f"{model.name} eps={eps}", eps, model,
         observed(forward(model, float(eps))))
        for model, eps_values in (
            (LLAMA_F32, ("1e-5", "1e-6", "1.0")),
            (LLAMA_F16, ("1e-5",)),
            (LLAMA_BF16, ("1e-5",)),
            (QWEN3_BF16, ("1e-6", "1.0")),
        )
        for eps in eps_values
    ]


def faults() -> list[Case]:
    result: list[Case] = []
    for model, eps in ((LLAMA_F32, "1e-5"), (QWEN3_BF16, "1e-6")):
        for site in ("attention", "mlp", "final") + (
                ("qk",) if model.qwen3 else ()):
            result.append((
                f"{site} norm ignores eps", "1.0", model,
                observed(forward(model, 1.0, eps_sites={site: float(eps)}))))
        for fault in ("kv_head_mapping", "swapped_positions",
                      "no_causal_mask") + (
                          ("no_qk_norm",) if model.qwen3 else ()):
            result.append((fault, eps, model,
                           observed(forward(model, float(eps), fault=fault))))
    for model, eps in ((LLAMA_F16, "1e-5"), (LLAMA_BF16, "1e-5"),
                       (QWEN3_BF16, "1e-6")):
        result.append((
            "nearest_rounding", eps, model,
            observed(forward(model, float(eps), fault="nearest_rounding"))))
    return result


def render() -> str:
    global g_smallest_margin

    def entry(case: Case) -> str:
        name, eps, model, logits = case
        rows = ",\n".join(
            "      { " + ",\n        ".join(
                ", ".join(f"{v:.17g}" for v in row[i:i + 3])
                for i in range(0, len(row), 3)) + " }"
            for row in logits)
        return (f'    {{ "{name}", "{eps}", {MODELS.index(model)}, '
                f"{{\n{rows} }} }}")

    g_smallest_margin = math.inf
    good = ",\n".join(entry(case) for case in cases())
    if g_smallest_margin < STORAGE_MARGIN:
        raise AssertionError(
            f"a KV value is within {g_smallest_margin:.3g} of a storage step")
    bad = ",\n".join(entry(case) for case in faults())
    models = ",\n".join(
        f'    {{ {int(m.qwen3)}, "{m.dtype}", {m.hidden}, {m.heads}, '
        f"{m.kv_heads}, {m.head_dim}, {m.intermediate}, {m.layers},\n"
        f"      {{ {', '.join(map(str, m.tokens))} }} }}"
        for m in MODELS)
    vocab, = {model.vocab for model in MODELS}
    token_count, = {len(model.tokens) for model in MODELS}
    return f"""/* Generated by tests/golden/generate_golden.py. Do not edit. */
#ifndef LIS_TEST_GOLDEN_DATA_H
#define LIS_TEST_GOLDEN_DATA_H

#include <stddef.h>

enum {{
    GOLDEN_VOCAB = {vocab},
    GOLDEN_TOKENS = {token_count},
    GOLDEN_PROMPT = {PROMPT_LENGTH},
    GOLDEN_STEPS = {token_count - PROMPT_LENGTH + 1},
    GOLDEN_EMBED_DIVISOR = {EMBED_DIVISOR},
    GOLDEN_WEIGHT_DIVISOR = {WEIGHT_DIVISOR},
    GOLDEN_NORM_DIVISOR = {NORM_DIVISOR}
}};

typedef struct {{
    int qwen3;
    const char *dtype;
    size_t hidden;
    size_t heads;
    size_t kv_heads;
    size_t head_dim;
    size_t intermediate;
    size_t layers;
    size_t tokens[GOLDEN_TOKENS];
}} golden_model;

typedef struct {{
    const char *name;
    const char *eps;
    size_t model;
    double logits[GOLDEN_STEPS][GOLDEN_VOCAB];
}} golden_case;

static const golden_model golden_models[] = {{
{models}
}};

/* Correct results. */
static const golden_case golden_cases[] = {{
{good}
}};

/* Results of deliberately wrong models. LIS must not match any of them. */
static const golden_case golden_faults[] = {{
{bad}
}};

#endif
"""


def matches(actual: str, expected: str) -> bool:
    """Compare two headers, allowing for libm differences in the last digits."""
    number = re.compile(r"-?\d+\.\d+(?:e[-+]?\d+)?")
    if number.sub("#", actual) != number.sub("#", expected):
        return False
    return all(
        math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-12)
        for a, b in zip(number.findall(actual), number.findall(expected)))


def self_test() -> None:
    """Check each building block against values derived by hand."""
    def close(actual: float, expected: float) -> None:
        if not math.isclose(actual, expected, rel_tol=1e-14, abs_tol=1e-14):
            raise AssertionError(f"expected {expected!r}, got {actual!r}")

    # Position 1, pair 0 rotates by 1 radian and pair 1 by 10000^(-1/2) = 0.01.
    rotated = rope([1.0, 0.0, 0.0, 2.0], 1)
    for actual, expected in zip(rotated, (
            math.cos(1.0), -2.0 * math.sin(0.01),
            math.sin(1.0), 2.0 * math.cos(0.01))):
        close(actual, expected)
    if rope([1.0, 2.0, 3.0, 4.0], 0) != [1.0, 2.0, 3.0, 4.0]:
        raise AssertionError("position 0 must not rotate")
    # Mean square 12.5, eps 3.5 -> divide by exactly 4.
    for i, actual in enumerate(rms_norm(FINAL_NORM, 0, [3.0, 4.0], 3.5)):
        close(actual, (3.0, 4.0)[i] * weight(FINAL_NORM, 0, i) / 4.0)
    for actual, expected in zip(softmax([0.0, math.log(3.0)]), (0.25, 0.75)):
        close(actual, expected)
    close(silu(0.0), 0.0)
    close(silu(math.log(3.0)), 0.75 * math.log(3.0))
    row = [weight(Q, 0, i) for i in range(4)]
    actual = matvec(Q, 0, 2, [1.0, 2.0])
    close(actual[0], row[0] + 2.0 * row[1])
    close(actual[1], row[2] + 2.0 * row[3])
    # 1 + 2^-7 is a BF16 step; 1.0078 lies just below it.
    for value, dtype, expected in (
            (1.0078, "BF16", 1.0), (-1.0079, "BF16", -1.0078125),
            (1.00097, "F16", 1.0), (3e-5, "F16", 0.0),
            (1.0078, "F32", 1.0078)):
        close(store([value], dtype)[0], expected)
    # Later tokens must not change earlier logits.
    full = forward(QWEN3_BF16, 1e-5)
    prefix = replace(QWEN3_BF16, tokens=QWEN3_BF16.tokens[:3])
    if forward(prefix, 1e-5) != full[:3]:
        raise AssertionError("the causal mask leaks later tokens")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    self_test()
    if not args.check:
        sys.stdout.write(render())
        return 0
    if not matches(HEADER.read_text(encoding="utf-8"), render()):
        print("golden_data.h does not match its generator", file=sys.stderr)
        return 1
    print("golden generator checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
