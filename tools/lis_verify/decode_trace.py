"""Private, report-bound top-five evidence for the two original LIS runs."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

from .pass1_inputs import (
    CanonicalRunReport,
    canonical_json,
    canonical_json_sha256,
    strict_json_loads,
)
from .product_contract import TOP_K


Candidates = tuple[tuple[int, float], ...]
_FLAGS = (
    "structural_suppression_affected",
    "repetition_penalty_changed_selection",
    "selected_token_penalized",
)
_COUNTS = ("suppressed_token_count", "penalized_token_count")
_STEP_FIELDS = {
    "step", "phase", "selected_token_id", "raw_score_selected",
    "adjusted_score_selected", "runner_up_token_id", "runner_up_adjusted_score",
    "decision_margin", "decision_class", "topk", *_FLAGS, *_COUNTS,
}


@dataclass(frozen=True)
class DecodeTrace:
    sha256: str
    steps: tuple[Candidates, ...] = field(repr=False)

    def first_difference(self, other: DecodeTrace) -> int | None:
        # LIS prints nine significant digits, enough to distinguish FP32
        # scores. Compare the ordered (token ID, raw score) pairs exactly.
        for step, (left, right) in enumerate(zip(self.steps, other.steps, strict=True)):
            if left != right:
                return step
        return None


def _finite_score(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _candidates(step: dict, selected: int, vocab_size: int) -> Candidates:
    entries = step["topk"]
    if not isinstance(entries, list) or len(entries) != TOP_K:
        raise ValueError("decode trace has incomplete top-five evidence")
    candidates = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {
            "token_id", "raw_score", "adjusted_score", "is_selected"
        }:
            raise ValueError("malformed decode candidate")
        token = entry["token_id"]
        if (
            type(token) is not int
            or not 0 <= token < vocab_size
            or token in seen
            or entry["is_selected"] is not (token == selected)
            or not _finite_score(entry["raw_score"])
            or not _finite_score(entry["adjusted_score"])
        ):
            raise ValueError("invalid decode candidate")
        seen.add(token)
        candidates.append((token, entry["raw_score"]))

    if (
        entries[0]["token_id"] != selected
        or not _finite_score(step["raw_score_selected"])
        or step["raw_score_selected"] != entries[0]["raw_score"]
        or not _finite_score(step["adjusted_score_selected"])
        or step["adjusted_score_selected"] != entries[0]["adjusted_score"]
        or type(step["runner_up_token_id"]) is not int
        or step["runner_up_token_id"] != entries[1]["token_id"]
        or not _finite_score(step["runner_up_adjusted_score"])
        or step["runner_up_adjusted_score"] != entries[1]["adjusted_score"]
        or not _finite_score(step["decision_margin"])
    ):
        raise ValueError("inconsistent decode selection")
    return tuple(candidates)


def parse_decode_trace(
    data: bytes, report: CanonicalRunReport, vocab_size: int
) -> DecodeTrace:
    trace = strict_json_loads(data.decode("utf-8"))
    source = report.materialize()
    manifest = source["manifest"]
    # The C trace omits these run-report options. All six fingerprints and
    # the remaining manifest fields must agree, even within one artifact set.
    for key in (
        "layer_checkpoints_enabled", "layer_checkpoint_step", "perf_per_token_enabled"
    ):
        manifest["runtime"].pop(key, None)
    if (
        set(trace) != {"schema", "kind", "artifact_set_id", "manifest", "decode_trace"}
        or trace["schema"] != source["schema"]
        or trace["kind"] != "decode_trace"
        or trace["artifact_set_id"] != source["artifact_set_id"]
        or not re.fullmatch(r"aset1:[0-9a-f]{32}", trace["artifact_set_id"])
        or canonical_json(trace["manifest"]) != canonical_json(manifest)
    ):
        raise ValueError("decode trace does not belong to the run report")
    for name in ("binary", "model", "config", "input", "runtime", "backend"):
        section = manifest.get(name)
        fingerprint = section.get("fingerprint") if isinstance(section, dict) else None
        if (
            not isinstance(fingerprint, dict)
            or fingerprint.get("algorithm") != "fnv1a64"
            or not isinstance(fingerprint.get("hex"), str)
            or not re.fullmatch(r"[0-9a-f]{16}", fingerprint["hex"])
        ):
            raise ValueError("decode trace lacks a valid run fingerprint")

    body = source["report"]
    selected = body.get("selected_token_ids")
    steps = trace["decode_trace"]
    limit = manifest["runtime"]["generation_limit"]
    if (
        not isinstance(steps, list)
        or not isinstance(selected, list)
        or type(body.get("selected_token_count")) is not int
        or len(steps) != body["selected_token_count"]
        or len(steps) != len(selected)
        or not 0 < len(steps) <= limit
        or (body.get("stop_reason") == "decode_limit" and len(steps) != limit)
    ):
        raise ValueError("decode trace length disagrees with the run report")
    scores = []
    for index, (step, token) in enumerate(zip(steps, selected)):
        if (
            not isinstance(step, dict)
            or set(step) - {"stop_reason"} != _STEP_FIELDS
            or type(step["step"]) is not int
            or step["step"] != index
            or step["phase"] != ("first_decode" if index == 0 else "decode")
            or type(token) is not int
            or type(step["selected_token_id"]) is not int
            or step["selected_token_id"] != token
            or any(type(step[key]) is not bool for key in _FLAGS)
            or any(type(step[key]) is not int or step[key] < 0 for key in _COUNTS)
            or step["decision_class"] not in (
                "greedy", "structural_suppression", "repetition_penalty_shifted"
            )
            or ("stop_reason" in step and (
                index != len(steps) - 1 or step["stop_reason"] != body.get("stop_reason")
            ))
        ):
            raise ValueError("decode trace step disagrees with the run report")
        scores.append(_candidates(step, token, vocab_size))
    return DecodeTrace(canonical_json_sha256(trace), tuple(scores))
