"""Ordered route and deterministic answer analysis for Visual Search.

This module is shared by V*Bench and HR-Bench.  It deliberately does not
depend on the VSP task, whose navigation/verification semantics are separate.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping


ROUTE_LABELS = (
    "Direct",
    "Tool-only",
    "Gen-only",
    "Tool->Gen",
    "Gen->Tool",
    "Multi-switch",
)
OPTION_LETTERS = ("A", "B", "C", "D")


def stable_image_seed(sample_id, image_index, base_seed=42):
    """Return a process- and shard-independent seed for one reasoning image."""
    material = f"{int(base_seed)}:{sample_id}:{int(image_index)}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big") % (2**31)


def _compressed_modes(modes: Iterable[str]) -> list[str]:
    compressed = []
    for mode in modes:
        if mode not in {"T", "G"}:
            continue
        if not compressed or compressed[-1] != mode:
            compressed.append(mode)
    return compressed


def classify_mode_sequence(modes: Iterable[str]) -> str:
    """Map an ordered Tool/Generation sequence to the six route classes."""
    sequence = _compressed_modes(modes)
    if not sequence:
        return "Direct"
    if sequence == ["T"]:
        return "Tool-only"
    if sequence == ["G"]:
        return "Gen-only"
    if sequence == ["T", "G"]:
        return "Tool->Gen"
    if sequence == ["G", "T"]:
        return "Gen->Tool"
    return "Multi-switch"


def route_family(route: str) -> str:
    if route == "Direct":
        return "Direct"
    if route == "Tool-only":
        return "Tool"
    if route == "Gen-only":
        return "Gen"
    return "Hybrid"


def _legacy_attempted_modes(payload: Mapping[str, Any]) -> list[str]:
    """Best-effort ordered reconstruction for checkpoints without event_trace."""
    modes = []
    for response in payload.get("model_response", []) or []:
        response = str(response or "")
        markers = []
        markers.extend((match.start(), "T") for match in re.finditer(r"<tool_call>", response))
        markers.extend((match.start(), "G") for match in re.finditer(r"<image_start>", response))
        modes.extend(mode for _, mode in sorted(markers))
    if modes:
        return modes

    if any(config for config in payload.get("tool_cfg", []) or []):
        modes.append("T")
    if payload.get("generated_image_keys"):
        modes.append("G")
    return modes


def summarize_visual_search_trace(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize ordered route behavior and execution outcomes for one sample."""
    events = list(payload.get("event_trace", []) or [])
    if events:
        attempted_modes = [
            "T" if event.get("type") == "tool_attempt" else "G"
            for event in events
            if event.get("type") in {"tool_attempt", "generation_attempt"}
        ]
        completed_modes = [
            "T" if event.get("type") == "tool_result" else "G"
            for event in events
            if event.get("type") in {"tool_result", "generation_result"}
            and event.get("status") == "success"
        ]
    else:
        attempted_modes = _legacy_attempted_modes(payload)
        completed_modes = []
        if any(config for config in payload.get("tool_cfg", []) or []):
            completed_modes.append("T")
        if payload.get("generated_image_keys"):
            completed_modes.append("G")

    attempted_route = classify_mode_sequence(attempted_modes)
    completed_route = classify_mode_sequence(completed_modes)
    tool_attempts = [event for event in events if event.get("type") == "tool_attempt"]
    tool_results = [event for event in events if event.get("type") == "tool_result"]
    generation_attempts = [
        event for event in events if event.get("type") == "generation_attempt"
    ]
    generation_results = [
        event for event in events if event.get("type") == "generation_result"
    ]

    return {
        "route_attempted": attempted_route,
        "route_completed": completed_route,
        "route_family": route_family(attempted_route),
        "attempted_mode_sequence": attempted_modes,
        "completed_mode_sequence": completed_modes,
        "mode_switches": max(len(_compressed_modes(attempted_modes)) - 1, 0),
        "tool_attempts": len(tool_attempts),
        "tool_parse_successes": sum(bool(event.get("parse_success")) for event in tool_attempts),
        "tool_schema_valid": sum(bool(event.get("schema_valid")) for event in tool_attempts),
        "tool_execution_successes": sum(event.get("status") == "success" for event in tool_results),
        "tool_execution_failures": sum(event.get("status") != "success" for event in tool_results),
        "generation_attempts": len(generation_attempts),
        "generation_successes": sum(event.get("status") == "success" for event in generation_results),
        "generation_failures": sum(event.get("status") != "success" for event in generation_results),
        "tool_names": [
            event.get("tool") for event in tool_attempts if event.get("tool")
        ],
        "image_seeds": [
            event.get("seed") for event in generation_attempts if event.get("seed") is not None
        ],
        "event_trace": events,
    }


def aggregate_trace_summaries(summaries: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    summaries = list(summaries)
    attempted = Counter(summary["route_attempted"] for summary in summaries)
    completed = Counter(summary["route_completed"] for summary in summaries)
    tool_names = Counter(
        tool
        for summary in summaries
        for tool in summary.get("tool_names", [])
    )
    totals = Counter()
    count_fields = (
        "mode_switches",
        "tool_attempts",
        "tool_parse_successes",
        "tool_schema_valid",
        "tool_execution_successes",
        "tool_execution_failures",
        "generation_attempts",
        "generation_successes",
        "generation_failures",
    )
    for summary in summaries:
        for field in count_fields:
            totals[field] += int(summary.get(field, 0))

    sample_count = len(summaries)
    samples_using_tool = sum(summary.get("tool_attempts", 0) > 0 for summary in summaries)
    samples_using_generation = sum(
        summary.get("generation_attempts", 0) > 0 for summary in summaries
    )
    samples_with_multiple_images = sum(
        summary.get("generation_successes", 0) > 1 for summary in summaries
    )
    samples_with_switch = sum(summary.get("mode_switches", 0) > 0 for summary in summaries)
    tool_attempt_count = totals["tool_attempts"]
    tool_result_count = (
        totals["tool_execution_successes"] + totals["tool_execution_failures"]
    )
    generation_result_count = (
        totals["generation_successes"] + totals["generation_failures"]
    )
    return {
        "samples": sample_count,
        "route_attempted": {
            route: {
                "count": attempted[route],
                "percentage": attempted[route] / sample_count if sample_count else 0.0,
            }
            for route in ROUTE_LABELS
        },
        "route_completed": {
            route: {
                "count": completed[route],
                "percentage": completed[route] / sample_count if sample_count else 0.0,
            }
            for route in ROUTE_LABELS
        },
        "tool_names": dict(sorted(tool_names.items())),
        "rates": {
            "tool_selection": (
                samples_using_tool / sample_count if sample_count else 0.0
            ),
            "tool_parse_success": (
                totals["tool_parse_successes"] / tool_attempt_count
                if tool_attempt_count
                else 0.0
            ),
            "tool_schema_valid": (
                totals["tool_schema_valid"] / tool_attempt_count
                if tool_attempt_count
                else 0.0
            ),
            "tool_execution_success": (
                totals["tool_execution_successes"] / tool_result_count
                if tool_result_count
                else 0.0
            ),
            "tool_execution_error": (
                totals["tool_execution_failures"] / tool_result_count
                if tool_result_count
                else 0.0
            ),
            "generation_trigger": (
                samples_using_generation / sample_count if sample_count else 0.0
            ),
            "generation_failure": (
                totals["generation_failures"] / generation_result_count
                if generation_result_count
                else 0.0
            ),
            "multiple_generated_images": (
                samples_with_multiple_images / sample_count if sample_count else 0.0
            ),
            "mode_switch": (
                samples_with_switch / sample_count if sample_count else 0.0
            ),
        },
        "averages": {
            "tool_calls_per_sample": (
                tool_attempt_count / sample_count if sample_count else 0.0
            ),
            "generated_images_per_sample": (
                totals["generation_successes"] / sample_count
                if sample_count
                else 0.0
            ),
        },
        **dict(totals),
    }


def aggregate_trace_by_subset(
    rows: Iterable[Mapping[str, Any]], subset_field: str
) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[str(row.get(subset_field, "unknown"))].append(row["trace"])
    return {
        subset: aggregate_trace_summaries(summaries)
        for subset, summaries in sorted(grouped.items())
    }


def extract_option_letter(
    prediction: Any, options: Mapping[str, Any] | None = None
) -> str:
    """Map a free-form answer to A-D without any network or model judge."""
    if prediction is None:
        return "Z"
    text = str(prediction).strip()
    if not text:
        return "Z"

    for tag in ("answer", "response"):
        match = re.search(
            rf"<{tag}>\s*(.*?)\s*</{tag}>", text, flags=re.IGNORECASE | re.DOTALL
        )
        if match:
            text = match.group(1).strip()
            break

    normalized = text.strip().strip('"\'`').upper()
    if normalized in OPTION_LETTERS:
        return normalized

    patterns = (
        r"\b(?:OPTION|ANSWER)\s*(?:IS|:|=)?\s*([A-D])(?:\s*[.)、:]|\s*$)",
        r"\b(?:I\s+(?:CHOOSE|PICK))\s*([A-D])(?:\s*[.)、:]|\s*$)",
        r"^\s*([A-D])\s*[.、)）:]",
    )
    candidates = []
    for pattern in patterns:
        candidates.extend(re.findall(pattern, text, flags=re.IGNORECASE))
    unique = {candidate.upper() for candidate in candidates}
    if len(unique) == 1:
        return unique.pop()

    # Preserve case here so ordinary articles such as "a red cart" are not
    # misread as option A. Exact one-letter answers were normalized above.
    standalone = set(re.findall(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", text))
    if len(standalone) == 1:
        return standalone.pop()

    if options:
        lowered = " ".join(text.casefold().split())
        text_matches = []
        for letter in OPTION_LETTERS:
            option = options.get(letter)
            if option is None:
                continue
            option_text = " ".join(str(option).casefold().split())
            if option_text and option_text in lowered:
                text_matches.append(letter)
        if len(text_matches) == 1:
            return text_matches[0]
    return "Z"
