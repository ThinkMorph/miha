#!/usr/bin/env python3
"""Summarise a pass@k V* evaluation.

    python scripts/summarize_vstar_passk.py "<run>/v*/pass8_step_<N>" [...]

Reads sample_<k>/metrics.jsonl of every finished sample and writes
pass<k>_summary.json next to them. Directories named sample_<k>.failed_* are
abandoned attempts and are ignored.

Reported per scoring:
  pass@k   share of questions answered correctly in at least one sample
  mean@k   accuracy averaged over the k samples

Two scorings side by side:
  official  the task's own score (extract_option_letter on the final output)
  strict    official, and the final output states its option explicitly:
            <answer>X</answer>, a bare option letter, or "answer is (X)".
            This drops the known false positives where unfinished reasoning
            contains exactly one standalone capital A-D, usually the article
            in "A good bounding box ...".
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
# A-K: TreeBench offers up to 11 options (V* and HR-Bench: A-D).
BARE_OPTION = re.compile(r"^\(?([A-K])\)?[.)]?$")
STATED_OPTION = re.compile(r"\banswer is\s*\(([A-K])\)", re.IGNORECASE)
SAMPLE_DIR = re.compile(r"^sample_(\d+)$")


def stated_option(prediction) -> str | None:
    text = str(prediction or "").strip()
    tag = ANSWER_TAG.search(text)
    if tag:
        match = BARE_OPTION.match(tag.group(1).strip())
        return match.group(1).upper() if match else None
    match = BARE_OPTION.match(text)
    if match:
        return match.group(1).upper()
    match = STATED_OPTION.search(text)
    return match.group(1).upper() if match else None


def load_sample(sample_dir: Path) -> dict[str, dict]:
    # The first record ends at the first "\n"; splitlines() would also cut at a
    # U+2028 inside a sampled prediction.
    metrics = json.loads((sample_dir / "metrics.jsonl").read_text(encoding="utf-8").split("\n")[0])
    rows = {}
    for log in metrics["compare_logs"]:
        official = float(log["score"]) > 0
        strict = official and stated_option(log["pred"]) == str(log["gold"]).strip().upper()
        rows[log["idx"]] = {
            "category": log["category"],
            "official": official,
            "strict": strict,
        }
    return rows


def rate(numerator: float, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def summarise(pass_dir: Path, expected_k: int | None) -> dict:
    samples = {}
    for child in sorted(pass_dir.iterdir()):
        match = SAMPLE_DIR.match(child.name)
        if match and (child / "summary.json").is_file():
            samples[int(match.group(1))] = load_sample(child)
    if not samples:
        raise SystemExit(f"No finished samples under {pass_dir}")
    question_ids = sorted(next(iter(samples.values())))
    for index, rows in samples.items():
        if sorted(rows) != question_ids:
            raise SystemExit(f"sample_{index} covers different questions")
    k = len(samples)
    if expected_k is not None and k != expected_k:
        raise SystemExit(
            f"{pass_dir}: {k} finished samples, expected {expected_k}; "
            "use --allow-partial to summarise anyway"
        )

    first = next(iter(samples.values()))
    categories = sorted({first[q]["category"] for q in question_ids})
    result = {
        "pass_dir": str(pass_dir),
        "k": k,
        "samples": sorted(samples),
        "questions": len(question_ids),
    }
    for scoring in ("official", "strict"):
        per_sample = {
            f"sample_{index}": rate(sum(rows[q][scoring] for q in question_ids), len(question_ids))
            for index, rows in sorted(samples.items())
        }
        block = {
            f"pass@{k}": rate(
                sum(any(rows[q][scoring] for rows in samples.values()) for q in question_ids),
                len(question_ids),
            ),
            f"mean@{k}": rate(sum(per_sample.values()), len(per_sample)),
            "per_sample_accuracy": per_sample,
            "by_category": {},
        }
        for category in categories:
            ids = [q for q in question_ids if first[q]["category"] == category]
            block["by_category"][category] = {
                "questions": len(ids),
                f"pass@{k}": rate(
                    sum(any(rows[q][scoring] for rows in samples.values()) for q in ids), len(ids)
                ),
                f"mean@{k}": rate(
                    sum(sum(rows[q][scoring] for q in ids) for rows in samples.values()),
                    len(ids) * k,
                ),
            }
        result[scoring] = block
    result["per_question_correct_samples"] = {
        q: {
            "official": sum(rows[q]["official"] for rows in samples.values()),
            "strict": sum(rows[q]["strict"] for rows in samples.values()),
        }
        for q in question_ids
    }
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pass_dirs", nargs="+", type=Path)
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Summarise whatever samples have finished instead of requiring k.",
    )
    args = parser.parse_args(argv)
    for pass_dir in args.pass_dirs:
        expected = None
        config = pass_dir / "passk_config.json"
        if not args.allow_partial and config.is_file():
            expected = int(json.loads(config.read_text())["k"])
        result = summarise(pass_dir, expected)
        k = result["k"]
        (pass_dir / f"pass{k}_summary.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
        print(f"{pass_dir}: k={k} questions={result['questions']}")
        for scoring in ("official", "strict"):
            block = result[scoring]
            print(
                f"  {scoring:8s} pass@{k} {block[f'pass@{k}']*100:6.2f}%   "
                f"mean@{k} {block[f'mean@{k}']*100:6.2f}%"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
