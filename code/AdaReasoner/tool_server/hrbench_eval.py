"""HR-Bench 4K / 8K asked and scored as ThinkMorph-Pro does it (tasks hrbench_4k, hrbench_8k).

Pro evaluates HR-Bench with VLMEvalKit's HRBenchDataset (VLMEvalKit_Thinkmorph at 8d8098b2): the question is laid
out by ImageMCQDataset.build_prompt (route_prompts.vlmevalkit_mcq_prompt), the prediction is matched to an option
letter by extract_answer_from_item (utils/multiple_choice.py, with can_infer from utils/matching_util.py), a row
scores 1 when that letter is its answer, and report_acc_hrbench (utils/hrbench.py) gives the accuracy per
cycle_category, overall ("all") and per category, then the mean of each over the cycles ("Average"). The headline
is Average / all. The data are DreamMr/HR-Bench at REVISION, hr_bench_{4k,8k}.parquet: 800 rows each.

Differences from Pro:
1. Rules only. A prediction that no rule resolves scores Z (wrong); Pro sends those rows to a gpt-5.4 judge. Their
   number is reported as ``unmatched``.
2. The text matched is the model's last turn (model_response[-1]). A GENERATION_ERROR row counts as no output, as
   Pro's OOM marker does.
3. The model sees the original JPEG bytes; VLMEvalKit re-saves every image with PIL's default JPEG quality first.
"""

from __future__ import annotations

import base64
import math
import re
from collections import Counter, defaultdict

import pyarrow.parquet as pq

from .tf_eval.analysis.visual_search_event_trace import (
    aggregate_trace_by_subset,
    aggregate_trace_summaries,
    summarize_visual_search_trace,
)
from .tf_eval.utils.route_prompts import vlmevalkit_mcq_prompt

REPO_ID = "DreamMr/HR-Bench"
REVISION = "83b9013d6293b85dc507e87199ca52517536939c"
OPTION_KEYS = "ABCD"


def load(split, path=None, num_sample=None, logger=None):
    """Rows of hr_bench_<split>.parquet in index order. The parquet holds every image once per question (base64);
    it is read four rows at a time and each image is kept once, so the 8K file does not sit in memory decoded."""
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(REPO_ID, f"hr_bench_{split}.parquet", repo_type="dataset", revision=REVISION)
    columns = ["index", "question", *OPTION_KEYS, "answer", "category", "cycle_category", "image"]
    images, meta = {}, []
    for batch in pq.ParquetFile(path, buffer_size=1 << 24).iter_batches(batch_size=4, columns=columns):
        for row in batch.to_pylist():
            raw = base64.b64decode(row["image"])
            options = {k: row[k] for k in OPTION_KEYS
                       if row[k] is not None and not (isinstance(row[k], float) and math.isnan(row[k]))}
            meta.append({"idx": f"hrbench_{split}_{row['index']}", "image": images.setdefault(raw, raw),
                         "text": vlmevalkit_mcq_prompt(row["question"], options), "answer": row["answer"],
                         "options": options, "category": row["category"], "cycle_category": row["cycle_category"],
                         "index": row["index"]})
    meta.sort(key=lambda m: m["index"])
    if num_sample:
        meta = meta[:num_sample]
    if logger:
        logger.info(f"hrbench_{split}: {len(meta)} questions, {len(images)} images from {path}")
    return meta


# --- Pro's letter matching, verbatim -----------------------------------------------------------------------------

def _extract_letter_from_after_think(after_think, choice_keys):
    if not after_think:
        return None
    valid = set(choice_keys) | {'Z'}

    # 1. Lead letter at start (A., (A), [A], **A**, A )
    m = re.match(r'^[\s\*\(\[]*([A-DZ])[\s\.\)\]\*]', after_think)
    if m and m.group(1) in valid:
        return m.group(1)

    # 2. Commit phrases, case-insensitive; the letter must be an uppercase letter standing alone. Last one wins.
    commit_letter = r'\(?((?-i:[A-DZ]))(?![A-Za-z])'
    for pat in [
        r'final\s+answer\s*(?:is|:)\s*[\*\s]*' + commit_letter,
        r'\b[Aa]nswer\s*(?::|\*\*:)\s*[\*\s]*' + commit_letter,
        r'\b[Aa]nswer\s+is\s*[\*\s]*' + commit_letter,
        r'\bcorrect\s+(?:answer|choice|option)\s+is\s*[\*\s]*' + commit_letter,
        r'\b(?:I\'?ll|I\s+will|will)\s+(?:choose|select|pick|go\s+with)\s+' + commit_letter,
        r'\b(?:choose|select|pick)\s+' + commit_letter,
    ]:
        ms = re.findall(pat, after_think, re.IGNORECASE)
        ms = [x.upper() for x in ms if x.upper() in valid]
        if ms:
            return ms[-1]

    # 3. trailing "(X)" or "X." at end
    m = re.search(r'\(?([A-DZ])\)?\s*\.?\s*$', after_think.strip())
    if m and m.group(1) in valid:
        return m.group(1)

    # 4. exactly one option letter appears anywhere in after_think
    found = []
    for L in 'ABCDZ':
        if L in valid and re.search(rf'\b{L}\b', after_think):
            found.append(L)
    if len(found) == 1:
        return found[0]
    return None


def can_infer_option(answer, choices):
    # Pro's VERBOSE-only branch ("A might be a quantifier") is off in its runs and is left out.
    if 'Failed to obtain answer via API' in answer:
        return False

    reject_to_answer = [
        "Sorry, I can't help with images of people yet.",
        "I can't process this file.",
        "I'm sorry, but without the image provided",
        'Cannot determine the answer'
    ]
    for err in reject_to_answer:
        if err in answer:
            return 'Z'

    def count_choice(splits, choices, prefix='', suffix=''):
        cnt = 0
        for c in choices:
            if prefix + c + suffix in splits:
                cnt += 1
        return cnt

    answer_mod = answer
    for c in '.()[],:;!*#{}':
        answer_mod = answer_mod.replace(c, ' ')

    splits = [x.strip() for x in answer_mod.split()]
    count = count_choice(splits, choices)

    if count == 1:
        for ch in choices:
            if ch in splits and splits.index(ch) > (len(splits) - 5):
                return ch
    elif count == 0 and count_choice(splits, {'Z', ''}) == 1:
        return 'Z'
    return False


def can_infer_text(answer, choices):
    answer = answer.lower()
    if len(answer) > 2 * sum(len(str(v)) for v in choices.values()):
        return False
    for k in choices:
        choices[k] = str(choices[k]).lower()
    cands = []
    for k in choices:
        if choices[k] in answer:
            cands.append(k)
    if len(cands) == 1:
        return cands[0]
    return False


def can_infer(answer, choices):
    answer = str(answer)
    copt = can_infer_option(answer, choices)
    return copt if copt else can_infer_text(answer, choices)


def extract_option(prediction, choices):
    """extract_answer_from_item without a judge model: (letter, the rule that decided it)."""
    text = str(prediction or '')
    if text.strip().lower() in ('', 'nan') or text.lstrip().startswith('[ThinkMorphInterleaved] OOM'):
        return 'Z', 'no_output'
    extracted_ans = None
    if "<answer>" in text and "</answer>" in text:
        extracted_ans = text.split("<answer>")[1].split("</answer>")[0]
    elif "boxed" in text:
        boxed_match = re.search(r'\\boxed\{([^}]*)\}', text)
        if boxed_match:
            extracted_ans = boxed_match.group(1).strip()
    if "</think>" in text:
        # A <think> opened after the last </think> never closed: only the text before it is the answer.
        after = text.rsplit("</think>", 1)[1].split('<think>', 1)[0]
        letter = _extract_letter_from_after_think(after, choices.keys())
        if letter:
            return letter, 'after_think'
    if extracted_ans:
        m = re.match(r'^[\s\(\[\*]*([A-DZ])(?![A-Za-z])', str(extracted_ans).strip().upper())
        named = set(re.findall(r'(?<![A-Za-z])([A-D])(?![A-Za-z])', str(extracted_ans))) & set(choices)
        if m and m.group(1) in (set(choices.keys()) | {'Z'}) and len(named) <= 1:
            return m.group(1), 'answer_tag'
    if '<think>' not in text:
        letter = can_infer(text, dict(choices))  # a copy: can_infer_text lowercases its argument
        if letter:
            return letter, 'can_infer'
    return 'Z', 'unmatched'


# --- Scoring ------------------------------------------------------------------------------------------------------

def report(rows):
    """report_acc_hrbench: {cycle, type, accuracy} per cycle_category for "all" and each category, then "Average",
    the sum over cycles divided by the number of cycles."""
    by_cycle = defaultdict(list)
    for row in rows:
        by_cycle[row["cycle_category"]].append(row)
    table, sums = [], defaultdict(float)
    for cycle in sorted(by_cycle):
        group = by_cycle[cycle]
        accuracy = {"all": sum(r["score"] for r in group) / len(group)}
        for category in sorted({r["category"] for r in group}):
            hits = [r["score"] for r in group if r["category"] == category]
            accuracy[category] = sum(hits) / len(hits)
        for kind, value in accuracy.items():
            table.append({"cycle": cycle, "type": kind, "accuracy": value})
            sums[kind] += value
    return table + [{"cycle": "Average", "type": kind, "accuracy": value / len(by_cycle)}
                    for kind, value in sums.items()]


def evaluate(results, meta_data, logger=None):
    results_dict = {res["idx"]: res for res in results}
    logs = []
    for meta in meta_data:
        res = results_dict.get(meta["idx"])
        payload = res.get("results", {}) if res else {}
        if payload.get("final_answer") == "GENERATION_ERROR":
            text = ""
        else:
            text = str((payload.get("model_response") or [""])[-1])
        letter, rule = extract_option(text, meta["options"])
        logs.append({"idx": meta["idx"], "index": meta["index"], "category": meta["category"],
                     "cycle_category": meta["cycle_category"], "gold": meta["answer"],
                     "pred": payload.get("final_answer"), "normalized_pred": letter, "rule": rule,
                     "score": float(letter == meta["answer"]), "trace": summarize_visual_search_trace(payload)})
    table = report(logs) if logs else []
    average = {row["type"]: row["accuracy"] for row in table if row["cycle"] == "Average"}
    rules = Counter(log["rule"] for log in logs)
    correct = sum(log["score"] for log in logs)
    if logger:
        logger.info(f"HR-Bench Average/all {average.get('all', 0.0):.4f} ({correct:.0f}/{len(logs)} rows hit); "
                    f"unmatched (Z) {rules['unmatched']}")
    return {"overall_accuracy": average.get("all", 0.0), "correct": correct, "total": len(logs),
            "hrbench_report": table, "category_res": {k: v for k, v in average.items() if k != "all"},
            "unmatched": rules["unmatched"], "rules": dict(sorted(rules.items())),
            "trace_metrics": aggregate_trace_summaries(log["trace"] for log in logs),
            "trace_metrics_by_category": aggregate_trace_by_subset(logs, "category"),
            "compare_logs": logs,
            "meta_data": {m["idx"]: {k: v for k, v in m.items() if k != "image"} for m in meta_data},
            "results": results}
