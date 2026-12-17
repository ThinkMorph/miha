"""ChartQA test (2500: 1250 human, 1250 augmented), scored for the chart_1006 protocol.

ADAEVAL_CHARTQA_DATASET may name a local copy of HuggingFaceM4/ChartQA (the test Parquet, or a directory holding
test-00000-of-00001.parquet or data/test-00000-of-00001.parquet), so offline nodes read the same rows; otherwise the
Hub dataset is loaded. The question is the bare ChartQA query, as in the chart_sft_1006 training rows.

Scores, all with ChartQA's relaxed accuracy (numbers within 5% of the gold value, otherwise a case-insensitive exact
match; the Qwen-VL / VLMEvalKit relaxed_correctness):
  strict   the final response holds exactly one closed <answer>...</answer> and its body is correct
           (strict_overall_accuracy, strict_category_accuracy);
  official the extracted final answer (the <answer> body, or the whole response without one) is correct
           (overall_accuracy, category_accuracy).
Exact_Match_Acc, Relaxed_Acc and Anywhere_Acc are AdaEval's earlier metrics, kept unchanged.
"""

from ...utils.task_utils import *
from ...utils.utils import *
from ...utils.log_utils import get_logger
import os
import re
import string
import sys
from collections import defaultdict
from pathlib import Path
from datasets import load_dataset

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

logger = get_logger(__name__)
task_config = get_task_config_from_current_dir(__file__)

ANSWER_SPAN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def load_chartqa_test(dataset_path):
    path = Path(dataset_path)
    if path.is_file():
        return load_dataset("parquet", data_files={"test": str(path)}, split="test")
    if path.is_dir():
        for candidate in (path / "test-00000-of-00001.parquet", path / "data" / "test-00000-of-00001.parquet"):
            if candidate.is_file():
                return load_dataset("parquet", data_files={"test": str(candidate)}, split="test")
        raise FileNotFoundError(f"ChartQA test Parquet not found under {path}")
    return load_dataset(dataset_path, split="test")


def load_data_function():
    dataset_path = os.environ.get("ADAEVAL_CHARTQA_DATASET", task_config["dataset_path"])
    num_sample = task_config.get("num_sample", None)
    testset = load_chartqa_test(dataset_path)
    if num_sample:
        testset = testset.select(range(min(num_sample, len(testset))))
    meta_data = []
    for idx, item in enumerate(testset):
        meta_data.append({
            "idx": f"chartqa_{idx}",
            "image": item["image"],
            "text": item["query"],
            "answer": item["label"][0],  # every label is a one-element list
            # 0 human-written, 1 machine-generated (augmented)
            "category": "human" if item["human_or_machine"] == 0 else "augmented",
        })
    logger.info(f"ChartQA test: {len(meta_data)} questions from {dataset_path}")
    return meta_data


def relaxed_correctness(prediction, target, max_relative_change: float = 0.05) -> bool:
    """ChartQA relaxed accuracy (Qwen-VL eval_mm/evaluate_vqa.py, as in VLMEvalKit): a number is correct within 5%
    of a non-zero numeric target (a trailing % divides by 100), anything else needs a case-insensitive exact match."""
    def _to_float(text):
        try:
            return float(text.rstrip("%")) / 100.0 if text.endswith("%") else float(text)
        except ValueError:
            return None

    prediction, target = str(prediction).strip(), str(target).strip()
    prediction_float, target_float = _to_float(prediction), _to_float(target)
    if prediction_float is not None and target_float:
        return abs(prediction_float - target_float) / abs(target_float) <= max_relative_change
    return prediction.lower() == target.lower()


def strict_answer_body(result):
    """Return (body, None) for the final <answer> body, or (None, reason)."""
    responses = (result or {}).get("model_response") or []
    final = responses[-1] if responses else ""
    if not isinstance(final, str) or not final:
        return None, "No final response"
    bodies = ANSWER_SPAN.findall(final)
    if len(bodies) != 1 or final.count("<answer>") != 1 or final.count("</answer>") != 1:
        return None, "Final response needs exactly one closed <answer>...</answer>"
    return bodies[0].strip(), None


def evaluate_function(results, meta_data):
    results_dict = {res["idx"]: res for res in results}
    meta_dict = {meta["idx"]: meta for meta in meta_data}
    exact_match_scores, relaxed_accuracy_scores, anywhere_accuracy_scores = [], [], []
    compare_logs = []
    totals = defaultdict(lambda: {"correct": 0, "strict_correct": 0, "total": 0})

    for idx, meta in meta_dict.items():
        result = results_dict[idx]["results"] if idx in results_dict else {}
        pred = result.get("final_answer") if result else None
        gold = meta["answer"]
        if pred is None:
            em_score = ra_score = aa_score = 0.0
        else:
            em_score = exact_match([gold], [pred])["exact_match"]
            ra_score = relaxed_accuracy([gold], [pred])["relaxed_accuracy"]
            aa_score = anywhere_accuracy([gold], [pred])["anywhere_accuracy"]
        exact_match_scores.append(em_score)
        relaxed_accuracy_scores.append(ra_score)
        anywhere_accuracy_scores.append(aa_score)

        score = int(pred is not None and pred != "GENERATION_ERROR" and relaxed_correctness(pred, gold))
        body, reason = strict_answer_body(result)
        strict_score = int(body is not None and relaxed_correctness(body, gold))
        for key in ("overall", meta["category"]):
            totals[key]["correct"] += score
            totals[key]["strict_correct"] += strict_score
            totals[key]["total"] += 1

        compare_logs.append({
            "idx": idx,
            "category": meta["category"],
            "gold": gold,
            "pred": pred,
            "score": score,
            "strict_extracted": body,
            "strict_score": strict_score,
            "strict_message": reason or ("Correct" if strict_score else "Incorrect"),
            "exact_match": em_score,
            "relaxed_accuracy": ra_score,
            "anywhere_accuracy": aa_score,
            "question": meta["text"],
        })

    n = len(exact_match_scores)
    overall = totals["overall"]
    accuracy = overall["correct"] / overall["total"] if overall["total"] else 0.0
    strict_accuracy = overall["strict_correct"] / overall["total"] if overall["total"] else 0.0
    categories = sorted(k for k in totals if k != "overall")
    logger.info(f"ChartQA strict accuracy {strict_accuracy:.4f} ({overall['strict_correct']}/{overall['total']}), "
                f"official {accuracy:.4f}")
    return {
        "accuracy": accuracy,
        "overall_accuracy": accuracy,
        "strict_overall_accuracy": strict_accuracy,
        "category_accuracy": {k: totals[k]["correct"] / totals[k]["total"] for k in categories},
        "strict_category_accuracy": {k: totals[k]["strict_correct"] / totals[k]["total"] for k in categories},
        "total_correct": overall["correct"],
        "strict_total_correct": overall["strict_correct"],
        "total_samples": overall["total"],
        "Exact_Match_Acc": sum(exact_match_scores) / n if n else 0,
        "Relaxed_Acc": sum(relaxed_accuracy_scores) / n if n else 0,
        "Anywhere_Acc": sum(anywhere_accuracy_scores) / n if n else 0,
        "compare_logs": compare_logs,
        "results": results,
        "meta_data": meta_data,
    }

# 从utils.py移植的代码
def _normalize_string(s):
    if (s.startswith('"') and s.endswith('"')) or (
        s.startswith("'") and s.endswith("'")
    ):
        return s[1:-1]
    return s


def _remove_end_punctuation(unnormalized_string: str) -> str:
    while (
        unnormalized_string
        and (
            unnormalized_string[-1] in string.punctuation
            or unnormalized_string[-1].isspace()
        )
        and unnormalized_string[-1] != "%"
    ):
        unnormalized_string = unnormalized_string[:-1]
    return unnormalized_string


class RelaxedCorrectness:
    """Relaxed correctness metrics.

    The correctness tolerates certain error ratio defined by max_relative_change.
    See https://arxiv.org/pdf/2203.10244.pdf, end of section 5.1:
    "Following Methani et al. (2020), we use a relaxed accuracy measure for the
    numeric answers to allow a minor inaccuracy that may result from the automatic
    data extraction process. We consider an answer to be correct if it is within
    5% of the gold answer. For non-numeric answers, we still need an exact match
    to consider an answer to be correct."
    """

    def _relaxed_correctness(
        self, prediction: str, targets: list[str], max_relative_change: float = 0.05
    ) -> float:
        def _to_float(text: str) -> tuple[float | None, bool]:
            text = text.strip()
            is_percent = text.endswith("%")
            try:
                value = float(text.rstrip("%"))
                return value, is_percent
            except ValueError:
                return None, False

        def _is_letter(text: str) -> bool:
            return text.isalpha() and len(text) == 1

        def _preprocess_text(text: str) -> str:
            if not any(char.isdigit() for char in text):
                return _normalize_string(text)
            else:
                return _remove_end_punctuation(text).replace(",", "").replace("$", "")

        def calculate_relative_change(prediction: float, target: float) -> float:
            return abs(prediction - target) / max(abs(target), 1e-10)

        def _compare_numeric_values(
            prediction: float, target: float, max_relative_change: float
        ) -> float:
            relative_change = calculate_relative_change(prediction, target)
            return 1.0 if relative_change <= max_relative_change else 0.0

        def _compare_text_values(prediction: str, target: str) -> float:
            while prediction and prediction[-1] in string.punctuation:
                prediction = prediction[:-1]
            return 1.0 if prediction.lower() == target.lower() else 0.0

        def _to_decimal(value: float, is_percent: bool) -> float:
            return value / 100 if is_percent else value

        def _compare_numeric_with_percent(
            prediction: float,
            prediction_is_percent: bool,
            target: float,
            target_is_percent: bool,
            max_relative_change: float,
        ) -> float:
            # Compare as-is
            value = _compare_numeric_values(prediction, target, max_relative_change)

            # If not equal and one is percent, try other comparisons
            if value != 1.0 and (prediction_is_percent or target_is_percent):
                value = max(
                    value,
                    _compare_numeric_values(
                        _to_decimal(prediction, prediction_is_percent),
                        target,
                        max_relative_change,
                    ),
                    _compare_numeric_values(
                        prediction,
                        _to_decimal(target, target_is_percent),
                        max_relative_change,
                    ),
                )
            return value

        prediction = _preprocess_text(prediction)
        prediction_float, prediction_is_percent = _to_float(prediction)

        value_list = []
        for target in targets:
            target = _preprocess_text(target)
            target_float, target_is_percent = _to_float(target)

            if prediction_float is not None and target_float is not None:
                # Compare as numeric values
                value = _compare_numeric_with_percent(
                    prediction_float,
                    prediction_is_percent,
                    target_float,
                    target_is_percent,
                    max_relative_change,
                )
            elif _is_letter(target) and len(prediction) > 0:
                # Compare as multiple choice options: take first letter from prediction
                value = 1.0 if prediction[0].lower() == target.lower() else 0.0
            else:
                # Compare as text values
                value = _compare_text_values(prediction, target)

            value_list.append(value)

        return max(value_list)

    def score(self, model_answer: str, reference_answer: str | list[str]) -> float:
        reference_answer = (
            reference_answer
            if isinstance(reference_answer, list)
            else [reference_answer]
        )
        return self._relaxed_correctness(model_answer, reference_answer)


class ExplicitPromptRelaxedCorrectness(RelaxedCorrectness):
    """Relaxed correctness for explicit prompt."""

    @property
    def name(self) -> str:
        return "explicit_prompt_relaxed_correctness"

    def _get_final_answer(self, generation: str) -> str:
        def _find_last_occurrence(pattern: str, string: str):
            return string.rfind(pattern)

        # Strip extraneous markdown around the answer:
        generation = re.sub(r"([aA]nswer)\**:\**", "\\1:", generation)

        final_answer_index = _find_last_occurrence("answer:", generation.lower())

        if final_answer_index != -1:
            # Find the start of the answer (after "final answer:")
            start_index = final_answer_index + len("answer:")

            # Split the remaining text into lines
            lines = generation[start_index:].split("\n")

            # Find the first non-empty line
            final_answer = next((line.strip() for line in lines if line.strip()), "")

            # Remove any markdown formatting
            final_answer = re.sub(r"[*_\[\]\(\)]", "", final_answer)

            return final_answer
        else:
            return ""

    def score(self, model_answer: str, reference_answer: str | list[str]) -> float:
        parsed_model_answer = self._get_final_answer(model_answer)
        if not parsed_model_answer:
            # Parsing failed.
            return 0.0
        return super().score(parsed_model_answer, reference_answer)


class AnywhereInAnswerRelaxedCorrectness(ExplicitPromptRelaxedCorrectness):
    """Falls back to handle cases where reference answer appears anywhere in generation.

    NOTE: This is an overly generous metric and is likely to falsely inflate scores.
    """

    @property
    def name(self) -> str:
        return "anywhere_in_answer_relaxed_correctness"

    def score(self, model_answer: str, reference_answer: str | list[str]) -> float:
        reference_answer = (
            reference_answer
            if isinstance(reference_answer, list)
            else [reference_answer]
        )
        parsed_model_answer = self._get_final_answer(model_answer)
        if parsed_model_answer:
            return self._relaxed_correctness(parsed_model_answer, reference_answer)

        # Fallback: check if reference answer appears anywhere in the model answer.
        for ref in reference_answer:
            try:
                # Try to parse as a float
                number = float(ref)

                # Revert to int if it is actually an int.
                if int(number) == number:
                    number = int(number)
                # Check if the number is in the model answer with commas (e.g. 1,000)
                if format(number, ",") in model_answer:
                    return 1.0
                # Check if the number is in the model answer without commas (e.g. 1000)
                elif str(number) in model_answer:
                    return 1.0
                elif str(number) + "%" in model_answer:
                    return 1.0
            except ValueError:
                # Reference answer was a text string. We search for typical patterns
                # in the model answer. Note that directly searching for the reference
                # is not a good idea for letter-option choice questions, hence we look
                # for common patterns. This is still heuristic, and might have false
                # positives as well as false negatives.
                candidates = []
                for ref in reference_answer:
                    candidates.extend(
                        [
                            f"is {ref}",
                            f"was {ref}",
                            f" {ref}.",
                            f"are {ref}",
                            f"\n\n{ref}",
                        ]
                    )
                if any([c.lower() in model_answer.lower() for c in candidates]):
                    return 1.0

        return 0


def exact_match(references, predictions):
    pred = predictions[0]
    ref = references[0]

    match = re.search(r"(?:Final Answer|FINAL ANSWER): (.+)$", pred, re.IGNORECASE)
    if match:
        extracted_pred = match.group(1).strip()
        if extracted_pred.lower().removesuffix(".") == ref.strip().lower():
            return {"exact_match": 1.0}
        else:
            return {"exact_match": 0.0}
    else:
        return {"exact_match": 0.0}


def relaxed_accuracy(references, predictions):
    pred = predictions[0]
    ref = references[0]
    score = ExplicitPromptRelaxedCorrectness().score(pred, ref)
    if score:
        if score == 1.0:
            return {"relaxed_accuracy": 1.0}
    return {"relaxed_accuracy": 0.0}


def anywhere_accuracy(references, predictions):
    pred = predictions[0]
    ref = references[0]
    score = AnywhereInAnswerRelaxedCorrectness().score(pred, ref)
    if score:
        if score == 1.0:
            return {"anywhere_accuracy": 1.0}
    return {"anywhere_accuracy": 0.0}