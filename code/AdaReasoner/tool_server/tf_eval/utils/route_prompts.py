"""Harness-to-model text that must not prescribe a route.

AdaEval now scores checkpoints trained on four supervision formats (Direct,
text CoT, Tool, internal image generation) behind one shared system prompt.
Every string the harness sends back to the model therefore has to state the
answer *format* without prescribing *how* the answer is reached, and a direct
answer has to read as a complete action rather than an unfinished turn.

Three surfaces used to violate that:

1. the benchmark question suffix ("...from the given choices directly"), which
   told the model to skip reasoning and tools on every sample;
2. the continuation nudge, which named a tool call as the salient way to keep
   going after a response the harness did not recognise as terminal;
3. the forced final-answer turn, which required a <think> block that the 09-17
   Direct mode explicitly forbids.

``ADAEVAL_LEGACY_ROUTE_PROMPTS=1`` restores the pre-change wording of all three
so archived evaluations stay reproducible.  The restored text is the 2026-09-16
wording that HEAD carried before this module existed, not the older 2026-09-05
nudge ("Please continue with your response or call a tool.") used by the
0914/0915 runs; that one is only reachable through git history.

``ADAEVAL_CONTINUATION_PROMPT`` keeps its existing meaning and still wins over
both the new default and the legacy flag.
"""

import logging
import os


# Deliberately stdlib-only, with no intra-package import: the CPU protocol
# regressions in code/scripts/tests load this file by path to avoid importing
# Torch, and any relative import here would break that.
logger = logging.getLogger(__name__)

LEGACY_ENV_FLAG = "ADAEVAL_LEGACY_ROUTE_PROMPTS"
CONTINUATION_ENV_OVERRIDE = "ADAEVAL_CONTINUATION_PROMPT"


def legacy_route_prompts() -> bool:
    """Whether to restore the route-biased wording this module replaced."""
    return os.environ.get(LEGACY_ENV_FLAG, "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


# --- 1. Benchmark question suffix -----------------------------------------
#
# The option-letter contract itself has to stay: V*'s scorer calls
# extract_option_letter without an ``options`` mapping, so an answer phrased as
# the option text ("leather") instead of its letter scores as "Z".  Only the
# route-prescribing word "directly" is dropped.

LEGACY_OPTION_LETTER_INSTRUCTION = (
    "Answer with the option's letter from the given choices directly."
)
OPTION_LETTER_INSTRUCTION = (
    "Answer with the option's letter from the given choices."
)

LEGACY_HRBENCH_OPTION_LETTER_INSTRUCTION = "Answer the option letter directly."
HRBENCH_OPTION_LETTER_INSTRUCTION = "Answer with the option letter."


def option_letter_instruction() -> str:
    """Shared V* / BLINK answer-format line, kept verbatim across both."""
    if legacy_route_prompts():
        return LEGACY_OPTION_LETTER_INSTRUCTION
    return OPTION_LETTER_INSTRUCTION


def hrbench_option_letter_instruction() -> str:
    """HRBench keeps its own shorter phrasing, minus the route bias."""
    if legacy_route_prompts():
        return LEGACY_HRBENCH_OPTION_LETTER_INSTRUCTION
    return HRBENCH_OPTION_LETTER_INSTRUCTION


def replace_dataset_answer_instruction(text: str) -> str:
    """Swap a dataset-supplied answer instruction for the neutral one.

    V*'s upstream ``text`` field ships the instruction inside the question, so
    the substitution happens at load time rather than in the prompt builder.
    A question that ends with neither known variant means the upstream dataset
    was reworded: that is logged rather than papered over, because appending
    blindly would leave the question carrying two answer instructions.
    """
    replacement = option_letter_instruction()
    stripped = text.rstrip()
    for known in (LEGACY_OPTION_LETTER_INSTRUCTION, OPTION_LETTER_INSTRUCTION):
        if stripped.endswith(known):
            head = stripped[: -len(known)].rstrip()
            return f"{head}\n{replacement}" if head else replacement
    logger.warning(
        "Question does not end with a known answer instruction; appending the "
        "route-neutral one. Check whether the upstream dataset changed: %r",
        stripped[-120:],
    )
    return f"{stripped}\n{replacement}"


# --- 2. Continuation nudge -------------------------------------------------

LEGACY_CONTINUATION_PROMPT = (
    "Please continue by choosing one route: give the final answer with "
    "<answer>...</answer>, call a tool with <tool_call>...</tool_call>, or use "
    "internal reasoning-image generation "
    "with <image_start>."
)
LEGACY_TOOL_ONLY_CONTINUATION_PROMPT = (
    "Please continue by choosing one available route: give the final answer "
    "with <answer>...</answer> or call a tool with <tool_call>...</tool_call>."
)

_CONTINUATION_LEAD = (
    "Your previous segment ended without a complete action. Emit exactly one "
    "of the following now"
)
CONTINUATION_PROMPT = (
    f"{_CONTINUATION_LEAD}: the final answer as <answer>...</answer>, a tool "
    "call as <tool_call>...</tool_call>, or <image_start> to generate an "
    "internal reasoning image. Answering is a complete action; take it as soon "
    "as the evidence already available is sufficient."
)
TOOL_ONLY_CONTINUATION_PROMPT = (
    f"{_CONTINUATION_LEAD}: the final answer as <answer>...</answer>, or a "
    "tool call as <tool_call>...</tool_call>. Answering is a complete action; "
    "take it as soon as the evidence already available is sufficient."
)


def continuation_prompt(enable_image_generation: bool) -> str:
    """Nudge used when a response carried neither a tool call nor an answer."""
    override = os.environ.get(CONTINUATION_ENV_OVERRIDE)
    if override is not None:
        return override
    if legacy_route_prompts():
        return (
            LEGACY_CONTINUATION_PROMPT
            if enable_image_generation
            else LEGACY_TOOL_ONLY_CONTINUATION_PROMPT
        )
    return (
        CONTINUATION_PROMPT
        if enable_image_generation
        else TOOL_ONLY_CONTINUATION_PROMPT
    )


# --- 3. Unparsed tool call -------------------------------------------------
#
# A malformed tool call is not a visual observation, so this reply must stop
# the model from narrating an imagined crop. It also used to describe only one
# way forward -- retry the tool -- which leaves a model that already has enough
# evidence no stated way to simply answer.

LEGACY_TOOL_CALL_NOT_EXECUTED_MESSAGE = (
    "No tool result was produced and no new image was added. "
    "Do not describe an imagined crop or observation. "
    "Use only the existing images listed below. If another "
    "tool is needed, emit exactly one complete JSON call "
    "inside <tool_call>...</tool_call>, including </tool_call>."
)
TOOL_CALL_NOT_EXECUTED_MESSAGE = (
    "No tool result was produced and no new image was added. "
    "Do not describe an imagined crop or observation. "
    "Use only the existing images listed below. If the evidence already "
    "available is sufficient, answer now with <answer>...</answer>. If another "
    "tool is needed, emit exactly one complete JSON call "
    "inside <tool_call>...</tool_call>, including </tool_call>."
)


def tool_call_not_executed_message() -> str:
    """Reply for a <tool_call> the runtime could not parse or execute."""
    if legacy_route_prompts():
        return LEGACY_TOOL_CALL_NOT_EXECUTED_MESSAGE
    return TOOL_CALL_NOT_EXECUTED_MESSAGE


# --- 4. Forced final-answer turn -------------------------------------------

_FINAL_ANSWER_LEAD = (
    "This is the final answer turn. Do not call any tool and do not request "
    "another image. Use the visual evidence already available."
)


def final_answer_only_prompt(final_form: str) -> str:
    """Instruction for the turn where further exploration is cut off.

    ``final_form`` is the protocol's own answer envelope, so the ada-native and
    unified checkpoints each keep the surface they were trained on.  The
    <think> block is optional: the 09-17 Direct mode emits the answer envelope
    alone, and requiring <think> here would force that model off-distribution.
    """
    if legacy_route_prompts():
        return (
            f"{_FINAL_ANSWER_LEAD} Output exactly "
            f"<think>your concise final reasoning</think>{final_form}, "
            "replacing A with the single correct option letter."
        )
    return (
        f"{_FINAL_ANSWER_LEAD} Output {final_form}, replacing A with the "
        "single correct option letter. A <think>...</think> block before it is "
        "optional."
    )


def final_answer_only_prompt_free_form(final_form: str) -> str:
    """Forced final turn for tasks whose answer is not an option letter.

    Frozen Lake answers are a move sequence or Yes/No; the question already
    states the format, so this turn only points back to it.
    """
    return (
        f"{_FINAL_ANSWER_LEAD} Output {final_form} containing the answer in the "
        "format the question asks for. A <think>...</think> block before it is "
        "optional."
    )


# --- 5. VLMEvalKit multiple-choice question --------------------------------
#
# HR-Bench is asked and scored as ThinkMorph-Pro does it (VLMEvalKit
# ImageMCQDataset), so the question is laid out by that class's build_prompt,
# verbatim.  Its last line names the answer format only.

VLMEVALKIT_MCQ_INSTRUCTION = (
    "Please select the correct answer from the options above. "
)


def vlmevalkit_mcq_prompt(
    question: str, options: dict, instruction: str = VLMEVALKIT_MCQ_INSTRUCTION
) -> str:
    """VLMEvalKit ImageMCQDataset.build_prompt for a row without a hint."""
    prompt = f"Question: {question}\n"
    if options:
        prompt += "Options:\n"
        for key, value in options.items():
            prompt += f"{key}. {value}\n"
        prompt += f"{instruction}\n"
    return prompt


# --- 6. TreeBench multiple-choice question ---------------------------------
#
# VLMEvalKit's TreeBench.build_prompt is the layout above with its own last
# line, "Answer with the correct option's letter directly. ".  Only the
# route-prescribing "directly" is dropped, as in section 1; the letter contract
# stays, because TreeBench scores the extracted letter.

TREEBENCH_MCQ_INSTRUCTION = "Answer with the correct option's letter. "


# --- 7. Uni-MMMU Jigsaw question -------------------------------------------
#
# ThinkMorph-Pro asks Uni-MMMU Jigsaw with lmms-eval's uni_mmmu JIGSAW_PROMPT.
# Its task description is kept verbatim: it states what makes a candidate
# right, not how to find it.  Its last block ("Output your analysis followed
# by your decision in this exact format: <FINAL_ANSWER_JSON>...") prescribes a
# written analysis and an answer envelope of its own, so it is replaced by the
# two candidates as lettered choices and the format sentence of the Jigsaw
# 10-06 corpus, laid out as the neutral BLINK Jigsaw question.

UNIMMMU_JIGSAW_PROMPT = (
    "You are given:\n"
    "(1) a 2x2 reference image with the bottom-right cell hidden\n"
    '(2) two candidate patches ("Candidate 0" and "Candidate 1")\n'
    "\n"
    "Compare which candidate correctly completes the puzzle based on seam "
    "continuity,\n"
    "color/texture gradient, structural alignment, and global semantics.\n"
    "\n"
    "Select from the following choices.\n"
    "\n"
    "(A) Candidate 0\n"
    "(B) Candidate 1\n"
    "Answer with the letter of your choice, for example A."
)


# --- 8. Uni-MMMU Maze question ---------------------------------------------
#
# ThinkMorph-Pro asks Uni-MMMU Maze with lmms-eval's uni_mmmu MAZE_PROMPT.  Its
# task description is kept verbatim.  Its last block ("Output the move sequence
# as:\n<ANSWER_JSON>[...]</ANSWER_JSON>") prescribes an answer envelope and a
# move format of its own, so it is replaced by a sentence naming the move
# letters (written here; neither Pro nor the corpus has it) and the format
# sentence of the Frozen Lake 10-01 corpus (the neutral AdaEval-VSP navigation
# question).

UNIMMMU_MAZE_PROMPT = (
    "You are a maze solver.\n"
    "\n"
    "Semantics:\n"
    "- Black squares: walls (impassable)\n"
    "- White squares: path (walkable)\n"
    "- Blue dot: start position\n"
    "- Green frame: goal area\n"
    "\n"
    "Find the path from start to goal. Legal moves: up, down, left, right only.\n"
    "\n"
    "Write the moves up, down, left and right as U, D, L and R.\n"
    "Answer with the move sequence, for example L,R,U,D."
)
