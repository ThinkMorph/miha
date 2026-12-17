"""Untuned BAGEL-7B-MoT on an AURORA Depth 10-13 task in BAGEL's own understanding mode, think or no think.

The base model as BAGEL itself answers a
visual question (InterleaveInferencer with understanding_output=True: the image through the ViT only, one text
generation, no tools, no image generation), without a system prompt (nothink) or with BAGEL's own
VLM_THINK_SYSTEM_PROMPT (think; ThinkMorph's fork of inferencer.py replaced that constant, so the original text of
ByteDance-Seed/Bagel inferencer.py is written out below).

The question is the task's own text (tool_server/aurora_depth_eval.py: the question plus "Answer with the letter of
your choice, for example A."), the image resized as the SFT models' evaluation does (ADAEVAL_VIT_TRANSFORM), T = 1.
pass@k with early stopping as the SFT models: sample j of a question (seed
seed0 + j, offset by the question's index) is decoded only when samples 0..j-1 were all wrong, k is the budget, so
pass@k equals full pass@k for every k. Scoring is the tasks' strict rule (extract_letter_strict) on the final
answer: the whole output for nothink, the text after the last </think> for think (no </think>: no answer).
Counting: --task countbenchqa
scores with tool_server/counting_eval.py extract_int_strict (the question carries "Answer with a single integer.");
--task fsc147 (FSC-147 test counts 10-50, 2026-10-17) the same.

One process handles one shard; rerunning resumes (questions already in the shard's jsonl are kept).

  python eval_aurora_depth_bagel_native.py --mode think --task hardblink_depth --out DIR --shard 0 --num-shards 4
  python eval_aurora_depth_bagel_native.py --summarize --out DIR --k 8
"""

import argparse
import json
import re
from pathlib import Path

BAGEL_VLM_THINK_SYSTEM_PROMPT = (
    "You should first think about the reasoning process in the mind and then provide the user with the answer. \n"
    "The reasoning process is enclosed within <think> </think> tags, i.e. <think> reasoning process here </think> "
    "answer here"
)
BASE_MODEL = "/path/to/workspace/models/BAGEL-7B-MoT"


def final_answer(mode, text):
    if mode == "nothink":
        return text.strip()
    parts = re.split(r"</think>", text)
    return parts[-1].strip() if len(parts) > 1 else None


def strict_extractor(task):
    if task in ("countbenchqa", "fsc147"):
        from tool_server.counting_eval import extract_int_strict
        return extract_int_strict
    from tool_server.aurora_depth_eval import extract_letter_strict
    return extract_letter_strict


def run_shard(args):
    import torch
    from eval_ada_toolcall import load_vit_only_inferencer
    from tool_server.tf_eval.tasks import get_task_functions

    extract_letter_strict = strict_extractor(args.task)

    meta = get_task_functions(args.task)["load_data_function"]()
    mine = [(i, m) for i, m in enumerate(meta) if i % args.num_shards == args.shard]
    out = Path(args.out) / f"shard_{args.shard}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(line)["idx"] for line in out.open()} if out.exists() else set()
    inferencer = load_vit_only_inferencer(BASE_MODEL, f"{BASE_MODEL}/ema.safetensors", args.max_memory, None)
    system = BAGEL_VLM_THINK_SYSTEM_PROMPT if args.mode == "think" else None
    if args.batch > 1:
        return run_batched(args, inferencer, system, [(i, m) for i, m in mine if m["idx"] not in done], out,
                           extract_letter_strict)
    with out.open("a", encoding="utf-8") as sink:
        for n, (index, m) in enumerate(mine, 1):
            if m["idx"] in done:
                continue
            samples = []
            for j in range(args.k):
                torch.manual_seed(args.seed0 + j + 1000 * index)
                context = inferencer.init_gen_context()
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    if system is not None:
                        context = inferencer.update_context_text(system, context)
                    context = inferencer.update_context_image(m["images"][0], context, vae=False, vit=True)
                    context = inferencer.update_context_text(m["text"], context)
                    text = inferencer.gen_text(context, max_length=args.max_new_tokens, do_sample=True, temperature=1.0)
                answer = final_answer(args.mode, text)
                letter = extract_letter_strict(answer) if answer is not None else None
                samples.append({"sample": j, "seed": args.seed0 + j + 1000 * index, "output": text,
                                "final_answer": answer, "strict_extracted": letter,
                                "strict_score": float(letter == m["answer"])})
                if letter == m["answer"]:
                    break
            sink.write(json.dumps({"idx": m["idx"], "category": m["category"], "k": m["k"], "gold": m["answer"],
                                   "mode": args.mode, "samples": samples}, ensure_ascii=False) + "\n")
            sink.flush()
            print(f"[{args.mode} shard {args.shard}] {n}/{len(mine)} {m['idx']}: "
                  f"{len(samples)} sample(s), solved {samples[-1]['strict_score'] == 1.0}", flush=True)


def run_batched(args, inferencer, system, todo, out, extract_letter_strict):
    """--batch B > 1: up to B questions decode at once
    through the inferencer's batched text decoder (one forward per token for every active sequence). Each sample
    draws from its own seeded stream (RandomStream, seed seed0 + j + 1000 * question index, the seeds of the
    one-at-a-time path, which drew from the global generator instead); the early-stopping rule, records and
    scoring are those of the one-at-a-time path."""
    import torch
    from tool_server.tf_eval.models.thinkmorph_bagel import RandomStream

    queue = list(todo)
    live = {}  # idx -> {"index", "meta", "context", "samples"}
    finished = 0

    def start(entry, j):
        seed = args.seed0 + j + 1000 * entry["index"]
        decoder.add((entry["meta"]["idx"], j), entry["context"], max_length=args.max_new_tokens, do_sample=True,
                    temperature=1.0, rng=RandomStream(seed))

    def admit():
        while queue and len(live) < args.batch:
            index, m = queue.pop(0)
            context = inferencer.init_gen_context()
            if system is not None:
                context = inferencer.update_context_text(system, context)
            context = inferencer.update_context_image(m["images"][0], context, vae=False, vit=True)
            context = inferencer.update_context_text(m["text"], context)
            live[m["idx"]] = entry = {"index": index, "meta": m, "context": context, "samples": []}
            start(entry, 0)

    with out.open("a", encoding="utf-8") as sink, torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        decoder = inferencer.text_decoder(args.batch)
        admit()
        while decoder.active:
            for (idx, j), text, stop in decoder.step():
                entry = live[idx]
                m = entry["meta"]
                answer = final_answer(args.mode, text)
                letter = extract_letter_strict(answer) if answer is not None else None
                entry["samples"].append({"sample": j, "seed": args.seed0 + j + 1000 * entry["index"], "output": text,
                                         "stop": stop, "final_answer": answer, "strict_extracted": letter,
                                         "strict_score": float(letter == m["answer"])})
                if letter == m["answer"] or j + 1 == args.k:
                    sink.write(json.dumps({"idx": idx, "category": m["category"], "k": m["k"], "gold": m["answer"],
                                           "mode": args.mode, "batched": args.batch, "samples": entry["samples"]},
                                          ensure_ascii=False) + "\n")
                    sink.flush()
                    del live[idx]
                    finished += 1
                    print(f"[{args.mode} shard {args.shard} batch {args.batch}] {finished}/{len(todo)} {idx}: "
                          f"{len(entry['samples'])} sample(s), solved {letter == m['answer']}", flush=True)
                else:
                    start(entry, j + 1)
            admit()


def summarize(args):
    rows = [json.loads(line) for p in sorted(Path(args.out).glob("shard_*.jsonl")) for line in p.open()]
    n = len(rows)
    first = {r["idx"]: next((s["sample"] for s in r["samples"] if s["strict_score"] == 1.0), None) for r in rows}
    curve = {f"pass@{k}": sum(1 for v in first.values() if v is not None and v < k) for k in range(1, args.k + 1)}
    by_part = {}
    for part in sorted({r["category"] for r in rows}):
        ids = [r["idx"] for r in rows if r["category"] == part]
        by_part[part] = {"total": len(ids), "pass1": sum(1 for i in ids if first[i] == 0),
                         f"pass{args.k}": sum(1 for i in ids if first[i] is not None)}
    unparsed = sum(1 for r in rows for s in r["samples"] if s["strict_extracted"] is None)
    decoded = sum(len(r["samples"]) for r in rows)
    first_unparsed = sum(1 for r in rows if r["samples"][0]["strict_extracted"] is None)
    summary = {"questions": n, "k": args.k, "early_stop": True, "pass_at_k_correct": curve,
               "pass_at_k": {k: round(v / n, 4) for k, v in curve.items()}, "by_part": by_part,
               "samples_decoded": decoded, "samples_without_a_strict_letter": unparsed,
               "first_samples_without_a_strict_letter": first_unparsed}
    (Path(args.out) / f"pass{args.k}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["think", "nothink"])
    parser.add_argument("--task", default="hardblink_depth")
    parser.add_argument("--out", required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--seed0", type=int, default=20260924)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-memory", default="34GiB")
    parser.add_argument("--batch", type=int, default=1, help="questions decoded at once (1: one at a time)")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    summarize(args) if args.summarize else run_shard(args)
