import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

POOLS = ("answer_only", "text_only", "tool_only", "image_editing", "tool_imageediting_switch")
TASKS = {"FL": "frozen_lake", "VS": "visual_search", "Depth": "aurora_depth", "Jigsaw": "jigsaw/thinkmorph"}
OLD_HOLDOUT = {t: f"joint_sft_1026/holdout/{t}_rl_holdout_pids.json" for t in TASKS}
NEW_DEPTH = "relative_depth:ade1119:"
MARKER = "ablation.json"


def pool_keys(info, pool):
    return sorted(k for k in info if k.startswith(f"{pool}/train/"))


def read_pids(path, groups):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    if f.num_row_groups != len(groups):
        raise ValueError(f"{path}: {f.num_row_groups} row groups, parquet_info says {len(groups)}")
    out = []
    for g, n in enumerate(groups):
        pids = f.read_row_group(g, columns=["pid"]).column(0).to_pylist()
        if len(pids) != n:
            raise ValueError(f"{path} row group {g}: {len(pids)} rows, parquet_info says {n}")
        out.append(pids)
    return out


def depth_gold(uni):
    import pyarrow.parquet as pq
    info = json.loads((uni / TASKS["Depth"] / "parquet_info.json").read_text())
    gold = {}
    for key in pool_keys(info, "answer_only"):
        for r in pq.read_table(uni / TASKS["Depth"] / key, columns=["pid", "segments"]).to_pylist():
            found = re.findall(r"<answer>(.*?)</answer>", r["segments"][-1]["text"], re.S)
            gold[r["pid"]] = found[-1].strip() if found else ""
    return gold


def depth_holdout(uni):
    old = set(json.loads((uni / OLD_HOLDOUT["Depth"]).read_text()))
    gold = depth_gold(uni)
    strata = defaultdict(list)
    for pid, letter in gold.items():
        if pid.startswith(NEW_DEPTH):
            strata[letter].append(pid)
    new = []
    for letter in sorted(strata):
        ordered = sorted(strata[letter], key=lambda p: hashlib.sha256(f"rl-holdout-1121:{p}".encode()).hexdigest())
        new.extend(ordered[:round(len(ordered) / 4)])
    missing_old = sorted(old - set(gold))
    return sorted(old | set(new)), dict(
        old_holdout=len(old), old_holdout_missing_from_data=len(missing_old), new_questions=sum(map(len, strata.values())),
        new_holdout=len(new), new_strata={k: [len(v), round(len(v) / 4)] for k, v in sorted(strata.items())},
        questions=len(gold))


def spec(uni, kind, out):
    uni = uni.resolve()
    tasks = ["Depth"] if kind == "depth" else list(TASKS)
    holdout, notes = {}, {}
    if kind == "joint":
        for t in ("FL", "VS", "Jigsaw"):
            holdout[t] = set(json.loads((uni / OLD_HOLDOUT[t]).read_text()))
        pids, notes["Depth"] = depth_holdout(uni)
        holdout["Depth"] = set(pids)
        (out.parent / "depth_rl_holdout_1121.json").write_text(json.dumps(pids, indent=1) + "\n")
    links, rows, questions = defaultdict(list), Counter(), defaultdict(set)
    for task in tasks:
        sub = TASKS[task]
        info = json.loads((uni / sub / "parquet_info.json").read_text())
        for pool in POOLS:
            for key in pool_keys(info, pool):
                entry = {k: v for k, v in info[key].items() if k in ("num_rows", "num_row_groups", "row_group_rows")}
                if task in holdout:
                    groups = read_pids(uni / sub / key, entry["row_group_rows"])
                    keep = [[i for i, p in enumerate(g) if p not in holdout[task]] for g in groups]
                    for g in groups:
                        questions[task].update(p for p in g if p not in holdout[task])
                    entry["row_group_selected_rows"] = keep
                    n = sum(map(len, keep))
                else:
                    n = entry["num_rows"]
                rows[(task, pool)] += n
                links[pool].append(dict(src=f"{sub}/{key}", link=f"{pool}/train/{task}__{Path(key).name}", entry=entry))
    pool_rows = [sum(rows[(t, p)] for t in tasks) for p in POOLS]
    doc = dict(kind=kind, tasks={t: TASKS[t] for t in tasks}, links=links,
               rows={f"{t}/{p}": rows[(t, p)] for t in tasks for p in POOLS if rows[(t, p)]},
               task_rows={t: sum(rows[(t, p)] for p in POOLS) for t in tasks},
               sft_questions={t: len(v) for t, v in questions.items()},
               pool_rows=dict(zip(POOLS, pool_rows)), depth_holdout=notes.get("Depth"),
               route="fl1001_four_mode_switch" if pool_rows[-1] else "fl1001_four_mode_without_switch",
               four_mode_train_rows=",".join(map(str, pool_rows)))
    out.write_text(json.dumps(doc, indent=1) + "\n")
    return doc


def materialize(spec_path, uni, out):
    doc = json.loads(Path(spec_path).read_text())
    uni = Path(uni).resolve()
    if out.exists():
        if not (out / MARKER).is_file():
            raise FileExistsError(f"{out} exists and is not a view built by this script")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    info = {}
    for pool in POOLS:
        (out / pool / "train").mkdir(parents=True)
        for item in doc["links"].get(pool, []):
            src = uni / item["src"]
            if not src.is_file():
                raise FileNotFoundError(src)
            (out / item["link"]).symlink_to(src)
            info[item["link"]] = item["entry"]
    (out / "parquet_info.json").write_text(json.dumps(info) + "\n")
    summary = {k: v for k, v in doc.items() if k != "links"}
    summary["spec"] = str(spec_path)
    (out / MARKER).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("spec")
    s.add_argument("--data-unified", type=Path, required=True)
    s.add_argument("--kind", choices=("depth", "joint"), required=True)
    s.add_argument("--out", type=Path, required=True)
    m = sub.add_parser("materialize")
    m.add_argument("--spec", type=Path, required=True)
    m.add_argument("--data-unified", type=Path, required=True)
    m.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "spec":
        d = spec(a.data_unified, a.kind, a.out)
    else:
        d = materialize(a.spec, a.data_unified, a.out)
    print(json.dumps({k: v for k, v in d.items() if k != "links"}))


if __name__ == "__main__":
    main()
