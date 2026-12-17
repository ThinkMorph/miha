import argparse
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

POOLS = ("answer_only", "text_only", "tool_only", "image_editing")
SWITCH = "tool_imageediting_switch"
TARGETS = {
    "r0": Fraction(0),
    "native": None,
    "half": "half",
    "r040": Fraction(1, 25),
    "r088": Fraction(750, 8553),
}
MARKER = "ablation.json"


def stratum(variant):
    return re.sub(r"_[0-9a-f]{16}$", "", variant)


def pool_rows(info, pool):
    return sum(v["num_rows"] for k, v in info.items() if k.startswith(f"{pool}/train/"))


def switch_units(task_dir, info):
    import pyarrow.parquet as pq
    units = []
    for key in sorted(k for k in info if k.startswith(f"{SWITCH}/train/")):
        groups = info[key]["row_group_rows"]
        variants = pq.read_table(task_dir / key, columns=["variant"])["variant"].to_pylist()
        if len(variants) != sum(groups) or len(groups) != info[key]["num_row_groups"]:
            raise ValueError(f"{key}: parquet_info row groups do not match the file")
        index = 0
        for group, count in enumerate(groups):
            for row in range(count):
                units.append((key, group, row, stratum(variants[index])))
                index += 1
    return units


def stratified_pick(units, count, rng):
    by_stratum = defaultdict(list)
    for unit in units:
        by_stratum[unit[3]].append(unit)
    exact = {s: Fraction(count * len(v), len(units)) for s, v in by_stratum.items()}
    quota = {s: int(q) for s, q in exact.items()}
    order = sorted(exact, key=lambda s: (-(exact[s] - quota[s]), s))
    for s in order[:count - sum(quota.values())]:
        quota[s] += 1
    picked = []
    for s in sorted(by_stratum):
        pool = list(by_stratum[s])
        rng.shuffle(pool)
        picked.extend(pool[:quota[s]])
    return picked


def build(task_dir, out, variant, seed):
    task_dir = task_dir.resolve()
    info = json.loads((task_dir / "parquet_info.json").read_text())
    base = [pool_rows(info, pool) for pool in POOLS]
    native = pool_rows(info, SWITCH)
    if min(base) <= 0 or native <= 0:
        raise ValueError(f"{task_dir}: empty pool {dict(zip(POOLS + (SWITCH,), base + [native]))}")
    nonswitch = sum(base)
    target = TARGETS[variant]
    if target == "half":
        target, switch = None, (native + 1) // 2
    else:
        switch = native if target is None else round(target * nonswitch / (1 - target))

    if out.exists():
        if not (out / MARKER).is_file():
            raise FileExistsError(f"{out} exists and is not a view built by this script")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for pool in POOLS:
        (out / pool).symlink_to(task_dir / pool, target_is_directory=True)
    if (task_dir / "system_prompt.txt").is_file():
        (out / "system_prompt.txt").symlink_to(task_dir / "system_prompt.txt")
    view_info = {k: v for k, v in info.items() if k.split("/")[0] in POOLS}

    native_strata = Counter()
    chosen_strata = Counter()
    copies, extra = 0, 0
    if switch:
        units = switch_units(task_dir, info)
        if len(units) != native:
            raise ValueError(f"switch pool has {len(units)} rows, parquet_info says {native}")
        native_strata.update(unit[3] for unit in units)
        copies, extra = divmod(switch, len(units))
        rng = random.Random(f"switch-ratio:{seed}:{task_dir.name}:{variant}")
        layers = [(units, False)] * copies
        if extra:
            layers.append((stratified_pick(units, extra, rng), True))
        target_dir = out / SWITCH / "train"
        target_dir.mkdir(parents=True)
        for copy_index, (layer, partial) in enumerate(layers):
            chosen = defaultdict(lambda: defaultdict(list))
            for key, group, row, name in layer:
                chosen[key][group].append(row)
                chosen_strata[name] += 1
            for key in sorted(chosen):
                link = f"c{copy_index}__{Path(key).name}"
                (target_dir / link).symlink_to(task_dir / key)
                entry = dict(info[key])
                if partial:
                    entry["row_group_selected_rows"] = [sorted(chosen[key].get(group, []))
                                                        for group in range(entry["num_row_groups"])]
                view_info[f"{SWITCH}/train/{link}"] = entry

    rows = base + [switch]
    route = "fl1001_four_mode_switch" if switch else "fl1001_four_mode_without_switch"
    summary = {
        "task_dir": str(task_dir),
        "variant": variant,
        "target_ratio": None if target is None else float(target),
        "pool_rows": dict(zip(POOLS + (SWITCH,), rows)),
        "native_switch_rows": native,
        "switch_rows": switch,
        "switch_ratio": switch / (nonswitch + switch),
        "native_ratio": native / (nonswitch + native),
        "full_copies": copies,
        "extra_rows": extra,
        "native_strata": dict(sorted(native_strata.items())),
        "chosen_strata": dict(sorted(chosen_strata.items())),
        "selection_seed": seed,
        "route": route,
        "four_mode_train_rows": ",".join(map(str, rows)),
    }
    (out / "parquet_info.json").write_text(json.dumps(view_info, indent=1) + "\n")
    (out / MARKER).write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-dir", type=Path, required=True)
    parser.add_argument("--variant", choices=sorted(TARGETS), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(build(args.task_dir, args.out, args.variant, args.seed)))


if __name__ == "__main__":
    main()
