"""Deterministic four_mode_switch scheduling and restartable, disjoint data pools.

Four route pools appear in every accumulation round; the Tool/Generation switch
pool is sparse and only keeps its proportional share. A switch count of 0
(four_mode_without_switch) leaves that pool out entirely. Uses only the standard
library so order and checkpoint boundaries can be checked without loading the
model or CUDA.
"""

from fractions import Fraction
import hashlib
import json
import random


MODES = ("answer_only", "text_only", "tool_only", "generation_only", "tool_generation_switch")
MIX_STATE_KEY = "__four_mode__"
# Modes present in every accumulation round; the others only keep their share.
REQUIRED_MODES = (0, 1, 2, 3)
# Every trajectory of these modes has an image target (MSE); all others have none.
IMAGE_TARGET_MODES = ("generation_only", "tool_generation_switch")
# The two modes an optional ramp thins out at the start of each epoch.
SHORT_MODES = (0, 1)
# Longest trajectories first. Ranks run a trajectory slot in lockstep, so
# grouping long ones into the same slot shortens the wait; the objective is
# unchanged because every slot of a round shares one CE/MSE normalization.
LENGTH_ORDER = (4, 2, 3, 1, 0)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_mode_rows(rows):
    """Required modes need rows; a sparse mode may have none and is then never drawn."""
    if (len(rows) != len(MODES) or min(rows) < 0
            or min(rows[mode] for mode in REQUIRED_MODES) < 1):
        raise ValueError(f"Expected {len(MODES)} trajectory counts for {MODES}, positive for "
                         f"{[MODES[mode] for mode in REQUIRED_MODES]}, got {rows!r}")
    return rows


def parse_mode_rows(text):
    """Parse 'answer,text,tool,generation,switch' accepted-trajectory counts."""
    parts = [part.strip() for part in str(text).split(",")]
    if not all(part.isdigit() for part in parts):
        raise ValueError(f"Expected {len(MODES)} trajectory counts for {MODES}, got {text!r}")
    return check_mode_rows(tuple(int(part) for part in parts))


def equal_route_quotas(mode_rows, step_size):
    """Per-step quotas with the same number of trajectories for each of the four routes.

    The answer, text and generation pools each take a quarter of the step. Switching
    trajectories count as tool (they call a tool), so the tool and switch pools share
    the last quarter in proportion to their rows. Which tasks fill a quota is left to
    the shuffled pools.
    """
    if step_size % len(REQUIRED_MODES):
        raise ValueError(f"Equal routes need a step size divisible by {len(REQUIRED_MODES)}, got {step_size}")
    share = Fraction(step_size, len(REQUIRED_MODES))
    tool_rows, switch_rows = mode_rows[2], mode_rows[4]
    tool_share = share * Fraction(tool_rows, tool_rows + switch_rows)
    return [share, share, tool_share, share, share - tool_share]


def active_modes(mode_rows):
    """Modes with accepted rows, i.e. the pools a dataset config must provide."""
    return tuple(mode for mode, rows in zip(MODES, mode_rows) if rows)


class ProportionalModePlan:
    """Per-step mode quotas proportional to accepted rows, placed on rounds, slots and ranks.

    Quotas follow the cumulative ideal share, so each pool is consumed once per
    ``epoch_steps``; every accumulation round contains every required mode,
    while sparse modes only keep their share. Ranks receive each mode at equal
    rates. ``short_ramp`` r keeps the epoch totals but scales answer/text quotas
    linearly from 1 - r at the start of each epoch to 1 + r at its end; the
    other modes absorb the difference.
    """

    def __init__(self, mode_rows, world_size, trajectories, accumulation, seed, short_ramp=0,
                 equal_routes=False):
        self.mode_rows = check_mode_rows(tuple(int(rows) for rows in mode_rows))
        self.equal_routes = bool(equal_routes)
        if min(world_size, trajectories, accumulation) < 1:
            raise ValueError("World size, trajectories and accumulation must be positive")
        if world_size * trajectories < len(REQUIRED_MODES):
            raise ValueError("Each accumulation round needs a slot for every mode")
        self.short_ramp = Fraction(str(short_ramp))
        if not 0 <= self.short_ramp < 1:
            raise ValueError("short_ramp must be in [0, 1)")
        if self.equal_routes and self.short_ramp:
            raise ValueError("equal_routes and short_ramp cannot be combined")
        self.world_size, self.trajectories, self.accumulation = world_size, trajectories, accumulation
        self.seed = seed
        self.step_size = world_size * trajectories * accumulation
        total = sum(self.mode_rows)
        self.epoch_steps = -(-total // self.step_size)
        if self.equal_routes:
            self._base = equal_route_quotas(self.mode_rows, self.step_size)
        else:
            self._base = [Fraction(rows * self.step_size, total) for rows in self.mode_rows]
        # Quotas are linear in the epoch position, so its two ends bound them.
        for position in (0, self.epoch_steps - 1):
            density = self.density(position)
            if min(density[mode] for mode in REQUIRED_MODES) < accumulation:
                raise ValueError("A mode's quota falls below one trajectory per accumulation "
                                 "round; use fewer rounds or a smaller short_ramp")
        self._ideal = [Fraction(0)] * len(MODES)
        self._allocated = [0] * len(MODES)
        self._rank_counts = [[0] * len(MODES) for _ in range(world_size)]
        self._steps = []

    def density(self, step):
        """Ideal trajectories per mode at optimizer step ``step``; they sum to step_size."""
        if not self.short_ramp:
            return list(self._base)
        position = step % self.epoch_steps
        factor = 1 - self.short_ramp + self.short_ramp * (2 * position + 1) / self.epoch_steps
        short = sum(self._base[mode] for mode in SHORT_MODES)
        long_factor = (self.step_size - factor * short) / (self.step_size - short)
        return [value * (factor if mode in SHORT_MODES else long_factor)
                for mode, value in enumerate(self._base)]

    def _extend(self, step):
        while len(self._steps) <= step:
            current = len(self._steps)
            rng = random.Random(f"four-mode-v3:{self.seed}:{current}")
            for mode, value in enumerate(self.density(current)):
                self._ideal[mode] += value
            counts = [self.accumulation if mode in REQUIRED_MODES else 0 for mode in range(len(MODES))]
            for _ in range(self.step_size - sum(counts)):
                mode = max(range(len(MODES)), key=lambda m: (
                    self._ideal[m] - self._allocated[m] - counts[m], -m))
                counts[mode] += 1
            for mode, count in enumerate(counts):
                self._allocated[mode] += count
                if abs(self._ideal[mode] - self._allocated[mode]) >= 2:
                    raise ValueError(f"{MODES[mode]} quota drifted from its share at step {current}")
            self._steps.append(self._place(counts, rng))

    def _place(self, counts, rng):
        rounds = [[count // self.accumulation for count in counts]
                  for _ in range(self.accumulation)]
        # Remainders go to the emptiest rounds. Round sizes then never differ by
        # more than one, so each ends with exactly world_size * trajectories.
        for mode in sorted(range(len(MODES)), key=lambda _: rng.random()):
            emptiest = sorted(range(self.accumulation),
                              key=lambda index: (sum(rounds[index]), rng.random()))
            for index in emptiest[:counts[mode] % self.accumulation]:
                rounds[index][mode] += 1
        placement = []
        for round_counts in rounds:
            if sum(round_counts) != self.world_size * self.trajectories:
                raise ValueError("Unbalanced four-mode accumulation rounds")
            items = sorted((mode for mode, count in enumerate(round_counts) for _ in range(count)),
                           key=LENGTH_ORDER.index)
            slots = []
            for slot in range(self.trajectories):
                pending = items[slot * self.world_size:(slot + 1) * self.world_size]
                free = list(range(self.world_size))
                rng.shuffle(free)
                modes = [None] * self.world_size
                while pending:
                    # Match the rank furthest behind on a mode first; the
                    # shuffled rank order breaks ties.
                    best = None
                    for mode in dict.fromkeys(pending):
                        total = sum(counts_by_rank[mode] for counts_by_rank in self._rank_counts)
                        for rank in free:
                            deficit = total - self.world_size * self._rank_counts[rank][mode]
                            if best is None or deficit > best[0]:
                                best = (deficit, mode, rank)
                    _, mode, rank = best
                    pending.remove(mode)
                    free.remove(rank)
                    modes[rank] = mode
                    self._rank_counts[rank][mode] += 1
                slots.append(modes)
            placement.append(slots)
        return placement

    def mode(self, step, round_index, slot, rank):
        self._extend(step)
        return self._steps[step][round_index][slot][rank]

    def round_counts(self, step, round_index):
        self._extend(step)
        counts = [0] * len(MODES)
        for modes in self._steps[step][round_index]:
            for mode in modes:
                counts[mode] += 1
        return counts

    def totals(self, steps, rank=None):
        """Trajectories per mode over steps [0, steps), for one rank or for all."""
        if steps:
            self._extend(steps - 1)
        counts = [0] * len(MODES)
        for placement in self._steps[:steps]:
            for slots in placement:
                for modes in slots:
                    for position, mode in enumerate(modes):
                        if rank is None or position == rank:
                            counts[mode] += 1
        return counts


class FourModeSchedule:
    """One rank's view of a ProportionalModePlan, with restartable exposure counters."""

    def __init__(self, seed, rank, world_size, trajectories, accumulation, mode_rows,
                 short_ramp=0, completed_steps=0, resume=None, signature=None, equal_routes=False):
        if completed_steps < 0:
            raise ValueError("Completed optimizer steps cannot be negative")
        if not 0 <= rank < world_size:
            raise ValueError("Invalid rank")
        self.plan = ProportionalModePlan(mode_rows, world_size, trajectories, accumulation,
                                         seed, short_ramp, equal_routes)
        self.rank = rank
        self.geometry = dict(seed=seed, rank=rank, world_size=world_size,
                             trajectories=trajectories, accumulation=accumulation,
                             mode_rows=list(self.plan.mode_rows),
                             short_ramp=str(self.plan.short_ramp),
                             signature=signature, version=3)
        if self.plan.equal_routes:
            # Only added when set, so checkpoints of proportional runs still resume.
            self.geometry["equal_routes"] = True
        self.next_sample = completed_steps * trajectories * accumulation
        self.samples = [0] * len(MODES)
        self.skipped = [0] * len(MODES)
        if resume is not None:
            if resume["geometry"] != self.geometry:
                raise ValueError("Four-mode resume configuration differs from the checkpoint")
            if resume["next_sample"] != self.next_sample:
                raise ValueError("Four-mode data state does not match the optimizer boundary")
            self.samples = list(resume["samples"])
            self.skipped = list(resume["skipped"])
            if (len(self.skipped) != len(MODES) or any(count < 0 for count in self.skipped)
                    or self.samples != self.plan.totals(completed_steps, rank)):
                raise ValueError("Invalid four-mode exposure counters in checkpoint")
        elif completed_steps:
            raise ValueError("Resuming four-mode training requires its saved data state")

    def mode_index(self):
        g = self.geometry
        step, position = divmod(self.next_sample, g["trajectories"] * g["accumulation"])
        round_index, slot = divmod(position, g["trajectories"])
        return self.plan.mode(step, round_index, slot, self.rank)

    def reject(self):
        self.skipped[self.mode_index()] += 1

    def accept(self):
        self.samples[self.mode_index()] += 1
        self.next_sample += 1
        return self.state_dict()

    def state_dict(self):
        return dict(geometry=dict(self.geometry), next_sample=self.next_sample,
                    samples=list(self.samples), skipped=list(self.skipped))


def single_row_units(row_groups, parquet_info):
    """Expand (path, row_group) pairs into (path, row_group, row) units.

    Shuffling and sharding single rows keeps rows that were written next to
    each other, such as a question's several tool rollouts, off consecutive
    reads of one rank, and splits every pool across ranks to within one row.
    A row-subset view (jigsaw_sft_1015_tm_rearrange) also lists
    row_group_selected_rows: per row group, the sorted rows to pool.
    """
    units = []
    for path, row_group in row_groups:
        info = parquet_info[path]
        rows = info.get("row_group_rows")
        if (rows is None or len(rows) != info["num_row_groups"]
                or sum(rows) != info["num_rows"]):
            raise ValueError(f"Missing or inconsistent row_group_rows for {path}")
        selected = info.get("row_group_selected_rows")
        if selected is None:
            units.extend((path, row_group, row) for row in range(rows[row_group]))
            continue
        if len(selected) != info["num_row_groups"]:
            raise ValueError(f"Inconsistent row_group_selected_rows for {path}")
        picked = selected[row_group]
        if (picked != sorted(set(picked))
                or any(not 0 <= row < rows[row_group] for row in picked)):
            raise ValueError(f"Invalid row_group_selected_rows for {path} row group {row_group}")
        units.extend((path, row_group, row) for row in picked)
    return units


def cycling_rows(row_groups, read_rows, seed, rank, world_size, pool_name, resume=None):
    """Yield (row, last-consumed cursor), reshuffling within a fixed rank shard.

    Striding retains remainder groups. Independent rank cycle boundaries never
    reassign ownership. Save cursors attached to consumed batches, so loader
    prefetch cannot advance a checkpoint's data position.
    """
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid rank partition")
    all_groups = sorted(row_groups)
    if len(set(all_groups)) != len(all_groups):
        raise ValueError(f"Duplicate row groups in {pool_name}")
    guard = dict(version=1, seed=seed, rank=rank, world_size=world_size,
                 pool=pool_name, groups=fingerprint(all_groups))
    random.Random(f"partition:{seed}:{pool_name}").shuffle(all_groups)
    owned_groups = all_groups[rank::world_size]
    if not owned_groups:
        raise ValueError(f"Empty {pool_name} shard on rank {rank}")
    cycle, start_group, start_row = 0, 0, 0
    if resume is not None:
        if resume["guard"] != guard:
            raise ValueError(f"Changed data partition while resuming {pool_name}")
        cycle, start_group, start_row = resume["cycle"], resume["group"], resume["row"] + 1
        if cycle < 0 or not 0 <= start_group < len(owned_groups) or start_row < 1:
            raise ValueError(f"Invalid saved row cursor for {pool_name}")
    while True:
        groups = list(owned_groups)
        random.Random(f"groups:{seed}:{pool_name}:{rank}:{cycle}").shuffle(groups)
        rows_in_cycle = 0
        for group_position in range(start_group, len(groups)):
            group = groups[group_position]
            rows = read_rows(group)
            order = list(range(len(rows)))
            random.Random(f"rows:{seed}:{pool_name}:{rank}:{cycle}:{group}").shuffle(order)
            rows_in_cycle += len(rows)
            if start_row > len(rows):
                raise ValueError(f"Saved row cursor exceeds {pool_name} row group")
            for row_position in range(start_row, len(rows)):
                cursor = dict(guard=guard, cycle=cycle, group=group_position, row=row_position)
                yield rows[order[row_position]], cursor
            start_row = 0
        if rows_in_cycle == 0 and start_group == 0:
            raise ValueError(f"No rows in {pool_name} on rank {rank}")
        cycle += 1
        start_group = 0


def batch_mode_index(indexes):
    if len(indexes) != 1 or indexes[0]["dataset_name"] not in MODES:
        raise ValueError("Four-mode batches must contain exactly one named trajectory")
    return MODES.index(indexes[0]["dataset_name"])


def cycling_epoch_rows(row_units, read_rows, seed, rank, world_size, pool_name,
                       mode_index, plan, resume=None):
    """Consume every physical row once per optimizer epoch across all ranks.

    The proportional schedule can assign ranks slightly different counts even
    when a pool divides evenly by world size. Partition by the schedule's real
    counts for this epoch, rather than striding a fixed shard. This opt-in path
    requires complete optimizer steps and never pads or repeats a tail row.
    """
    if world_size != plan.world_size or not 0 <= rank < world_size:
        raise ValueError("Exact-epoch pool has incompatible rank geometry")
    if sum(plan.mode_rows) % plan.step_size:
        raise ValueError("Exact epochs require total rows divisible by optimizer-step size")
    units = sorted(row_units)
    if (len(units) != plan.mode_rows[mode_index] or len(set(units)) != len(units)
            or any(len(unit) != 3 for unit in units)):
        raise ValueError(f"Exact-epoch {pool_name} requires unique physical row units")
    guard = dict(version=2, seed=seed, rank=rank, world_size=world_size,
                 pool=pool_name, groups=fingerprint(units),
                 partition="exact_epoch", plan=fingerprint(dict(
                     rows=plan.mode_rows, trajectories=plan.trajectories,
                     accumulation=plan.accumulation, short_ramp=str(plan.short_ramp))))
    cycle, start = 0, 0
    if resume is not None:
        if resume["guard"] != guard:
            raise ValueError(f"Changed exact-epoch partition while resuming {pool_name}")
        cycle, start = resume["cycle"], resume["group"] + 1
        if cycle < 0 or start < 1 or resume["row"] != 0:
            raise ValueError(f"Invalid exact-epoch cursor for {pool_name}")
    while True:
        begin, end = cycle * plan.epoch_steps, (cycle + 1) * plan.epoch_steps
        global_before, global_after = plan.totals(begin), plan.totals(end)
        if global_after[mode_index] - global_before[mode_index] != len(units):
            raise ValueError(f"{pool_name} schedule does not consume exactly one pool per epoch")
        counts = [plan.totals(end, r)[mode_index] - plan.totals(begin, r)[mode_index]
                  for r in range(world_size)]
        shuffled = list(units)
        random.Random(f"partition-exact:{seed}:{pool_name}:{cycle}").shuffle(shuffled)
        offset = sum(counts[:rank])
        owned = shuffled[offset:offset + counts[rank]]
        if not owned or start > len(owned):
            raise ValueError(f"Empty or invalid exact-epoch shard for {pool_name} rank {rank}")
        for position in range(start, len(owned)):
            rows = read_rows(owned[position])
            if len(rows) != 1:
                raise ValueError("Exact-epoch row reader must return one physical row")
            yield rows[0], dict(guard=guard, cycle=cycle, group=position, row=0,
                               physical_row=list(owned[position]))
        cycle, start = cycle + 1, 0
