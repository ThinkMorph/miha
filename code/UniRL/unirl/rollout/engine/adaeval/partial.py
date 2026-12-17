"""Partial rollout with dynamic question allocation (11-03): a step no longer waits for its slowest trajectory.

The 11-02 run decodes 16 questions x 8 samples per step and trains when the last of the 128 trajectories ends; one
long or runaway trajectory holds all four GPUs (step decode time = the slowest worker, 21% of worker time idle in
rollouts 19-26). Here, as in Kimi k1.5's partial rollouts, APRIL (active partial rollouts) and slime / AReaL's rollout
buffers:

- every step admits the driver's new questions (data_source prompts_per_rollout of them) into one pool shared by the
  workers; a worker takes the next unstarted trajectory whenever it has a free round slot (an atomic counter in the
  process group's TCPStore), so no worker idles while any question is unstarted;
- the step ends as soon as `target_groups` question groups have all their samples done (and, with filter_constant,
  rewards that differ: DAPO dynamic sampling, a group whose samples all score the same has no advantage); the
  trajectories still running stop between rounds (pipeline.PipelineDriver: a round in flight is withdrawn and drawn
  again later) and go on in the next step under the updated policy;
- the step returns exactly target_groups groups, target_groups / world on each worker (whole groups, the layout
  DP_SCATTER gives), so the trainer, the reward, the advantages and the metrics see an ordinary batch; the trajectories
  move to the worker that returns them over gloo, as balance_rows moves them;
- groups are returned oldest first; a group still unfinished `max_age` steps after it was admitted is dropped, which
  bounds how stale its tokens can get. Tokens drawn by an earlier policy keep their rollout log-probs, so GRPO's
  tis_cap (truncated importance sampling) can weight them by pi_old / mu.

11-03 (later), opt-in: max_age_from "start" counts a group's age from the step its first row was claimed (a question
still waiting in the pool has drawn nothing stale), and open_cap bounds how many groups are started and unfinished at
once across the workers (rows of a started group are always claimed first; a new group starts only under the cap), so
admitting more questions than a step returns builds a waiting pool instead of many half-done groups. In a
scheduling simulation, batch_size 32 with max_age_from start and open_cap 28
keeps stale drops at 1% and the trained length within 2% of all trajectories'.

Order and draws stay reproducible per trajectory (each samples from its own streams), but which groups a step returns
depends on timing. A restart loses the paused trajectories (their questions are not drawn again until the next pass).
"""

from __future__ import annotations

import gc
import json
import logging
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import torch

from unirl.config.require import require
from unirl.types.sample import Part, Sample
from unirl.types.sample_id import parent_id

logger = logging.getLogger(__name__)


def gpu_tensor_census(limit: int = 10, accept: Any = None) -> List[Dict[str, Any]]:
    """The largest groups of live GPU tensors (kind, dtype, shape without its first dimension), and who refers to the
    largest of each. For the log only: it never raises."""
    try:
        accept = accept or (lambda tensor: tensor.is_cuda)
        seen, sizes, counts, largest = set(), Counter(), Counter(), {}
        for obj in gc.get_objects():
            try:
                if not torch.is_tensor(obj) or not accept(obj):
                    continue
                storage = obj.untyped_storage()
                if storage._cdata in seen:
                    continue
                seen.add(storage._cdata)
                size = storage.nbytes()
                group = ("param" if isinstance(obj, torch.nn.Parameter) else "tensor", str(obj.dtype)[6:],
                         tuple(obj.shape[1:]))
            except Exception:
                continue
            sizes[group] += size
            counts[group] += 1
            if size > largest.get(group, (0, None))[0]:
                largest[group] = (size, obj)
        out = []
        for group, size in sizes.most_common(limit):
            entry = {"group": group, "mb": size >> 20, "n": counts[group]}
            if len(out) < 5:  # gc.get_referrers walks every object
                referrers = gc.get_referrers(largest[group][1])
                entry["held_by"] = sorted({type(r).__name__ for r in referrers if r is not largest})[:5]
                entry["keys"] = sorted({str(k)[:32] for r in referrers if isinstance(r, dict)
                                        for k, v in r.items() if v is largest[group][1]})[:5]
            out.append(entry)
        return out
    except Exception as error:
        return [{"census_failed": repr(error)}]


class _LocalStore:
    """The TCPStore calls used here, for one process (tests, a single GPU)."""

    def __init__(self) -> None:
        self.values: Dict[str, Any] = {}

    def add(self, key: str, amount: int) -> int:
        self.values[key] = int(self.values.get(key, 0)) + int(amount)
        return self.values[key]

    def set(self, key: str, value: str) -> None:
        self.values[key] = value

    def get(self, key: str) -> bytes:
        value = self.values[key]
        return value.encode() if isinstance(value, str) else str(value).encode()


class PartialRollout:
    """State of one worker's partial rollout across steps (AdaEvalRolloutEngine.partial_rollout)."""

    def __init__(
        self,
        engine: Any,
        *,
        target_groups: int,
        samples_per_prompt: int = 8,
        filter_constant: bool = True,
        max_age: int = 4,
        poll_s: float = 0.5,
        visual_search_answer_keys: str = "",
        max_age_from: str = "admit",
        open_cap: int = 0,
        stop_wait_images: bool = False,
        store: Any = None,
        group: Any = None,
    ) -> None:
        self.engine = engine
        self.target_groups = int(target_groups)
        self.spp = int(samples_per_prompt)
        self.filter_constant = bool(filter_constant)
        self.max_age = int(max_age)
        self.poll_s = float(poll_s)
        require(max_age_from in ("admit", "start"), f"PartialRollout: max_age_from {max_age_from!r} is not admit or start")
        self.max_age_from = max_age_from
        self.open_cap = int(open_cap or 0)
        # 11-04: at the target a worker starts no more image batches but goes on decoding until every worker has seen
        # the target, instead of waiting at the barrier for the one still inside an image batch.
        self.stop_wait_images = bool(stop_wait_images)
        self.at_stop = False
        self.driver: Any = None
        self.started: Dict[str, int] = {}  # group id -> step its first row was claimed (as far as this worker knows)
        if visual_search_answer_keys:
            from unirl.reward.local.adaeval import load_visual_search_keys

            load_visual_search_keys(visual_search_answer_keys)
        import torch.distributed as dist

        self.distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        self.world = dist.get_world_size() if self.distributed else 1
        self.rank = dist.get_rank() if self.distributed else 0
        require(self.target_groups % self.world == 0,
                f"PartialRollout: target_groups {self.target_groups} is not a multiple of {self.world} workers")
        if store is None:
            store = dist.distributed_c10d._get_default_store() if self.distributed else _LocalStore()
        self.store = store
        self.group = group  # gloo group for the exchange (made on first use when distributed)
        self.prefix = "unirl_partial/"
        self.call = 0
        self.roots: Dict[str, Part] = {}  # group id (root sample id) -> its root Part row
        self.groups: Dict[str, Dict[str, Any]] = {}  # group id -> {"call", "sids"}
        self.rows: Dict[str, Tuple[str, Dict[str, Any]]] = {}  # sample id -> (task, metadata)
        self.pools: List[List[str]] = []  # per step: the sample ids it admitted, in claim order
        self.pool_open: List[bool] = []
        self.finished: Dict[str, Tuple[str, Any, float]] = {}  # this worker's done rows: sid -> (task, traj, reward)
        self.done: List[Tuple[str, bool]] = []  # (group id, useful) in completion order, as the store has them
        self.closed_groups: set = set()  # returned, filtered out or dropped
        self.datasets: Dict[str, Any] = {}
        self.local_keys: Dict[str, str] = {}  # sample id -> driver row key
        self.last_poll = 0.0
        self.stats = Counter()

    # -- store --------------------------------------------------------------------------------------------------------

    def _key(self, *parts: Any) -> str:
        return self.prefix + "/".join(str(p) for p in parts)

    def _read_done(self) -> None:
        count = self.store.add(self._key("done_n"), 0)
        while len(self.done) < count:
            gid, useful = json.loads(self.store.get(self._key("done", len(self.done) + 1)).decode())
            self.done.append((gid, bool(useful)))

    def _barrier(self) -> None:
        if self.distributed:
            import torch.distributed as dist

            dist.barrier(group=self._group())

    def _group(self):
        if self.group is None:
            import torch.distributed as dist

            self.group = getattr(self.engine, "_exchange_group", None) or dist.new_group(backend="gloo")
            self.engine._exchange_group = self.group
        return self.group

    # -- rows ---------------------------------------------------------------------------------------------------------

    def _admit_step(self, sample: Sample) -> int:
        """Put this step's new questions (every worker's shard) into a new pool; returns how many rows."""
        require(len(sample.parts) == 2 and sample.parts[0].is_root,
                f"PartialRollout: expects a root Part and its gen shell, got {len(sample.parts)} parts")
        root, shell = sample.parts
        mine = (root, list(shell.sample_ids), list(sample.root_metadata(-1)))
        if self.distributed:
            import torch.distributed as dist

            shards: List[Any] = [None] * self.world
            dist.all_gather_object(shards, mine, group=self._group())
        else:
            shards = [mine]
        pool: List[str] = []
        for root_part, sids, metas in shards:
            for j, root_id in enumerate(root_part.sample_ids):
                self.roots[root_id] = root_part.select(torch.tensor([j], dtype=torch.long))
            for sid, meta in zip(sids, metas):
                require(meta is not None and "pid" in meta and "task" in meta,
                        f"PartialRollout: row {sid} metadata needs pid and task; got {meta!r}")
                gid = parent_id(sid)
                group = self.groups.setdefault(gid, {"call": self.call, "sids": []})
                group["sids"].append(sid)
                self.rows[sid] = (meta["task"], meta)
                pool.append(sid)
        self.pools.append(pool)
        self.pool_open.append(True)
        return len(pool)

    def _claim(self, n: int) -> List[Tuple[Any, Any, Any]]:
        """Up to n unstarted rows from the oldest pools, each taken by exactly one worker."""
        out = []
        for p, pool in enumerate(self.pools):
            while len(out) < n and self.pool_open[p]:
                if self.open_cap:
                    peek = self.store.add(self._key("claim", p), 0)
                    if peek < len(pool):
                        gid = parent_id(pool[peek])
                        if (gid not in self.closed_groups and not self._is_started(gid)
                                and self.store.add(self._key("open_n"), 0) >= self.open_cap):
                            return out  # the cap: no new group now (pools are claimed oldest first)
                index = self.store.add(self._key("claim", p), 1) - 1
                if index >= len(pool):
                    self.pool_open[p] = False
                    break
                sid = pool[index]
                gid = parent_id(sid)
                if gid in self.closed_groups:
                    continue
                self._mark_started(gid)
                out.append(self._start(sid))
            if len(out) >= n:
                break
        return out

    def _is_started(self, gid: str) -> bool:
        if gid in self.started:
            return True
        if self.store.add(self._key("startflag", gid), 0) > 0:
            self.started[gid] = int(self.store.get(self._key("start", gid)).decode())
            return True
        return False

    def _mark_started(self, gid: str) -> None:
        """The first claim of a group's rows (by any worker) records the step and counts it open."""
        if gid in self.started:
            return
        if self.store.add(self._key("startflag", gid), 1) == 1:
            self.store.set(self._key("start", gid), str(self.call))
            self.store.add(self._key("open_n"), 1)
            self.started[gid] = self.call
        else:
            self._is_started(gid)

    def _start_step(self, gid: str) -> Optional[int]:
        """The step a group's first row was claimed, or None if none was (read from the store: the same on every
        worker after the step's barrier)."""
        if gid in self.started:
            return self.started[gid]
        return self.started[gid] if self._is_started(gid) else None

    def _start(self, sid: str) -> Tuple[Any, Any, Any]:
        from .engine import _Questions

        task, meta = self.rows[sid]
        engine = self.engine
        dataset = self.datasets.get(task)
        if dataset is None:
            dataset = self.datasets[task] = _Questions(engine.adaeval_tasks[task], [])
        item = engine._item(len(dataset.items), sid, meta)
        dataset.items.append(item)
        row_item, coroutine = engine.new_row(task, dataset, item)
        self.local_keys[sid] = item["idx"]
        self.stats["started"] += 1
        return item["idx"], row_item, self._tracked(sid, coroutine)

    def _tracked(self, sid: str, coroutine):
        yield from coroutine
        self._finish(sid)

    def _finish(self, sid: str) -> None:
        """A row ended: keep its trajectory and reward, and count it towards its group in the store."""
        from unirl.reward.local.adaeval import SCORERS

        task, meta = self.rows[sid]
        idx = self.local_keys.pop(sid)
        dataset = self.datasets[task]
        raw = dataset.raw_items.pop(idx)
        result = dataset.results.pop(idx, {})
        trajectory = self.engine.trajectory(raw, result)
        text = trajectory.final_text
        reward = float(SCORERS[meta["task"]](text, meta)) if text else 0.0
        self.finished[sid] = (task, trajectory, reward)
        gid = parent_id(sid)
        self.store.set(self._key("reward", sid), repr(reward))
        if self.store.add(self._key("count", gid), 1) == len(self.groups[gid]["sids"]):
            rewards = [float(self.store.get(self._key("reward", s)).decode()) for s in self.groups[gid]["sids"]]
            useful = max(rewards) > min(rewards)
            index = self.store.add(self._key("done_n"), 1)
            self.store.set(self._key("done", index), json.dumps([gid, useful]))
            self.store.add(self._key("open_n"), -1)  # a group counts open from its first claim to its last row

    def _ready(self) -> int:
        """Complete groups not returned yet that would count for the step (useful ones under filter_constant)."""
        return sum(1 for gid, useful in self.done
                   if gid not in self.closed_groups and (useful or not self.filter_constant))

    def _should_stop(self) -> bool:
        now = time.monotonic()
        if now - self.last_poll < self.poll_s:
            return False
        self.last_poll = now
        self._read_done()
        if self._ready() < self.target_groups:
            return False
        if not self.stop_wait_images:
            return True
        self._mark_at_stop()
        return self.store.add(self._key("at_stop", self.call), 0) >= self.world

    def _mark_at_stop(self) -> None:
        """This worker will not start another image batch this step (once a step, for every worker to see)."""
        if self.at_stop:
            return
        self.at_stop = True
        self.store.add(self._key("at_stop", self.call), 1)
        if self.driver is not None:
            self.driver.hold_images = True

    def _drop_stale(self, driver: Any) -> None:
        """Drop the groups admitted more than max_age steps ago that are still unfinished (on every worker alike:
        the decision reads only state all workers share)."""
        complete = {gid for gid, _ in self.done}
        for gid, group in self.groups.items():
            if gid in self.closed_groups or gid in complete:
                continue
            if self.max_age_from == "start":
                started = self._start_step(gid)
                if started is None or self.call - started <= self.max_age:
                    continue  # still waiting in the pool: nothing of it is stale
            elif self.call - group["call"] <= self.max_age:
                continue
            self.closed_groups.add(gid)
            self.stats["groups_dropped_stale"] += 1
            if self.rank == 0 and self._start_step(gid) is not None:
                self.store.add(self._key("open_n"), -1)  # once, for every worker
            for sid in group["sids"]:
                self.finished.pop(sid, None)
                key = self.local_keys.pop(sid, None)
                if key is not None and key in driver.live:
                    driver.drop(key)
                    task = self.rows[sid][0]
                    self.datasets[task].raw_items.pop(key, None)
                    self.datasets[task].results.pop(key, None)

    # -- one step -----------------------------------------------------------------------------------------------------

    def generate(self, sample: Sample) -> Tuple[Sample, List[Tuple[str, Any]]]:
        """Run this step: returns the Sample of the groups this worker returns and their (task, trajectory) rows."""
        engine = self.engine
        driver = engine.pipeline_driver()
        self.driver, self.at_stop = driver, False
        self._read_done()
        self._drop_stale(driver)
        admitted = self._admit_step(sample)
        carried = len(driver.live)
        base_seed = engine.seed + 1_000_003 * engine.calls
        engine.calls += 1
        for wrapper in engine.wrappers.values():
            wrapper.text_sampling_seed = base_seed
            wrapper.image_seed_base = base_seed
        model = engine.bundle.model
        was_training = model.training
        model.eval()
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                completed = driver.run(admit=self._claim, should_stop=self._should_stop)
        finally:
            model.train(was_training)
        if self.stop_wait_images:  # ran out of rows before the target: the other workers must not wait for this one
            self._mark_at_stop()
        decode_s = time.perf_counter() - t0
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            # Finished rows' frames, failed image batches' tracebacks and decoders sit in reference cycles, and nothing
            # else runs the collector before the replay: their KV stays on the GPU (11-05: 57-78 GB at the replay).
            driver.stats["mem_after_run_mb"] = torch.cuda.memory_allocated() >> 20
            gc.collect()
            torch.cuda.empty_cache()
            driver.stats["mem_after_gc_mb"] = torch.cuda.memory_allocated() >> 20
            logger.info("PartialRollout step %d: GPU %d MB before the collector, %d MB after; live tensors %s",
                        self.call, driver.stats["mem_after_run_mb"], driver.stats["mem_after_gc_mb"], gpu_tensor_census())
        t_barrier = time.perf_counter()
        self._barrier()
        barrier_s = time.perf_counter() - t_barrier
        self._read_done()

        # The groups this step returns: complete ones, oldest first; useful ones first under filter_constant.
        open_done = [(gid, useful) for gid, useful in self.done if gid not in self.closed_groups]
        chosen = [gid for gid, useful in open_done if useful or not self.filter_constant][:self.target_groups]
        if len(chosen) < self.target_groups:  # not enough useful groups: fill with constant ones (zero advantage)
            chosen += [gid for gid, useful in open_done if gid not in chosen][:self.target_groups - len(chosen)]
        require(len(chosen) == self.target_groups,
                f"PartialRollout: only {len(chosen)} complete groups for {self.target_groups} (admit at least "
                f"target_groups questions a step)")
        filtered = [gid for gid, useful in open_done if not useful and gid not in chosen] if self.filter_constant else []
        self.closed_groups.update(chosen)
        self.closed_groups.update(filtered)
        for gid in filtered:
            for sid in self.groups[gid]["sids"]:
                self.finished.pop(sid, None)
        self.stats["groups_returned"] += len(chosen)
        self.stats["groups_filtered_constant"] += len(filtered)
        if self.rank == 0 and filtered:
            self._write_filtered_groups(filtered)

        per = self.target_groups // self.world
        owner = {gid: i // per for i, gid in enumerate(chosen)}
        outgoing: List[List[Tuple[str, str, Any]]] = [[] for _ in range(self.world)]
        for sid in [s for s in self.finished if parent_id(s) in owner]:
            task, trajectory, _ = self.finished.pop(sid)
            outgoing[owner[parent_id(sid)]].append((sid, task, trajectory))
        received: Dict[str, Tuple[str, Any]] = {}
        if self.distributed:
            import torch.distributed as dist

            for dst in range(self.world):
                gathered: Optional[List[Any]] = [None] * self.world if self.rank == dst else None
                dist.gather_object(outgoing[dst], gathered, dst=dst, group=self._group())
                if self.rank == dst:
                    for part in gathered:
                        for sid, task, trajectory in part:
                            received[sid] = (task, trajectory)
        else:
            received = {sid: (task, trajectory) for sid, task, trajectory in outgoing[0]}

        mine = chosen[self.rank * per:(self.rank + 1) * per]
        root = Part.concat([self.roots[gid] for gid in mine])
        shell = sample.parts[-1]
        out = Sample(parts=[root, root.fork(self.spp, sampling_params=shell.sampling_params)],
                     reward_compute_s=sample.reward_compute_s)
        missing = [sid for sid in out.parts[-1].sample_ids if sid not in received]
        require(not missing, f"PartialRollout: no trajectory for {missing[:4]} ({len(missing)} rows)")
        rows = [received[sid] for sid in out.parts[-1].sample_ids]
        ages = Counter(self.call - self.groups[gid]["call"] for gid in mine)
        start_ages = Counter(self.call - (self._start_step(gid) if self._start_step(gid) is not None
                                          else self.groups[gid]["call"]) for gid in mine)
        backlog = sum(max(0, len(pool) - self.store.add(self._key("claim", p), 0))
                      for p, pool in enumerate(self.pools) if self.pool_open[p])
        for gid in mine:  # forget what the returned groups no longer need
            self.roots.pop(gid, None)
            for sid in self.groups[gid]["sids"]:
                self.rows.pop(sid, None)
        logger.info(
            "PartialRollout step %d: %s after %.0fs; admitted %d rows, %d carried in, %d paused out; returned %d "
            "groups (ages %s), %d constant groups filtered out; totals %s",
            self.call, "all rows finished" if completed else "stopped at the target", decode_s, admitted, carried,
            len(driver.live), len(chosen), dict(sorted(ages.items())), len(filtered), dict(self.stats))
        self._write_log(dict(
            step=self.call, rank=self.rank, time=time.strftime("%Y-%m-%dT%H:%M:%S"), stopped=not completed,
            run_s=round(decode_s, 1), barrier_s=round(barrier_s, 1), admitted_rows=admitted, carried_rows=carried,
            paused_rows=len(driver.live), backlog_rows=backlog, open_groups=self.store.add(self._key("open_n"), 0),
            returned=len(mine), ages=dict(sorted(ages.items())), start_ages=dict(sorted(start_ages.items())),
            filtered_constant=len(filtered), stats=dict(self.stats), driver=dict(driver.stats),
            driver_s={k: round(v, 1) for k, v in driver.times.items()}))
        self.call += 1
        return out, rows

    def _write_filtered_groups(self, filtered: List[str]) -> None:
        """11-12 (user): the groups filter_constant leaves out never reach the trainer, so rl_metrics never records
        them; append them to $UNIRL_RL_GROUPS (if set) in rl_metrics' format plus ``"filtered": true``, so the
        questions whose samples all scored 1 are known by prompt id (unirl.data.retiring_data_source
        reads the same lines). ``rollout`` is the trainer's 1-based rollout of this
        step, as rl_metrics writes it: the r{rollout_id} prefix of the questions admitted this step. Called on one
        worker (rank 0): every worker computes the same filtered list from the shared store. Never raises."""
        import os
        import re

        path = os.environ.get("UNIRL_RL_GROUPS")
        if not path:
            return
        try:
            numbers = {gid: int(m.group(1)) for gid in self.groups for m in [re.match(r"^r(\d+):", gid)] if m}
            admitted = [n for gid, n in numbers.items() if self.groups[gid]["call"] == self.call]
            rollout = max(admitted or numbers.values()) + 1  # no question admitted this step: the latest seen
            lines = []
            for gid in filtered:
                sids = self.groups[gid]["sids"]
                match = re.match(r"^r\d+:prompt:(.*):sample:\d+$", gid)
                lines.append(json.dumps({
                    "rollout": rollout, "prompt_id": match.group(1) if match else gid, "task": self.rows[sids[0]][0],
                    "rewards": [float(self.store.get(self._key("reward", s)).decode()) for s in sids],
                    "filtered": True}) + "\n")
            with open(path, "a") as handle:  # one write of whole lines, as rl_metrics writes
                handle.write("".join(lines))
        except Exception:  # logging must never stop training
            logger.exception("PartialRollout: could not record the %d filtered groups in %s", len(filtered), path)

    @staticmethod
    def _write_log(record: Dict[str, Any]) -> None:
        """One JSON line per worker and step to $UNIRL_PARTIAL_LOG (for monitoring the allocation), if set."""
        import os

        path = os.environ.get("UNIRL_PARTIAL_LOG")
        if not path:
            return
        try:
            with open(path, "a") as handle:
                handle.write(json.dumps(record) + "\n")
        except OSError as error:
            logger.warning("PartialRollout: could not write %s: %s", path, error)


__all__ = ["PartialRollout"]
