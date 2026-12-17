"""MultimodalRLDataSource that stops drawing the questions the policy already solves (11-03, user).

A question whose rollouts in one RL step all scored at least ``retire_min_reward`` (1: all eight correct) is
retired: from the next pass over the pool on, it is no longer drawn (DAPO drops such groups from a batch; here they
also leave the pool). The first pass is MultimodalRLDataSource's own (the same shuffled batches), so a run that
switches to this source keeps the order it had; every later pass shuffles what is left, with the same generator.

Retirements come from the per-group lines rl_metrics appends to $UNIRL_RL_GROUPS (``args.run.groups_path``):
``{"rollout": r (1-based), "prompt_id": ..., "task": ..., "rewards": [...]}``. A pass that starts before draw d
counts only the lines of rollouts 1..d, which had all finished when the original run started that pass, so the
trainer's resume fast-forward (one get_samples per finished rollout) draws the batches the original run drew.
"""

import json
import logging
import os
from typing import Set

from torch.utils.data import DataLoader, Subset

from .data_source import MultimodalRLDataSource

logger = logging.getLogger(__name__)


class RetiringRLDataSource(MultimodalRLDataSource):
    """MultimodalRLDataSource whose passes after the first leave out the questions retired so far."""

    def __init__(self, args):
        super().__init__(args)
        run = args.run
        self.groups_path = getattr(run, "groups_path", None) or os.environ.get("UNIRL_RL_GROUPS")
        self.retire_min_reward = float(getattr(run, "retire_min_reward", 1.0))
        if not self.shuffle:
            raise ValueError("RetiringRLDataSource needs args.run.shuffle (later passes reshuffle what is left)")
        self.draws = 0  # get_samples calls so far = rollouts started
        self.passes = 1
        self.retired: Set[str] = set()
        logger.info("RetiringRLDataSource: retires prompts whose rollouts all scored >= %.3f (groups from %s)",
                    self.retire_min_reward, self.groups_path)

    def retired_before(self, rollouts: int) -> Set[str]:
        """prompt_ids retired by the group lines of rollouts 1..``rollouts``."""
        retired: Set[str] = set()
        if not self.groups_path or not os.path.exists(self.groups_path):
            return retired
        with open(self.groups_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:  # a line cut by a crash
                    continue
                if int(record.get("rollout", 0)) > rollouts:
                    continue
                rewards = [float(r) for r in record.get("rewards") or []]
                if rewards and min(rewards) >= self.retire_min_reward:
                    retired.add(str(record["prompt_id"]))
        return retired

    def _next_pass(self) -> None:
        self.retired = self.retired_before(self.draws)
        keep = [i for i, example in enumerate(self.train_dataset.samples)
                if str(example["prompt_id"]) not in self.retired]
        if len(keep) < self.prompts_per_rollout:
            logger.warning("RetiringRLDataSource: only %d prompts left of %d (< %d a rollout); drawing from all again",
                           len(keep), len(self.train_dataset), self.prompts_per_rollout)
            keep = list(range(len(self.train_dataset)))
        self.passes += 1
        logger.info("RetiringRLDataSource: pass %d from rollout %d: %d of %d prompts (%d retired)", self.passes,
                    self.draws + 1, len(keep), len(self.train_dataset), len(self.train_dataset) - len(keep))
        # The generator is the first pass's, used as DataLoader uses it (one draw for the iterator's base seed, then
        # the permutation): with nothing retired this pass is the one MultimodalRLDataSource would draw.
        self._dataloader = DataLoader(
            Subset(self.train_dataset, keep),
            batch_size=self.prompts_per_rollout,
            shuffle=True,
            generator=self._shuffle_generator,
            num_workers=0,
            collate_fn=self._prompt_examples_to_batch,
            drop_last=True,
        )
        self._iter = iter(self._dataloader)

    def get_samples(self, batch_size: int):
        """The next batch; a pass that has run out is followed by one over the prompts not yet retired."""
        try:
            batch = next(self._iter)
        except StopIteration:
            self._next_pass()
            batch = next(self._iter)
        self.draws += 1
        return batch


__all__ = ["RetiringRLDataSource"]
