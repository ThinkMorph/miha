"""AdaEval rollout engine: AdaEval's tool-use harness on the live policy, inside each train worker.

Each worker gets its DP shard of rows (prompts x samples_per_prompt), groups them by task and runs, per
task, the same objects an AdaEval evaluation runs: ThinkMorphBagel (batched BAGEL decoding, images drawn
inside a round), BaseToolInferencer (rounds, tool calls, observations, continuation and final-answer
prompts) and AdaReasoner's ToolManager (offline tools in process, Molmo Point over HTTP). The model is the
bundle's live (LoRA-wrapped) module, so there is no weight sync. Finished items become SFT segments
(trajectory.py) for the replay, and the frontier Part is filled with one TextSegment row per trajectory.
"""

from __future__ import annotations

import io
import logging
import os
import threading
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image

from unirl.config.require import require
from unirl.distributed.group.dispatch import Dispatch, distributed
from unirl.models.thinkmorph_bagel.bundle import ensure_code_paths
from unirl.models.thinkmorph_bagel.conditions import ThinkMorphTrajectoryConditions
from unirl.rollout.engine.base import BaseRolloutEngine
from unirl.types.primitives import Texts
from unirl.types.route_advantages import turn_marks
from unirl.types.sample import Sample
from unirl.types.segments import TextSegment

from .trajectory import Trajectory, trajectory_from_conversation

logger = logging.getLogger(__name__)


class _Questions:
    """The AdaEval dataset interface over a list of question items, keeping the raw finished items."""

    def __init__(self, task_name: str, items: List[Dict[str, Any]]) -> None:
        self.task_name = task_name
        self.items = items
        self.results: Dict[str, Dict[str, Any]] = {}
        self.raw_items: Dict[str, Any] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        return self.items[index]

    def store_results(self, result: Dict[str, Any]) -> None:
        self.results[result["idx"]] = result["results"]

    def store_raw_item(self, item: Any) -> None:
        self.raw_items[item.meta_data["idx"]] = item


def _route(t: Trajectory) -> str:
    """Route of one trajectory as the evaluation reports it: image editing if it drew, tool if a tool answered,
    text if it reasoned in <think>, else answer."""
    if t.num_generated_images:
        return "image_editing"
    if t.num_tool_observations:
        return "tool"
    if any("<think>" in s.get("text", "") for s in t.segments if s["type"] == "assistant_text"):
        return "text"
    return "answer"


def _decoding_settings(wrapper: Any) -> Dict[str, Any]:
    """The decoding dict ThinkMorphBagel.generate builds from its generation config for a round."""
    config = wrapper.generation_config
    return {
        "max_new_tokens": int(config.get("max_new_tokens", config.get("max_length", 768))),
        "do_sample": bool(config.get("do_sample", False)),
        "temperature": float(config.get("temperature", 1.0)),
        "top_p": float(config.get("top_p", 1.0)),
        "top_k": int(config.get("top_k", 0)),
    }


def _token_stats(t: Trajectory) -> Dict[str, float]:
    """Trained-token count and mean rollout log-prob over them (an entropy gauge) for the driver's task metrics."""
    picked = [lp for lp, m in zip(t.rollout_logps, t.loss_mask) if m]
    return {"loss_tokens": len(picked), "mean_rollout_logp": sum(picked) / len(picked) if picked else 0.0}


class AdaEvalRolloutEngine(BaseRolloutEngine):
    """Trainside rollout engine running AdaEval's harness, one task group after another."""

    _component_name = "adaeval"

    def __init__(
        self,
        *,
        pipeline: Any,
        question_store: str,
        tasks: Dict[str, Dict[str, Any]],
        batch_size: int = 32,
        max_batched_images: int = 8,
        temperature: float = 1.0,
        controller_addr: Optional[str] = None,
        seed: int = 20261031,
        max_replay_tokens: Optional[int] = None,
        mask_truncated_loss: bool = False,
        balance_rows: bool = False,
        concurrent_tasks: bool = False,
        pipeline_rows: bool = False,
        image_max_wait_s: Optional[float] = 30.0,
        tool_threads: int = 4,
        partial_rollout: Optional[Dict[str, Any]] = None,
        batched_sampling: bool = False,
        image_preempt: str = "drain",
        stop_mode: str = "withdraw",
        kv_page_size: int = 0,
        lazy_cfg_contexts: bool = False,
        fast_decode: Optional[str] = None,
        context_cache_gib: Optional[float] = None,
        fast_draw: Optional[str] = None,
        lora_addmm: bool = False,
        batched_prefill: bool = False,
        prefill_rows: int = 32,
        prefill_max_wait_s: float = 0.25,
        prefill_max_tokens: int = 65536,
        image_reserve_gib: float = 64.0,
        round_reserve_gib: float = 0.0,
    ) -> None:
        self.pipeline = pipeline
        bundle = pipeline.bundle
        ensure_code_paths(bundle.config.thinkmorph_root, bundle.config.adareasoner_root)
        from inferencer import InterleaveInferencer
        from tool_server.tf_eval.models.thinkmorph_bagel import ContextCache, ThinkMorphBagel
        from tool_server.tf_eval.tasks import get_task_functions
        from tool_server.tf_eval.tool_inferencer.base_inferencer import BaseToolInferencer

        self.bundle = bundle
        self.seed = int(seed)
        if controller_addr and "," in controller_addr:
            addresses = [address.strip() for address in controller_addr.split(",") if address.strip()]
            token = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
            controller_addr = addresses[int(token) % len(addresses)] if token.isdigit() else addresses[0]
            logger.info("AdaEvalRolloutEngine: controller %s (CUDA_VISIBLE_DEVICES %r, %d controllers)",
                        controller_addr, token, len(addresses))
        # Longest replay sequence (text + VAE + ViT tokens) a trajectory may reach: the harness ends a question
        # (truncated, reward 0) before a round that could take its context past it (ThinkMorphBagel
        # rl_context_budget), so every trajectory's training forward fits next to the model. None: no limit.
        self.max_replay_tokens = None if max_replay_tokens is None else int(max_replay_tokens)
        # DAPO overlong filtering (11-02): a trajectory the harness ended because its context would pass
        # max_replay_tokens (context_budget) keeps its reward 0 in its group's mean and std but its tokens leave the
        # loss (mask 0, so also out of the token-mean denominator). Texts cut at a round's token budget or for
        # runaway repetition stay in the loss and are penalised.
        self.mask_truncated_loss = bool(mask_truncated_loss)
        # Load balancing (11-03): DP_SCATTER gives each worker whole prompts (4 prompts x 8 samples), so one worker
        # can draw the slow tasks and the rest idle at the end of the rollout (about 20% of GPU time in the 11-02
        # run). With balance_rows the workers swap rows so that worker r decodes global rows r, r+W, r+2W, ...
        # (2 samples of every prompt on 4 workers), then swap the finished trajectories back; each worker returns
        # its own shard in its own order, so rewards, advantages and the replay are unchanged. A row keeps its
        # random streams (they follow pid#sample_id), only the batch it is decoded in changes.
        self.balance_rows = bool(balance_rows)
        self._exchange_group = None
        # Cross-task decoding (11-03): without it a worker runs its task groups one after another, each ending on
        # its slowest question; with it all task groups decode in the same batch, round by round
        # (_batch_inference_together). The drawn tokens follow each row's own random streams either way.
        self.concurrent_tasks = bool(concurrent_tasks)
        # Per-row pipeline (11-03, pipeline.py): every trajectory runs its own rounds, tool calls and images with no
        # barrier between rounds; one long-lived decoder per worker. Draws follow each row's own streams as above.
        self.pipeline_rows = bool(pipeline_rows) or partial_rollout is not None
        self.batch_size = int(batch_size)
        self.max_batched_images = int(max_batched_images)
        self.image_max_wait_s = image_max_wait_s
        self.tool_threads = int(tool_threads)
        self.batched_sampling = bool(batched_sampling)  # batched_sampling.py (pipeline_rows only)
        # pipeline.py (11-03): image batches without draining the decoder ("pause" / "swap"), and stopped rounds kept
        # in host memory to go on next step ("keep") instead of withdrawn. Defaults: the first pipeline's behaviour.
        self.image_preempt = str(image_preempt)
        self.stop_mode = str(stop_mode)
        self.kv_page_size = int(kv_page_size or 0)  # 11-04: paged KV for the pipeline's decoder (paged_kv.py)
        self.lazy_cfg_contexts = bool(lazy_cfg_contexts)  # 11-04: CFG contexts only for rounds that ask for an image
        # 11-14: pipeline rows' text prefills run together (pipeline.py; needs lazy_cfg_contexts and pipeline_rows)
        self.batched_prefill = bool(batched_prefill)
        self.prefill_rows, self.prefill_max_wait_s = int(prefill_rows), float(prefill_max_wait_s)
        self.prefill_max_tokens = int(prefill_max_tokens)
        self.image_reserve_gib = float(image_reserve_gib)  # image_preempt auto: pause when this much memory is left
        self.round_reserve_gib = float(round_reserve_gib or 0.0)
        # Fast text decoding (11-04, ThinkMorph fast_decode.py): "lean" waits on the GPU once a step, "graphs" also
        # replays each layer's dense work from CUDA graphs. Same tokens, stops and log-probs as the plain step; with
        # batched_sampling the plain rows sample together on the same forward pass.
        self.fast_decode = None
        if fast_decode is not None:  # imported only when asked for: older ThinkMorph roots have no fast_decode.py
            from modeling.bagel.fast_decode import check_level

            self.fast_decode = check_level(fast_decode)
        # Fast image drawing (11-05, ThinkMorph fast_draw.py): "nosync" drops the per-layer waits on the GPU, "fused"
        # adds Triton kernels, "graphs" CUDA graphs. The eager loop's latents; a level it cannot keep steps down.
        self.fast_draw = None
        if fast_draw is not None:  # imported only when asked for: older ThinkMorph roots have no fast_draw.py
            from modeling.bagel.fast_draw import check_level as check_draw_level

            self.fast_draw = check_draw_level(fast_draw)
        # LoRA update in one addmm_ (11-09, ThinkMorph lora_addmm.py): the text decoding steps' LoRA layers add
        # lora_A(x) @ lora_B.T * scaling into the base output in one kernel. The draws may differ from peft's by
        # rounding (on the H200 they matched bit for bit); the replay recomputes the old log-probs either way.
        self.lora_addmm = False
        if lora_addmm:  # imported only when asked for: older ThinkMorph roots have no lora_addmm.py
            import modeling.bagel.lora_addmm  # noqa: F401

            self.lora_addmm = True
        self._driver = None
        # Partial rollout (11-03, partial.py): the step ends once target_groups complete groups are in, not when
        # the slowest trajectory ends; unfinished trajectories go on in the next step. Implies pipeline_rows.
        self.partial_rollout = dict(partial_rollout) if partial_rollout is not None else None
        self._partial = None
        self.eos_token_id = int(bundle.new_token_ids["eos_token_id"])
        self.questions = self._load_questions(question_store)
        self.wrappers: Dict[str, Any] = {}
        self.inferencers: Dict[str, Any] = {}
        self.adaeval_tasks: Dict[str, str] = {}
        for task, spec in tasks.items():
            require(task in bundle.transforms, f"AdaEvalRolloutEngine: no image transforms for task {task!r}")
            vae_transform, vit_transform = bundle.transforms[task]
            # The policy's own modules, resized as this task was trained (one inferencer per task).
            interleave = InterleaveInferencer(
                model=bundle.model,
                vae_model=bundle.vae,
                tokenizer=bundle.tokenizer,
                vae_transform=vae_transform,
                vit_transform=vit_transform,
                new_token_ids=bundle.new_token_ids,
            )
            interleave.fast_decode = self.fast_decode  # its text decoders' step (None: the plain step, as before)
            interleave.fast_draw = self.fast_draw  # its image denoising (None: the eager loop, as before)
            interleave.lora_addmm = self.lora_addmm  # its text decoders' LoRA layers (False: peft's forward)
            wrapper = ThinkMorphBagel(
                base_model_path=None,
                checkpoint=None,
                thinkmorph_root=bundle.config.thinkmorph_root,
                inferencer=interleave,
                tool_prompt_protocol=spec["protocol"],
                crop_coordinate_mode=spec.get("crop_coordinate_mode", "absolute"),
                enable_image_generation=True,
                batched_generation=True,
                max_batched_images=int(max_batched_images),
                text_do_sample=True,
                text_temperature=float(temperature),
                text_sampling_seed=self.seed,
                text_max_new_tokens=int(spec.get("max_new_tokens", 2048)),
                runaway_stop=spec.get("runaway_stop"),
                accept_direct_option_answers=bool(spec.get("accept_direct_option_answers", False)),
                rl_record=True,
                lazy_cfg_contexts=getattr(self, "lazy_cfg_contexts", False),
                rl_context_budget=max_replay_tokens,
                # Tool observations exactly as the SFT corpus has them (Frozen Lake and V* differ otherwise).
                corpus_tool_observations=True,
                # 11-14: UNIRL_GENERATION_TIMEOUT overrides the wrapper's 600 s round limit (one-GPU runs decode
                # 512+ rows at once, a round takes longer); unset: unchanged
                **({"generation_timeout_seconds": int(os.environ["UNIRL_GENERATION_TIMEOUT"])}
                   if os.environ.get("UNIRL_GENERATION_TIMEOUT") else {}),
                **spec.get("image_generation", {}),
            )
            # As TFEvaluator: the AdaEval task's generation config (without it the wrapper decodes greedily,
            # 768 tokens), and the task name the final answer is extracted under.
            adaeval_task = spec["adaeval_task"]
            wrapper.set_generation_config(getattr(get_task_functions(adaeval_task)["task_config"], "generation_config", None))
            require(
                wrapper.generation_config.get("do_sample") is True,
                f"AdaEvalRolloutEngine: {task} would not sample ({wrapper.generation_config})",
            )
            self.adaeval_tasks[task] = adaeval_task
            inferencer = BaseToolInferencer(
                tp_model=wrapper,
                batch_size=int(batch_size),
                max_rounds=int(spec.get("max_rounds", 10)),
                controller_addr=controller_addr,
                if_use_tool=True,
                rl_mode=True,
            )
            inferencer.set_tool_selection(list(spec["tools"]))
            # The prompt the harness built (protocol + tool definitions) must be the one SFT trained on.
            trained = {q["system_text"] for q in self.questions.values() if q["task"] == task}
            require(
                trained == {wrapper.system_prompt},
                f"AdaEvalRolloutEngine: {task} system prompt differs from the questions' SFT system_text",
            )
            self.wrappers[task] = wrapper
            self.inferencers[task] = inferencer
        # Context reuse (11-05, ThinkMorphBagel ContextCache): a round extends the contexts its question's last round
        # started from by the segments added since instead of prefilling the whole conversation again; the same
        # contexts, so the same draws. Parked contexts hold up to context_cache_gib GiB of GPU memory; every task's
        # wrapper shares the one cache, which is cleared around every rollout (the weights change in between).
        self.context_cache = ContextCache(context_cache_gib) if context_cache_gib else None
        for wrapper in self.wrappers.values():
            wrapper.use_context_cache(self.context_cache)
            # only the PipelineDriver serves PrefillTextRequests (not _run_concurrently)
            wrapper.batched_prefill = self.batched_prefill and self.pipeline_rows and self.lazy_cfg_contexts
        if self.concurrent_tasks or self.pipeline_rows:
            # One task's wrapper serves every task's images in a shared round (_serve_images).
            configs = {repr((w.image_generation_config, w.max_batched_images)) for w in self.wrappers.values()}
            require(len(configs) == 1, f"AdaEvalRolloutEngine: concurrent_tasks needs one image config, got {configs}")
        self.lock = threading.Lock()
        self.closed = False
        self.calls = 0

    @staticmethod
    def _load_questions(path: str) -> Dict[str, Dict[str, Any]]:
        """pid -> question (task, system_text, image PNG bytes, text, answer) from the RL question parquet."""
        table = pq.read_table(path).to_pylist()
        return {row["pid"]: row for row in table}

    def _question_images(self, pid: str) -> List[Image.Image]:
        cache = self.__dict__.setdefault("_decoded_images", {})
        images = cache.pop(pid, None)
        if images is None:
            images = []
            for data in self.questions[pid]["images"]:
                original = Image.open(io.BytesIO(data))
                image = original.convert("RGB")
                if original.mode == "RGB" and original.info.get("transparency") is None:
                    # The replay decodes these bytes to exactly these pixels (pil_img2rgb = convert("RGB") here), so
                    # trajectory.png_bytes reuses them (PNG or JPEG) instead of encoding the same pixels again.
                    image.rl_png_bytes = data
                images.append(image)
        cache[pid] = images
        while len(cache) > 64:
            del cache[next(iter(cache))]
        return images

    def _item(self, row_index: int, sample_id: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        question = self.questions[meta["pid"]]
        images = []
        for decoded in self._question_images(meta["pid"]):
            image = decoded.copy()
            data = getattr(decoded, "rl_png_bytes", None)
            if data is not None:
                image.rl_png_bytes = data
            images.append(image)
        # A per-row idx gives every sample its own text and image random streams (AdaEval seeds from it).
        return {
            "idx": f"{meta['pid']}#{sample_id}",
            "row": row_index,
            "images": images,
            "text": question["text"],
            "answer": question.get("answer"),
        }

    def run_rows(self, sample_ids: List[str], metadata: List[Dict[str, Any]]) -> List[Tuple[str, Trajectory]]:
        """(task, trajectory) of every row: AdaEval's harness on the live model, task group by task group."""
        by_task: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for index, (sample_id, meta) in enumerate(zip(sample_ids, metadata)):
            require(meta is not None and "pid" in meta and "task" in meta,
                    f"AdaEvalRolloutEngine: row {index} metadata needs pid and task; got {meta!r}")
            require(meta["task"] in self.wrappers, f"AdaEvalRolloutEngine: no task {meta['task']!r} configured")
            by_task[meta["task"]].append(self._item(index, sample_id, meta))

        out: List[Optional[Tuple[str, Trajectory]]] = [None] * len(sample_ids)
        model = self.bundle.model
        was_training = model.training
        model.eval()
        # AdaEval seeds every question's text and image draws from (idx, round, base seed); a prompt drawn
        # again later has the same sample ids, so each rollout gets its own base seed.
        base_seed = self.seed + 1_000_003 * self.calls
        self.calls += 1
        cache = getattr(self, "context_cache", None)
        try:
            with torch.no_grad():
                datasets: Dict[str, _Questions] = {}
                for task, items in by_task.items():
                    wrapper = self.wrappers[task]
                    wrapper.text_sampling_seed = base_seed
                    wrapper.image_seed_base = base_seed
                    datasets[task] = _Questions(self.adaeval_tasks[task], items)
                if cache is not None:  # contexts kept under earlier weights
                    cache.clear()
                if self.pipeline_rows:
                    self._batch_inference_pipelined(datasets)
                elif self.concurrent_tasks and len(datasets) > 1:
                    self._batch_inference_together(datasets)
                else:
                    for task, dataset in datasets.items():
                        self.inferencers[task].batch_inference(dataset)
                        if cache is not None:  # the task's questions are done
                            cache.clear()
                for task, items in by_task.items():
                    dataset = datasets[task]
                    for item in items:
                        raw = dataset.raw_items[item["idx"]]
                        result = dataset.results.get(item["idx"], {})
                        out[item["row"]] = (task, self.trajectory(raw, result))
        finally:
            model.train(was_training)
            if cache is not None:  # the weights change before the next rollout, and training needs the memory
                cache.clear()
                stats = cache.pop_stats()
                if stats:
                    logger.info("AdaEval rollout: context cache %s", dict(stats))
        require(all(row is not None for row in out), "AdaEvalRolloutEngine: some rows produced no trajectory")
        return out

    def trajectory(self, raw: Any, result: Dict[str, Any]) -> Trajectory:
        """The replay trajectory of a finished AdaEval item and its stored result."""
        return trajectory_from_conversation(
            raw.conversation,
            final_text=str(result.get("final_answer") or ""),
            eos_token_id=self.eos_token_id,
            tokenizer=self.bundle.tokenizer,
            truncated=getattr(raw, "rl_truncated", None),
        )

    @staticmethod
    def _task_rounds(inferencer: Any, dataset: _Questions):
        """BaseToolInferencer.batch_inference (rl_mode, tools on) as a generator: it yields each round's batch
        instead of generating it, and goes on (statuses, tool calls, next-round inputs) when resumed."""
        from torch.utils.data import DataLoader

        inferencer.dataset = dataset
        inferencer.dataloader = DataLoader(dataset, batch_size=1, num_workers=0, collate_fn=lambda x: x[0])
        inferencer.dataloader_iter = iter(inferencer.dataloader)
        inferencer.tp_model.eval()
        if len(dataset) == 0:
            return
        manager = inferencer.manager
        manager.append_item_to_full(inferencer.dataloader_iter)
        current = manager.get_current_batch()
        yield current
        manager.update_item_status()
        while len(current) > 0:
            try:
                for res in inferencer.pop_qualified_items():
                    dataset.store_results(dict(idx=res["meta_data"]["idx"], results=res))
                inferencer.batch_parse_tool_config()
                inferencer.batch_get_tool_response()
                inferencer.batch_tool_response_to_next_round_input()
                manager.append_item_to_full(inferencer.dataloader_iter)
                current = manager.get_current_batch()
                if len(current) > 0:
                    yield current
                    manager.update_item_status()
            except StopIteration:
                break
        require(len(manager.get_current_batch()) == 0, "AdaEvalRolloutEngine: a task ended with items in its batch")

    def _batch_inference_together(self, datasets: Dict[str, _Questions]) -> None:
        """batch_inference of every task at once (concurrent_tasks): each round, the batches of all tasks that
        still have questions are decoded by one ThinkMorphBagel._run_concurrently call, so their texts share
        every decoding step and their images every denoising pass. Each item's round runs its own task's
        coroutine (prompts, image transforms, tool parsing); tool calls and next-round inputs stay per task."""
        rounds = {task: self._task_rounds(self.inferencers[task], dataset) for task, dataset in datasets.items()}
        pending: Dict[str, Any] = {}
        for task, gen in rounds.items():
            try:
                pending[task] = next(gen)
            except StopIteration:
                pass
        driver = self.wrappers[next(iter(datasets))]
        cache = getattr(self, "context_cache", None)
        while pending:
            items, coroutines = [], []
            for task, batch in pending.items():
                wrapper = self.wrappers[task]
                decoding = _decoding_settings(wrapper)
                for item in batch:
                    items.append(item)
                    coroutines.append(wrapper._generate_item(item, decoding, concurrent=True))
            if cache is not None:  # questions that finished keep nothing
                cache.keep_only(items)
            driver._run_concurrently(items, coroutines)
            resumed: Dict[str, Any] = {}
            for task in pending:
                try:
                    resumed[task] = next(rounds[task])
                except StopIteration:
                    pass
            pending = resumed

    def pipeline_driver(self):
        """This worker's PipelineDriver (pipeline_rows), made once: it keeps a partial rollout's paused rows."""
        if self._driver is None:
            from .pipeline import PipelineDriver

            self._driver = PipelineDriver(
                self.wrappers[next(iter(self.wrappers))],
                slots=self.batch_size,
                max_batched_images=self.max_batched_images,
                image_max_wait_s=self.image_max_wait_s,
                tool_threads=self.tool_threads,
                record=True,
                batched_sampling=getattr(self, "batched_sampling", False),
                image_preempt=getattr(self, "image_preempt", "drain"),
                stop_mode=getattr(self, "stop_mode", "withdraw"),
                kv_page_size=getattr(self, "kv_page_size", 0),
                batched_prefill=getattr(self, "batched_prefill", False),
                prefill_rows=getattr(self, "prefill_rows", 32),
                prefill_max_wait_s=getattr(self, "prefill_max_wait_s", 0.25),
                prefill_max_tokens=getattr(self, "prefill_max_tokens", 65536),
                image_reserve_gib=getattr(self, "image_reserve_gib", 64.0),
                round_reserve_gib=getattr(self, "round_reserve_gib", 0.0),
            )
        return self._driver

    def new_row(self, task: str, dataset: _Questions, meta: Dict[str, Any]):
        """(item, coroutine) of one question item under pipeline_rows (pipeline.row_coroutine)."""
        from .pipeline import _ItemView, row_coroutine

        inferencer, wrapper = self.inferencers[task], self.wrappers[task]
        view = _ItemView(inferencer, dataset, meta)
        online = getattr(inferencer.tool_manager, "available_online_tools", None) or ()
        return view.item, row_coroutine(view, wrapper, _decoding_settings(wrapper), online)

    def _batch_inference_pipelined(self, datasets: Dict[str, _Questions]) -> None:
        """batch_inference of every task's items as pipelined rows (pipeline_rows): each item runs its rounds,
        tool calls and images on its own, sharing the decoder and image batches with the others."""
        driver = self.pipeline_driver()
        if driver.live:
            raise RuntimeError("AdaEvalRolloutEngine: the pipeline driver has paused rows outside a partial rollout")
        for task, dataset in datasets.items():
            for meta in dataset.items:
                item, coroutine = self.new_row(task, dataset, meta)
                driver.add(meta["idx"], item, coroutine)
        driver.run()

    def run_rows_balanced(self, sample_ids: List[str], metadata: List[Dict[str, Any]]) -> List[Tuple[str, Trajectory]]:
        """run_rows over the rows strided across all workers (see balance_rows), returned for this shard's rows."""
        import time

        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
            return self.run_rows(sample_ids, metadata)
        world, rank = dist.get_world_size(), dist.get_rank()
        if self._exchange_group is None:
            # Python objects (trajectories carry PIL images) go over gloo, off the GPUs.
            self._exchange_group = dist.new_group(backend="gloo")
        group = self._exchange_group
        shards: List[Any] = [None] * world
        dist.all_gather_object(shards, (sample_ids, metadata), group=group)
        flat = [(src, i, sid, meta) for src, (sids, metas) in enumerate(shards) for i, (sid, meta) in enumerate(zip(sids, metas))]
        mine = flat[rank::world]
        t0 = time.perf_counter()
        decoded = self.run_rows([sid for _, _, sid, _ in mine], [meta for _, _, _, meta in mine])
        logger.info("AdaEval rollout (balanced): decoded %d of %d rows in %.0fs %s", len(mine), len(flat),
                    time.perf_counter() - t0, dict(Counter(meta["task"] for _, _, _, meta in mine)))
        outgoing: List[List[Tuple[int, Tuple[str, Trajectory]]]] = [[] for _ in range(world)]
        for (src, i, _, _), row in zip(mine, decoded):
            outgoing[src].append((i, row))
        out: List[Optional[Tuple[str, Trajectory]]] = [None] * len(sample_ids)
        for dst in range(world):
            gathered: Optional[List[Any]] = [None] * world if rank == dst else None
            dist.gather_object(outgoing[dst], gathered, dst=dst, group=group)
            if rank == dst:
                for part in gathered:
                    for i, row in part:
                        require(out[i] is None, f"AdaEvalRolloutEngine: row {i} came back twice")
                        out[i] = row
        require(all(row is not None for row in out), "AdaEvalRolloutEngine: some rows came back from no worker")
        return out

    @distributed(dispatch_mode=Dispatch.DP_SCATTER)
    def generate(self, sample: Sample) -> Sample:
        """Run every row of this shard to a final answer and fill the frontier Part."""
        with self.lock:
            require(not self.closed, "AdaEvalRolloutEngine.generate called after shutdown")
            frontier = sample.parts[-1]
            sample_ids, metadata = list(frontier.sample_ids), list(sample.root_metadata(-1))
            if self.partial_rollout is not None:
                # The step returns other groups than it was given (partial.py): its own Sample and rows.
                if self._partial is None:
                    from .partial import PartialRollout

                    self._partial = PartialRollout(self, **self.partial_rollout)
                sample, rows = self._partial.generate(sample)
            elif self.balance_rows:
                rows = self.run_rows_balanced(sample_ids, metadata)
            else:
                rows = self.run_rows(sample_ids, metadata)
            trajectories = [t for _, t in rows]
            replay_sizes = self._replay_sizes(rows)
            replay_tokens = [size[0] for size in replay_sizes]
            over = [n for n in replay_tokens if self.max_replay_tokens is not None and n > self.max_replay_tokens]
            if over:
                logger.warning("AdaEval rollout: %d trajectories exceed max_replay_tokens=%d despite the context "
                               "budget: %s", len(over), self.max_replay_tokens, over)
            statuses = Counter(f"{task}/{t.status}" for task, t in rows)
            routes = Counter(f"{task}/{_route(t)}" for task, t in rows)
            logger.info("AdaEval rollout: %d trajectories %s; routes %s; replay tokens mean %d max %d; tool calls %d, "
                        "drawn images %d; retokenize mismatches %d (harmless: contexts and replay use the drawn ids) %s",
                        len(rows), dict(statuses), dict(sorted(routes.items())),
                        sum(replay_tokens) // max(len(replay_tokens), 1), max(replay_tokens, default=0),
                        sum(t.num_tool_observations for t in trajectories),
                        sum(t.num_generated_images for t in trajectories),
                        sum(t.retokenize_mismatches for t in trajectories),
                        [e for t in trajectories for e in t.retokenize_examples][:4])
            if torch.cuda.is_available():
                # The decode caches are gone; hand their blocks back for the replay's activations and for a
                # tool worker (Molmo Point) sharing this GPU.
                torch.cuda.empty_cache()
            device = self.bundle.device
            segment = TextSegment.pack(
                tokens=[torch.tensor(t.tokens, dtype=torch.long, device=device) for t in trajectories],
                log_probs=[torch.tensor(t.rollout_logps, dtype=torch.float32, device=device) for t in trajectories],
            )
            segment.rollout_log_probs = segment.log_probs.clone()
            masked = [self.mask_truncated_loss and t.status == "truncated" and t.truncated_reason == "context_budget"
                      for t in trajectories]
            segment.loss_mask = torch.cat(
                [torch.tensor(t.loss_mask, dtype=torch.float32, device=device) * (0.0 if m else 1.0)
                 for t, m in zip(trajectories, masked)]
            )
            if any(masked):
                logger.info("AdaEval rollout: %d truncated trajectories left out of the loss", sum(masked))
            conditions = ThinkMorphTrajectoryConditions.for_trajectories(
                [{"task": task, "segments": t.segments, "status": t.status, "truncated_reason": t.truncated_reason,
                  "route": _route(t), "loss_masked": m, "replay_tokens": n, "turns": self._turn_marks(t), **extra,
                  **_token_stats(t)} for (task, t), m, (n, extra) in zip(rows, masked, replay_sizes)]
            )
            out = sample.with_filled_frontier(
                segment=segment,
                primitives={"text": Texts(texts=[t.final_text for t in trajectories])},
                conditions=conditions.to_dict(),
            )
            return self._stamp_output_version(out)

    def _turn_marks(self, t: Trajectory) -> Optional[List[Dict[str, Any]]]:
        try:
            marks = turn_marks(t.segments, self.bundle.tokenizer)
            if sum(int(mark["tokens"]) for mark in marks) != len(t.tokens):
                raise ValueError(f"turn marks cover {sum(int(m['tokens']) for m in marks)} of {len(t.tokens)} tokens")
            return marks
        except Exception:
            logger.exception("AdaEval rollout: no turn marks for a trajectory (advantage_mode route_ability needs them)")
            return None

    def _replay_tokens(self, rows: List[Tuple[str, Trajectory]]) -> List[int]:
        """Length of each trajectory's replay sequence (text, VAE and ViT tokens), as the replay packs it."""
        return [size[0] for size in self._replay_sizes(rows)]

    def _replay_sizes(self, rows: List[Tuple[str, Trajectory]]) -> List[Tuple[int, Dict[str, Any]]]:
        from unirl.models.thinkmorph_bagel.replay import compile_trajectory, prefix_key, share_prefix

        share = share_prefix()
        digests: Dict[int, Any] = {}
        sizes = []
        for task, t in rows:
            sample = compile_trajectory(t.segments, self.bundle.tokenizer, *self.bundle.transforms[task])
            extra: Dict[str, Any] = {}
            if share:
                extra = {"replay_prefix_tokens": int(sample["prefix"]["content"]),
                         "replay_prefix_key": prefix_key(task, t.segments, digests)[1]}
            sizes.append((int(sample["num_tokens"]), extra))
        return sizes

    def shutdown(self) -> None:
        with self.lock:
            self.closed = True
            if self._driver is not None:
                self._driver.close()

    def health_check(self) -> bool:
        return not self.closed and self.bundle is not None


__all__ = ["AdaEvalRolloutEngine"]
