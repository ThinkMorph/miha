"""A planned context update (qwen2_navit.CONTEXT_PLAN, PlannedCache) gives the per-layer NaiveCache path's hidden
states and leaves its cache, bit for bit: a first update, an appended one, two contexts at once, a query placed before
its context, image updates in both modes, a draw step and an update that keeps the cache. A context of another dtype
fails as on the per-layer path. Only a plain NaiveCache with 1-D host lengths and indexes and a CUDA input is planned.

Runs on CPU with test_bagel_decode_cache's tiny MoT model and reference kernel: the input reports is_cuda, so the
update is planned on the host and attended on the CPU. The pinned copies and flash-attn are covered by GPU runs. With
a GPU, a device map that puts the last layers on a second device (another GPU, else the CPU) keeps the same results.
"""

import contextlib
import copy
from pathlib import Path
import sys
import unittest
from unittest import mock

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "ThinkMorph"))
sys.path.insert(1, str(Path(__file__).resolve().parent))  # python -I leaves the script's directory out

from modeling.bagel import qwen2_navit  # noqa: E402
from modeling.bagel.qwen2_navit import (  # noqa: E402
    NaiveCache, PlannedCache, Qwen2Config, Qwen2ForCausalLM, _on_device,
)
from test_bagel_decode_cache import reference_varlen  # noqa: E402

a = torch.arange


class _Cuda(torch.Tensor):
    """A CPU tensor reporting is_cuda: forward_inference plans the update on the host. Its ops return plain tensors."""

    @property
    def is_cuda(self):
        return True

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        with torch._C.DisableTorchFunctionSubclass():
            return func(*args, **(kwargs or {}))


class _Other(NaiveCache):
    """A NaiveCache subclass: its updates keep the per-layer path."""


def _anywhere(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal):
    """The reference kernel for inputs on any device: computed on the CPU, returned on the query's device."""
    return reference_varlen(q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q.cpu(), cu_seqlens_k.cpu(), max_seqlen_q,
                            max_seqlen_k, causal).to(q.device)


def _update(query_lens, positions, query_indexes, key_values_lens, key_value_indexes, **kwargs):
    return dict(query_lens=query_lens, positions=positions, query_indexes=query_indexes,
                key_values_lens=key_values_lens, key_value_indexes=key_value_indexes, **kwargs)


APPENDED = _update([11], a(37, 48), a(37, 48), [37], a(37))
# name -> (context lengths, update, the plan's appended)
CASES = {
    "first update": ((), _update([37], a(37), a(37), [0], a(0)), True),
    "appended": ((37,), APPENDED, True),
    "two contexts": ((20, 17), _update([5, 6], torch.cat([a(20, 25), a(17, 23)]), torch.cat([a(20, 25), a(42, 48)]),
                                       [20, 17], torch.cat([a(20), a(25, 42)])), False),
    "query first": ((37,), _update([4], a(37, 41), a(4), [37], a(4, 41)), False),
    "image (vit)": ((37,), _update([9], torch.full((9,), 37), a(37, 46), [37], a(37), is_causal=False), True),
    "image (vae)": ((37,), _update([10], torch.full((10,), 37), a(37, 47), [37], a(37), is_causal=False, mode="gen",
                                   packed_text_indexes=torch.tensor([0, 9]), packed_vae_token_indexes=a(1, 9)), True),
    "draw step": ((37,), _update([10], torch.full((10,), 37), a(37, 47), [37], a(37), is_causal=False, mode="gen",
                                 packed_text_indexes=torch.tensor([0, 9]), packed_vae_token_indexes=a(1, 9),
                                 update_past_key_values=False), True),
    "no update": ((37,), _update([6], a(37, 43), a(37, 43), [37], a(37), update_past_key_values=False), True),
}


class ContextPlanTests(unittest.TestCase):
    LAYERS = 3

    @classmethod
    def setUpClass(cls):
        cls.kernel = qwen2_navit.flash_attn_varlen_func
        qwen2_navit.flash_attn_varlen_func = reference_varlen
        torch.manual_seed(0)
        config = Qwen2Config(
            vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=cls.LAYERS,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
            qk_norm=True, layer_module="Qwen2MoTDecoderLayer", freeze_und=False,
        )
        cls.model = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
        cls.model.init_moe()
        with torch.no_grad():  # init_moe copies the und weights: the vae tokens should take other ones
            for name, param in cls.model.named_parameters():
                if "moe_gen" in name:
                    param.add_(torch.randn_like(param) * 0.05)

    @classmethod
    def tearDownClass(cls):
        qwen2_navit.flash_attn_varlen_func = cls.kernel

    def update(self, cache, planned, query_lens, positions, query_indexes, key_values_lens, key_value_indexes, seed=2,
               model=None, **kwargs):
        """The update's hidden states; planned: the input reports is_cuda."""
        model = self.model if model is None else model
        tokens = torch.randint(0, 96, (sum(query_lens),), generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            sequence = model.model.embed_tokens(tokens)
            if planned:
                sequence = sequence.as_subclass(_Cuda)
            out = model.forward_inference(
                packed_query_sequence=sequence, query_lens=torch.tensor(query_lens),
                packed_query_position_ids=positions, packed_query_indexes=query_indexes, past_key_values=cache,
                key_values_lens=torch.tensor(key_values_lens), packed_key_value_indexes=key_value_indexes, **kwargs,
            )
        self.assertIs(out.past_key_values, cache)
        return out.packed_query_sequence

    def context(self, *lengths, dtype=None, model=None):
        """A NaiveCache holding contexts of these lengths, prefilled on the per-layer path."""
        cache = NaiveCache(self.LAYERS)
        if lengths:
            self.update(cache, False, list(lengths), torch.cat([a(n) for n in lengths]), a(sum(lengths)),
                        [0] * len(lengths), a(0), seed=1, model=model)
        if dtype is not None:
            for store in (cache.key_cache, cache.value_cache):
                for layer in store:
                    store[layer] = store[layer].to(dtype)
        return cache

    @contextlib.contextmanager
    def watch(self):
        """The (layer, appended) of each PlannedCache.attend call."""
        calls, attend = [], PlannedCache.attend

        def spy(plan, layer, *args, **kwargs):
            calls.append((layer, plan.appended))
            return attend(plan, layer, *args, **kwargs)

        with mock.patch.object(PlannedCache, "attend", spy):
            yield calls

    def test_a_planned_update_is_the_per_layer_one_bit_for_bit(self):
        for name, (lengths, update, appended) in CASES.items():
            with self.subTest(case=name):
                runs = []
                for planned in (False, True):
                    cache = self.context(*lengths)
                    before = (dict(cache.key_cache), dict(cache.value_cache))
                    with self.watch() as calls:
                        hidden = self.update(cache, planned, **update)
                    self.assertEqual(calls, [(layer, appended) for layer in range(self.LAYERS)] if planned else [])
                    if update.get("update_past_key_values") is False:
                        for store, kept in zip((cache.key_cache, cache.value_cache), before):
                            self.assertTrue(all(store[layer] is kept[layer] for layer in range(self.LAYERS)))
                    runs.append((hidden, cache))
                (plain, plain_cache), (fast, fast_cache) = runs
                self.assertEqual(fast.dtype, plain.dtype)
                self.assertTrue(torch.equal(fast, plain))
                for kind in ("key_cache", "value_cache"):
                    for layer in range(self.LAYERS):
                        x, y = getattr(plain_cache, kind)[layer], getattr(fast_cache, kind)[layer]
                        self.assertEqual((y.dtype, y.shape), (x.dtype, x.shape))
                        self.assertTrue(torch.equal(y, x), (kind, layer))

    def test_a_context_of_another_dtype_fails_as_on_the_per_layer_path(self):
        """The per-layer merge refuses a float32 context under a bf16 update; a concatenation would promote it."""
        errors = []
        for planned in (False, True):
            cache = self.context(37, dtype=torch.float32)
            with self.watch() as calls, self.assertRaises(RuntimeError) as caught:
                self.update(cache, planned, **APPENDED)
            self.assertEqual(calls, [(0, True)] if planned else [])
            errors.append(str(caught.exception))
        self.assertEqual(errors[1], errors[0])

    def test_only_a_plain_cache_and_a_cuda_input_are_planned(self):
        for name, planned, cache_type, plan, attends in (
                ("a CPU input", False, NaiveCache, True, 0),
                ("CONTEXT_PLAN off", True, NaiveCache, False, 0),
                ("a NaiveCache subclass", True, _Other, True, 0),
                ("planned", True, NaiveCache, True, self.LAYERS)):
            with self.subTest(case=name):
                source = self.context(37)
                cache = cache_type(self.LAYERS)
                cache.key_cache, cache.value_cache = source.key_cache, source.value_cache
                with mock.patch.object(qwen2_navit, "CONTEXT_PLAN", plan), self.watch() as calls:
                    self.update(cache, planned, **APPENDED)
                self.assertEqual(len(calls), attends)

    def test_fits_wants_a_plain_cache_and_1d_host_tensors(self):
        good = (torch.tensor([5]), torch.tensor([37]), a(37, 42), a(37))
        self.assertTrue(PlannedCache.fits(NaiveCache(self.LAYERS), *good))
        for cache in (_Other(self.LAYERS), None):
            self.assertFalse(PlannedCache.fits(cache, *good))
        for i, tensor in enumerate(good):
            for kind, bad in (("None", None), ("meta", tensor.to("meta")), ("2-D", tensor[None]),
                              ("list", tensor.tolist())):
                with self.subTest(argument=i, bad=kind):
                    args = list(good)
                    args[i] = bad
                    self.assertFalse(PlannedCache.fits(NaiveCache(self.LAYERS), *args))
        empty = torch.tensor([], dtype=torch.long)
        self.assertFalse(PlannedCache.fits(NaiveCache(self.LAYERS), empty, empty, a(0), a(0)))
        self.assertFalse(PlannedCache.fits(NaiveCache(self.LAYERS), torch.tensor([5, 6]), torch.tensor([37]),
                                           a(37, 48), a(37)))

    def test_the_plan(self):
        cpu = torch.device("cpu")
        update = CASES["two contexts"][1]
        cache = self.context(20, 17)
        plan = PlannedCache(cache, cpu, torch.tensor(update["query_lens"]), torch.tensor(update["key_values_lens"]),
                            update["query_indexes"], update["key_value_indexes"])
        self.assertEqual(plan.cu_seqlens_q.tolist(), [0, 5, 11])
        self.assertEqual(plan.cu_seqlens_k.tolist(), [0, 25, 48])
        self.assertEqual((plan.cu_seqlens_q.dtype, plan.cu_seqlens_k.dtype), (torch.int32, torch.int32))
        self.assertEqual((plan.max_seqlen_q, plan.max_seqlen_k, plan.query_total, plan.past_total, plan.total),
                         (6, 25, 11, 37, 48))
        self.assertFalse(plan.appended)
        self.assertIs(plan.key_cache, cache.key_cache)  # the update lands in the source cache
        self.assertIs(plan.value_cache, cache.value_cache)
        self.assertFalse(hasattr(plan, "to"))  # device hooks pass it through
        self.assertIs(plan.query_indexes, update["query_indexes"])  # already on the device: not copied
        self.assertIs(plan.key_value_indexes, update["key_value_indexes"])
        plan = PlannedCache(self.context(37), cpu, torch.tensor(APPENDED["query_lens"]),
                            torch.tensor(APPENDED["key_values_lens"]), APPENDED["query_indexes"],
                            APPENDED["key_value_indexes"])
        self.assertTrue(plan.appended)
        tensor = a(3)
        self.assertIsNone(_on_device(None, cpu))
        self.assertIs(_on_device(tensor, tensor.device), tensor)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_a_split_device_map_keeps_the_per_layer_results(self):
        """Hooked as accelerate's dispatch_model hooks a device map that puts the last layers on a second device,
        only the first device's layer attends through the plan, an update's results are the per-layer path's bit for
        bit, and the 'gen' tail moves the planned indexes to the last layer's device (without _beside it fails)."""
        from accelerate.hooks import attach_align_device_hook_on_blocks

        first = torch.device("cuda", 0)
        second = torch.device("cuda", 1) if torch.cuda.device_count() > 1 else torch.device("cpu")
        model = copy.deepcopy(self.model)
        self.assertEqual({name for name, _ in model.model.named_children()},
                         {"embed_tokens", "layers", "norm", "norm_moe_gen", "rotary_emb"})
        devices = {"model.embed_tokens": first, "model.layers.0": first, "lm_head": first}
        devices.update({f"model.layers.{layer}": second for layer in range(1, self.LAYERS)})
        devices.update({f"model.{name}": second for name in ("norm", "norm_moe_gen", "rotary_emb")})
        attach_align_device_hook_on_blocks(model, execution_device={**devices, "": first},
                                           offload={name: False for name in devices})
        with mock.patch.object(qwen2_navit, "flash_attn_varlen_func", _anywhere):
            for name, (lengths, update, appended) in CASES.items():
                with self.subTest(case=name):
                    runs = []
                    for plan in (False, True):
                        with mock.patch.object(qwen2_navit, "CONTEXT_PLAN", plan):
                            cache = self.context(*lengths, model=model)
                            with self.watch() as calls:
                                hidden = self.update(cache, False, model=model, **update)
                        self.assertEqual(calls, [(0, appended)] if plan else [])
                        runs.append((hidden, cache))
                    (plain, plain_cache), (fast, fast_cache) = runs
                    self.assertEqual((plain.device, fast.device), (second, second))
                    self.assertTrue(torch.equal(fast, plain))
                    for kind in ("key_cache", "value_cache"):
                        for layer in range(self.LAYERS):
                            x, y = getattr(plain_cache, kind)[layer], getattr(fast_cache, kind)[layer]
                            device = first if layer == 0 else second
                            self.assertEqual((y.dtype, y.shape, y.device), (x.dtype, x.shape, device))
                            self.assertEqual(x.device, device)
                            self.assertTrue(torch.equal(y, x), (kind, layer))
                    if update.get("mode") == "gen":
                        with mock.patch.object(qwen2_navit, "CONTEXT_PLAN", True), \
                                mock.patch.object(qwen2_navit, "_beside", lambda index, tensor: index), \
                                self.assertRaises((IndexError, RuntimeError)):
                            self.update(self.context(*lengths, model=model), False, model=model, **update)


if __name__ == "__main__":
    unittest.main()
