"""Bagel.generate_text: the DecodeCache path decodes the same tokens as the packed
NaiveCache path, and ids past the tokenizer are cut off before sampling.

Runs on CPU with a tiny MoT language model; flash-attn's varlen kernel is
replaced by a per-sequence reference (bottom-right causal, grouped KV heads).
"""

import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

import torch

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "ThinkMorph"))

from modeling.bagel import qwen2_navit  # noqa: E402
from modeling.bagel.bagel import Bagel, _truncate  # noqa: E402
from modeling.bagel.qwen2_navit import DecodeCache, NaiveCache, Qwen2Config, Qwen2ForCausalLM  # noqa: E402


def reference_varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, causal):
    cu_q, cu_k = cu_seqlens_q.tolist(), cu_seqlens_k.tolist()
    assert max_seqlen_q == max(b - a for a, b in zip(cu_q, cu_q[1:]))
    assert max_seqlen_k == max(b - a for a, b in zip(cu_k, cu_k[1:]))
    out = []
    for i in range(len(cu_q) - 1):
        qi = q[cu_q[i]:cu_q[i + 1]].float()
        ki = k[cu_k[i]:cu_k[i + 1]].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        vi = v[cu_k[i]:cu_k[i + 1]].float().repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        scores = torch.einsum("qhd,khd->hqk", qi, ki) / qi.shape[-1] ** 0.5
        if causal:
            nq, nk = qi.shape[0], ki.shape[0]
            allowed = torch.arange(nk)[None, :] <= torch.arange(nq)[:, None] + (nk - nq)
            scores = scores.masked_fill(~allowed, float("-inf"))
        out.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vi).to(q.dtype))
    return torch.cat(out)


class DecodeCacheTests(unittest.TestCase):
    VOCAB = 96

    @classmethod
    def setUpClass(cls):
        qwen2_navit.flash_attn_varlen_func = reference_varlen
        torch.manual_seed(0)
        config = Qwen2Config(
            vocab_size=cls.VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
            qk_norm=True, layer_module="Qwen2MoTDecoderLayer", freeze_und=False,
        )
        model = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
        model.init_moe()
        with torch.no_grad():  # an untied head whose samples vary from token to token
            model.lm_head.weight.normal_(0, 0.08)
        cls.bagel = SimpleNamespace(language_model=model, use_moe=True)
        for name in ("generate_text", "_generate_text_single"):
            setattr(cls.bagel, name, getattr(Bagel, name).__get__(cls.bagel))

    def prefill(self, length=37):
        model = self.bagel.language_model
        tokens = torch.randint(0, self.VOCAB, (length,), generator=torch.Generator().manual_seed(1))
        cache = NaiveCache(model.config.num_hidden_layers)
        with torch.no_grad():
            model.forward_inference(
                packed_query_sequence=model.model.embed_tokens(tokens),
                query_lens=torch.tensor([length]), packed_query_position_ids=torch.arange(length),
                packed_query_indexes=torch.arange(length), past_key_values=cache,
                key_values_lens=torch.tensor([0]), packed_key_value_indexes=torch.arange(0),
                update_past_key_values=True, is_causal=True, mode="und",
            )
        return cache, length

    def decode(self, fast, seed, **kwargs):
        cache, length = self.prefill()
        before = [t.clone() for t in cache.key_cache.values()]
        os.environ["BAGEL_FAST_DECODE"] = "1" if fast else "0"
        try:
            torch.manual_seed(seed)
            out = self.bagel.generate_text(
                past_key_values=cache, packed_key_value_indexes=torch.arange(length),
                key_values_lens=torch.tensor([length], dtype=torch.int),
                packed_start_tokens=torch.tensor([3]), packed_query_position_ids=torch.tensor([length]),
                max_length=kwargs.pop("max_length", 40), end_token_id=kwargs.pop("end_token_id", None),
                **kwargs,
            )
        finally:
            os.environ.pop("BAGEL_FAST_DECODE", None)
        # Both paths leave the caller's prefilled cache as it was (gen_text
        # passes its context's cache without copying it).
        for old, new in zip(before, cache.key_cache.values()):
            self.assertTrue(torch.equal(old, new))
        return out[:, 0].tolist()

    def test_fast_path_matches_packed_path(self):
        for seed in range(4):
            for kwargs in (dict(do_sample=True, temperature=1.0), dict(do_sample=False),
                           dict(do_sample=True, temperature=0.7, greedy_token_spans=[([5], [6])],
                                forbidden_token_sequences=[[7], [8, 9]]),
                           dict(do_sample=True, temperature=1.0, top_p=0.7),
                           dict(do_sample=True, temperature=1.0, top_k=5),
                           dict(do_sample=True, temperature=1.0, top_k=5, top_p=0.7)):
                with self.subTest(seed=seed, **{k: str(v) for k, v in kwargs.items()}):
                    self.assertEqual(self.decode(True, seed, **dict(kwargs)), self.decode(False, seed, **dict(kwargs)))

    def test_top_p_one_is_the_whole_distribution(self):
        for fast in (True, False):
            self.assertEqual(self.decode(fast, 3, do_sample=True), self.decode(fast, 3, do_sample=True, top_p=1.0))

    def test_tiny_top_p_or_top_k_one_keeps_only_the_most_likely_token(self):
        for fast in (True, False):
            greedy = self.decode(fast, 0, do_sample=False)
            for seed in range(3):
                self.assertEqual(self.decode(fast, seed, do_sample=True, top_p=1e-6), greedy)
                self.assertEqual(self.decode(fast, seed, do_sample=True, top_k=1), greedy)

    def test_top_p_changes_the_draws(self):
        free = [self.decode(True, seed, do_sample=True) for seed in range(4)]
        nucleus = [self.decode(True, seed, do_sample=True, top_p=0.5) for seed in range(4)]
        self.assertNotEqual(free, nucleus)
        top_k = [self.decode(True, seed, do_sample=True, top_k=3) for seed in range(4)]
        self.assertNotEqual(free, top_k)

    def test_top_p_outside_zero_one_is_rejected(self):
        for top_p in (0.0, -0.1, 1.5):
            with self.subTest(top_p=top_p), self.assertRaises(ValueError):
                self.decode(True, 0, do_sample=True, top_p=top_p)
        with self.assertRaises(ValueError):
            self.decode(True, 0, do_sample=True, top_k=-1)

    def test_stop_reason_is_recorded(self):
        for fast in (True, False):
            free = self.decode(fast, 0, do_sample=True, max_length=30)
            self.assertEqual(self.bagel.last_text_stop, "length")
            self.assertEqual(len(free), 30)
            stop = free[5]
            stopped = self.decode(fast, 0, do_sample=True, max_length=30, end_token_id=stop)
            self.assertEqual(self.bagel.last_text_stop, "eos")
            self.assertLess(len(stopped), 30)

    def test_end_token_stops_without_being_returned(self):
        free = self.decode(True, 0, do_sample=True)
        stop = free[5]
        tokens = self.decode(True, 0, do_sample=True, end_token_id=stop)
        self.assertEqual(tokens, free[:free.index(stop, 1)] if stop in free[1:] else free)
        self.assertEqual(tokens, self.decode(False, 0, do_sample=True, end_token_id=stop))

    def test_ids_past_the_tokenizer_are_cut_off_before_sampling(self):
        limit = 80  # ids 80..95 play the padded LM-head rows
        model = self.bagel.language_model
        full_head = model.lm_head
        valid_head = torch.nn.Linear(full_head.in_features, limit, bias=False).to(full_head.weight.dtype)
        with torch.no_grad():
            valid_head.weight.copy_(full_head.weight[:limit])
        hits = 0
        for fast in (True, False):
            for seed in range(6):
                for kwargs in (dict(do_sample=True), dict(do_sample=True, top_k=5), dict(do_sample=False)):
                    with self.subTest(fast=fast, seed=seed, **{k: str(v) for k, v in kwargs.items()}):
                        limited = self.decode(fast, seed, max_length=60, valid_vocab_size=limit, **dict(kwargs))
                        self.assertTrue(all(t < limit for t in limited[1:]))
                        # Cutting the logits is sampling from a head without the
                        # padded rows: the same draws, step for step.
                        model.lm_head = valid_head
                        try:
                            self.assertEqual(limited, self.decode(fast, seed, max_length=60, **dict(kwargs)))
                        finally:
                            model.lm_head = full_head
                hits += any(t >= limit for t in self.decode(fast, seed, do_sample=True, max_length=60))
        self.assertGreater(hits, 0, "the fixture never drew a padded id without the cut; the cut went untested")

    def test_runaway_stop_ends_text_drawn_from_a_flat_tail(self):
        # The fixture's head is nearly flat (every id about 1/96), so each draw
        # is "improbable" against a 0.5 threshold and decoding stops once 5 of
        # the last 8 were.
        for fast in (True, False):
            for seed in range(3):
                free = self.decode(fast, seed, do_sample=True, max_length=40)
                stopped = self.decode(fast, seed, do_sample=True, max_length=40,
                                      runaway_window=8, runaway_count=5, runaway_prob=0.5)
                self.assertEqual(self.bagel.last_text_stop, "runaway")
                # The start token and four draws; the fifth tripped the stop.
                self.assertEqual(stopped, free[:5])
                never = self.decode(fast, seed, do_sample=True, max_length=40,
                                    runaway_window=8, runaway_count=5, runaway_prob=1e-9)
                self.assertEqual(never, free)
                self.assertEqual(self.bagel.last_text_stop, "length")
        # Greedy decoding has no draws to judge.
        greedy = self.decode(True, 0, do_sample=False, runaway_window=8, runaway_count=5, runaway_prob=0.5)
        self.assertEqual(greedy, self.decode(True, 0, do_sample=False))
        for bad in (dict(runaway_window=8, runaway_count=9, runaway_prob=0.5),
                    dict(runaway_window=8, runaway_count=0, runaway_prob=0.5),
                    dict(runaway_window=8, runaway_count=5, runaway_prob=1.0)):
            with self.subTest(**{k: str(v) for k, v in bad.items()}), self.assertRaises(ValueError):
                self.decode(True, 0, do_sample=True, **bad)

    def test_nucleus_keeps_the_smallest_set_reaching_top_p(self):
        # Exact in binary: mass ranked above each id is 0, 0.5, 0.8125, 0.9375.
        probs = torch.tensor([[0.125, 0.5, 0.0625, 0.3125]])
        self.assertEqual(_truncate(probs, 0, 0.9).tolist(), [[0.125, 0.5, 0.0, 0.3125]])
        self.assertEqual(_truncate(probs, 0, 0.8125).tolist(), [[0.0, 0.5, 0.0, 0.3125]])
        self.assertEqual(_truncate(probs, 0, 0.82).tolist(), [[0.125, 0.5, 0.0, 0.3125]])
        self.assertEqual(_truncate(probs, 0, 0.2).tolist(), [[0.0, 0.5, 0.0, 0.0]])
        self.assertIs(_truncate(probs, 0, 1.0), probs)

    def test_top_k_keeps_the_most_likely_and_top_p_applies_within_them(self):
        probs = torch.tensor([[0.125, 0.5, 0.0625, 0.3125]])
        self.assertEqual(_truncate(probs, 2, 1.0).tolist(), [[0.0, 0.5, 0.0, 0.3125]])
        self.assertEqual(_truncate(probs, 3, 1.0).tolist(), [[0.125, 0.5, 0.0, 0.3125]])
        self.assertEqual(_truncate(probs, 9, 1.0).tolist(), probs.tolist())
        # Within the top 2 (mass 0.8125) the first id holds 0.5 / 0.8125 = 0.615.
        self.assertEqual(_truncate(probs, 2, 0.6).tolist(), [[0.0, 0.5, 0.0, 0.0]])
        self.assertEqual(_truncate(probs, 2, 0.62).tolist(), [[0.0, 0.5, 0.0, 0.3125]])

    def test_decode_cache_rejects_overflow_and_multi_token_steps(self):
        cache, length = self.prefill(5)
        decode = DecodeCache(cache, capacity=6)
        k = cache.key_cache[0][:1]
        q = torch.zeros(1, 4, k.shape[-1], dtype=k.dtype)
        decode.attend(0, q, k, k, True, True)
        decode.advance()
        with self.assertRaises(ValueError):
            decode.attend(0, q, k, k, True, True)
        with self.assertRaises(ValueError):
            DecodeCache(cache, capacity=5)
        with self.assertRaises(ValueError):
            DecodeCache(cache, capacity=9).attend(0, q.repeat(2, 1, 1), k.repeat(2, 1, 1), k.repeat(2, 1, 1), True, True)


if __name__ == "__main__":
    unittest.main()
