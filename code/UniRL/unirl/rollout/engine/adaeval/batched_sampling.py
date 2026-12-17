"""Batched token sampling for BAGEL's BatchTextDecoder (11-03, opt-in: rollout.batched_sampling).

BatchTextDecoder.step samples row by row in Python: per row a softmax, a multinomial on the row's own generator, a
log-softmax for the record and a few small ops, so a step over 32 rows launches a few hundred tiny kernels on top of
the forward pass, and RL decoding is launch-bound (11-03 profile). Inference engines sample the whole batch at once
(vLLM's Sampler, SGLang / FlashInfer sampling kernels); this does the same for the rows that sample plainly
(do_sample, top_k 0, top_p 1, no forbidden sequences, outside a greedy span), which is every RL row outside a forced
final answer: one log-softmax, one cumulative sum and one search for all of them (per vocabulary cut). Other rows take
BatchTextDecoder's own per-row path, unchanged.

The draw: inverse-CDF sampling with one uniform per token, taken from the row's own random stream in blocks of 256
(one launch per row per 256 tokens). It draws from softmax(logits / T), as BatchTextDecoder's torch.multinomial
does, to rounding (float32 probabilities summed in float64), but not the same token for the same seed: a row decoded
this way draws other tokens than BatchTextDecoder does, so evaluation (which compares against earlier runs) keeps the
original decoder. Recorded log-probs are the log-softmax of the logits divided by the temperature, as BatchTextDecoder
records them.

11-04: a row samples among its first valid_vocab_size logits, as BatchTextDecoder does. Until 11-04 a vocabulary cut
kept a row on the per-row path, and every RL row has one (valid_vocab_size = len(tokenizer)), so the switch sampled
nothing together. With the decoder's fast_decode set (ThinkMorph fast_decode.py) a step runs fast_decode's forward
pass and reads every row's draw in its one host wait. Also 11-04: the draw takes the first token with mass whose
cumulative probability reaches the target, not a binary search of the cumulative sum, which drew a token without mass
when the scan's rounding stepped the sum there (or the uniform was 0); the uniforms and the sum are float64 (a float32
sum near one moves in steps of 6e-8, so a token with less mass after the likely ones was drawn with a multiple of 6e-8,
often never); the sum is scanned in chunks of 256 tokens and one row as two (torch scans a whole row with one block of
threads, 0.3 ms a step for 151,665 tokens, and a single row with CUB, whose float sums change from run to run); and
NaN or infinite logits stop the run with torch.multinomial's device assert instead of drawing token 0.
"""

from __future__ import annotations

from typing import Any, List

import torch

_BLOCK = 256
_CHUNK = 256


def _uniforms(row: Any, device: torch.device) -> torch.Tensor:
    """The next uniform of the row's stream (a 0-dim view into a block drawn at once)."""
    block = getattr(row, "_uniform_block", None)
    used = getattr(row, "_uniform_used", _BLOCK)
    if block is None or used >= _BLOCK or block.device != device:
        block = torch.rand(_BLOCK, generator=row.sampling_generator(device), device=device, dtype=torch.float64)
        row._uniform_block, used = block, 0
    row._uniform_used = used + 1
    return block[used]


def _plain(row: Any) -> bool:
    return (row.do_sample and not row.greedy and row.top_k <= 0 and row.top_p >= 1.0
            and not row.forbidden_token_sequences)


def _groups(rows: List[Any], plain: List[int]):
    """(valid_vocab_size, indices) of the plain rows, one group per vocabulary cut (None: the whole head)."""
    groups = {}
    for i in plain:
        groups.setdefault(rows[i].valid_vocab_size, []).append(i)
    return groups.items()


def _cumulative(probs: torch.Tensor) -> torch.Tensor:
    """Float64 running sums of the rows of probs [B, V], scanned 256 tokens at a time."""
    rows, vocab = probs.shape
    chunks = -(-vocab // _CHUNK)
    # torch scans a whole row with one block of threads (0.3 ms for 151,665 tokens), and a single row with CUB, whose
    # float sums change from run to run: chunks of 256 tokens, and one row as two.
    padded = probs.new_zeros(max(rows, 2), chunks * _CHUNK, dtype=torch.float64)
    padded[:, :vocab] = probs
    local = padded.view(-1, chunks, _CHUNK).cumsum(dim=-1)
    before = torch.nn.functional.pad(local[:, :-1, -1], (1, 0)).cumsum(dim=-1)  # the sums of the chunks before
    return (local + before.unsqueeze(-1)).view(padded.shape[0], -1)[:rows, :vocab]


def sample_rows(logits: torch.Tensor, temperatures: torch.Tensor, uniforms: torch.Tensor):
    """(tokens, log-probs, probs of the tokens) of one draw per row of logits [B, V] by inverse CDF."""
    # Times the reciprocal: CUDA divides by a Python float (BatchTextDecoder's temperature) that way.
    logp = torch.log_softmax(logits.float() * temperatures.reciprocal().unsqueeze(1), dim=-1)
    probs = logp.exp()
    # In float64, as the uniforms: a float32 sum near one moves in steps of 6e-8, more than many tokens' mass.
    cdf = _cumulative(probs)
    # Tokens without mass never count: the scan's rounding can step the sum at one (a search would land there).
    cdf.masked_fill_(probs == 0, -1.0)
    total = cdf.amax(dim=-1)
    # NaN or infinite logits: torch.multinomial's assert (BatchTextDecoder's draw) rather than token 0.
    torch._assert_async(torch.isfinite(total).all(), "probability tensor contains either `inf`, `nan` or element < 0")
    tokens = (cdf >= (uniforms * total).unsqueeze(1)).byte().argmax(dim=-1)  # the first token reaching the target
    picked = logp.gather(1, tokens.unsqueeze(1)).squeeze(1)
    return tokens, picked, picked.exp()


def make_class(base: type) -> type:
    """A BatchTextDecoder subclass whose step samples plain rows together."""
    from modeling.bagel import bagel as bagel_module

    class BatchedSamplingTextDecoder(base):
        @torch.no_grad()
        def step(self):
            if not self.rows:
                return []
            rows = list(self.rows.values())
            for row in rows:
                row.history.append(row.token)
                row.greedy = bagel_module._greedy_span_state(row.history, row.greedy, row.greedy_token_spans)
            if getattr(self, "fast_decode", None) is not None and self.device.type == "cuda":
                return self._step_fast_batched(rows)
            self.cache.select([row.slot for row in rows])
            tokens = torch.tensor([row.token for row in rows], dtype=torch.long, device=self.device)
            positions = torch.tensor([row.position for row in rows], dtype=torch.long, device=self.device)
            language_model = self.model.language_model
            output = language_model.forward_inference(
                packed_query_sequence=language_model.model.embed_tokens(tokens),
                query_lens=torch.ones_like(tokens),
                packed_query_position_ids=positions,
                packed_query_indexes=positions,
                past_key_values=self.cache,
                key_values_lens=positions,
                packed_key_value_indexes=None,
                update_past_key_values=True,
                is_causal=True,
                **({"mode": "und"} if self.model.use_moe else {}),
            )
            self.cache.advance()
            logits = language_model.lm_head(output.packed_query_sequence)

            plain = [i for i, row in enumerate(rows) if _plain(row)]
            plain_set = set(plain)
            token_t = torch.zeros(len(rows), dtype=torch.long, device=logits.device)
            logp_t = torch.zeros(len(rows), dtype=torch.float32, device=logits.device)
            low_t = torch.zeros(len(rows), dtype=torch.bool, device=logits.device)
            if plain:
                for size, group in _groups(rows, plain):
                    index = torch.tensor(group, dtype=torch.long, device=logits.device)
                    temps = torch.tensor([rows[i].temperature for i in group], dtype=torch.float32,
                                         device=logits.device)
                    uniforms = torch.stack([_uniforms(rows[i], logits.device) for i in group])
                    drawn, drawn_logp, drawn_p = sample_rows(logits.index_select(0, index)[:, :size], temps, uniforms)
                    thresholds = torch.tensor([rows[i].runaway[2] if rows[i].runaway else -1.0 for i in group],
                                              dtype=torch.float32, device=logits.device)
                    token_t.index_copy_(0, index, drawn)
                    logp_t.index_copy_(0, index, drawn_logp)
                    low_t.index_copy_(0, index, drawn_p < thresholds)
            for i, row in enumerate(rows):
                if i in plain_set:
                    continue
                # BatchTextDecoder's own per-row draw.
                pred_logits = logits[i:i + 1]
                if row.valid_vocab_size is not None:
                    pred_logits = pred_logits[..., :row.valid_vocab_size]
                bagel_module._mask_forbidden(pred_logits, [row.history], row.forbidden_token_sequences)
                if row.do_sample and not row.greedy:
                    probs = bagel_module._truncate(torch.nn.functional.softmax(pred_logits / row.temperature, dim=-1),
                                                   row.top_k, row.top_p)
                    token = torch.multinomial(probs, num_samples=1,
                                              generator=row.sampling_generator(probs.device)).squeeze(1)
                    if row.runaway:
                        low_t[i] = probs[0, token[0]] < row.runaway[2]
                    if row.top_k == 0 and row.top_p >= 1.0:
                        logp = torch.log_softmax(pred_logits.float() / row.temperature, dim=-1)[0, token[0]]
                    else:
                        kept = probs.float()
                        logp = torch.log(kept[0, token[0]] / kept.sum())
                    logp_t[i] = logp
                else:
                    token = torch.argmax(pred_logits, dim=-1)
                token_t[i] = token[0]
            picks: List[List[Any]] = torch.stack([token_t, low_t.long()], dim=1).tolist()  # the step's host sync
            draw_logps = logp_t.tolist() if self.record else [None] * len(rows)

            finished = []
            for row, (token, low), logp in zip(rows, picks, draw_logps):
                row.token = token
                row.position += 1
                row.steps += 1
                if self.record:
                    row.sampled.append(token)
                    row.logps.append(logp)
                stop = None
                if row.end_token_id is not None and token == row.end_token_id:
                    stop = "eos"
                elif row.runaway and not row.greedy:
                    row.low_draws.append(bool(low))
                    if sum(row.low_draws) >= row.runaway[1]:
                        stop = "runaway"
                if stop is None and row.steps >= row.max_length:
                    stop = "length"
                if stop is not None:
                    if row.generator is not None:
                        row.rng.store(row.generator)
                    self.remove(row.key)
                    if self.record:
                        self.records[row.key] = {"tokens": row.sampled, "logps": row.logps, "stop": stop}
                    finished.append((row.key, row.history, stop))
            return finished

        def _step_fast_batched(self, rows):
            """step() on the fast_decode pass: plain rows drawn together, the others per row, one host wait for all."""
            logits = self._fast_logits(rows)
            draws = [None] * len(rows)
            for size, group in _groups(rows, [i for i, row in enumerate(rows) if _plain(row)]):
                # Through pinned memory: a device copy of a list waits on the device.
                index = torch.tensor(group, dtype=torch.long, pin_memory=True).to(logits.device, non_blocking=True)
                host = torch.tensor([[rows[i].temperature for i in group],
                                     [rows[i].runaway[2] if rows[i].runaway else -1.0 for i in group]],
                                    dtype=torch.float32, pin_memory=True).to(logits.device, non_blocking=True)
                uniforms = torch.stack([_uniforms(rows[i], logits.device) for i in group])
                drawn, drawn_logp, drawn_p = sample_rows(logits.index_select(0, index)[:, :size], host[0], uniforms)
                low = drawn_p < host[1]
                for j, i in enumerate(group):
                    draws[i] = (drawn[j:j + 1], low[j:j + 1] if rows[i].runaway else None,
                                drawn_logp[j:j + 1] if self.record else None)
            for i, row in enumerate(rows):
                if draws[i] is None:
                    draws[i] = self._fast_draw(row, logits[i:i + 1])
            return self._fast_finish(rows, draws)

    return BatchedSamplingTextDecoder


_CLASSES = {}


def use_batched_sampling(text_decoder: Any) -> Any:
    """Switch an InterleaveInferencer TextDecoder's BatchTextDecoder to batched sampling (in place)."""
    inner = text_decoder.decoder
    base = type(inner)
    if base not in _CLASSES:
        _CLASSES[base] = make_class(base)
    inner.__class__ = _CLASSES[base]
    return text_decoder


__all__ = ["sample_rows", "use_batched_sampling"]
