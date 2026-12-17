"""Turn a finished AdaEval item into the SFT segments of its trajectory and the tokens GRPO trains on."""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from PIL import Image

GENERATION_ERROR = "GENERATION_ERROR"


def png_bytes(image: Any) -> bytes:
    """PNG bytes of a PIL image, a base64 string (AdaReasoner tool images) or raw bytes."""
    if isinstance(image, (bytes, bytearray)):
        return bytes(image)
    if isinstance(image, str):
        payload = image.split(",", 1)[1] if image.startswith("data:") else image
        image = Image.open(io.BytesIO(base64.b64decode(payload)))
    # 11-03: a question image carries the store's own bytes (PNG or JPEG) of the same RGB pixels (engine._item); anything else
    # is saved at compression level 1: lossless either way, where level 6 took ~4.6 s per 20-MP Visual Search
    # image, on the rollout's critical path for every sample.
    cached = getattr(image, "rl_png_bytes", None)
    if cached is not None:
        return cached
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


@dataclass
class Trajectory:
    """One rollout: SFT segments for the replay, and the scored tokens with their rollout log-probs."""

    segments: List[Dict[str, Any]]
    tokens: List[int] = field(default_factory=list)
    rollout_logps: List[float] = field(default_factory=list)
    loss_mask: List[int] = field(default_factory=list)
    final_text: str = ""
    status: str = "completed"  # completed | truncated | failed
    truncated_reason: str = ""  # truncated: context_budget | token_budget | runaway (ThinkMorphBagel rl_truncated)
    retokenize_mismatches: int = 0  # assistant turns whose drawn ids are not the re-encoding of their text
    retokenize_examples: List[Dict[str, Any]] = field(default_factory=list)
    num_assistant_segments: int = 0
    num_tool_observations: int = 0
    num_generated_images: int = 0


def trajectory_from_conversation(
    conversation: List[Dict[str, Any]],
    *,
    final_text: str,
    eos_token_id: int,
    tokenizer: Any,
    truncated: Optional[str] = None,
) -> Trajectory:
    """Map an AdaEval conversation to SFT segment types, with each assistant turn's sampled tokens.

    The conversation is system text, the question's images and text, then the rounds: assistant text
    (with the ``rl_record`` the decoder attached: sampled ids incl. a final <|im_end|> when it stopped
    on it, their log-probs and the stop reason), images the model drew, and the harness's replies
    (tool results, continuation prompts) as user text / images. Scored tokens are each assistant
    turn's ids then <|im_end|>; the <|im_end|> of a turn cut at a token budget was never sampled, so its
    loss mask is 0. A turn without a record (a GENERATION_ERROR placeholder) fails the trajectory.
    """
    traj = Trajectory(segments=[], final_text=final_text)
    seen_assistant = False
    failed = False
    for entry in conversation:
        role, kind, content = entry.get("role"), entry.get("type"), entry.get("content")
        if role == "system":
            traj.segments.append({"type": "system_text", "text": content})
        elif role == "assistant" and kind == "text":
            seen_assistant = True
            record = entry.get("rl_record")
            if record is None or GENERATION_ERROR in str(content):
                # A placeholder the harness wrote: keep it in the sequence (later turns saw it) with its
                # tokens masked, so every trajectory still replays through one forward and backward.
                failed = True
                ids = tokenizer.encode(str(content))
                traj.segments.append({"type": "assistant_text", "text": str(content), "token_ids": ids})
                traj.tokens.extend(ids + [eos_token_id])
                traj.rollout_logps.extend([0.0] * (len(ids) + 1))
                traj.loss_mask.extend([0] * (len(ids) + 1))
                continue
            ids = list(record["tokens"])
            logps = list(record["logps"])
            ended = bool(ids) and ids[-1] == eos_token_id
            if ended:
                ids, eos_logp = ids[:-1], logps[-1]
                logps = logps[:-1]
            else:
                eos_logp = 0.0
            traj.segments.append({"type": "assistant_text", "text": content, "token_ids": ids})
            traj.tokens.extend(ids + [eos_token_id])
            traj.rollout_logps.extend(logps + [eos_logp])
            traj.loss_mask.extend([1] * len(ids) + [1 if ended else 0])
            traj.num_assistant_segments += 1
            # Diagnostic only: the rollout's later contexts and the replay both use the drawn ids
            # (ThinkMorphBagel._context_text), so a turn whose text re-encodes differently changes nothing.
            canonical = tokenizer.encode(content)
            if canonical != ids:
                traj.retokenize_mismatches += 1
                if len(traj.retokenize_examples) < 2:
                    at = next((i for i, (a, b) in enumerate(zip(ids, canonical)) if a != b), min(len(ids), len(canonical)))
                    traj.retokenize_examples.append({
                        "stop": record.get("stop"),
                        "drawn": tokenizer.convert_ids_to_tokens(ids[at:at + 3]),
                        "re_encoded": tokenizer.convert_ids_to_tokens(canonical[at:at + 3]),
                    })
        elif kind == "generated_image":
            traj.segments.append({"type": "generated_image_context", "image": png_bytes(content)})
            traj.num_generated_images += 1
        elif not seen_assistant:
            if kind == "image":
                traj.segments.append({"type": "input_image", "image": png_bytes(content)})
            else:
                traj.segments.append({"type": "user_text", "text": content})
        else:
            if kind == "image":
                traj.segments.append({"type": "environment", "image": png_bytes(content)})
            else:
                traj.segments.append({"type": "environment", "text": content})
                if "<tool_result>" in str(content) or "tool_response_from" in str(content):
                    traj.num_tool_observations += 1
    if failed or not traj.tokens:
        traj.status = "failed"
        traj.final_text = ""
        traj.loss_mask = [0] * len(traj.tokens)
    elif truncated:
        traj.status = "truncated"
        traj.truncated_reason = str(truncated)
    return traj


__all__ = ["GENERATION_ERROR", "Trajectory", "png_bytes", "trajectory_from_conversation"]
