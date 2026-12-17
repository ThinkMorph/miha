"""Jigsaw 10-06 tool observations (DetectBlackArea / InsertImage / RearrangeTiles) for evaluation.

The jigsaw_sft_1006_expanded corpus stores every observation as one compact JSON object

    <tool_result>{"id":"call_001","name":"DetectBlackArea","status":"success",
                  "bounding_boxes":["[0, 106, 166, 222]"],"message":"Found 1 black areas","error_code":0}</tool_result>

with exactly the fields id, name, status, [bounding_boxes,] message, error_code, in that order (6,546 tool results of
the tool_only and tool_generation_switch pools, 2026-10-07). The offline workers also return execution_time (and
tool_reward / edited_image, which the inferencer drops); the model never saw those, so the observation is rebuilt
from the corpus fields. Failures keep status, message and error_code.
"""

from __future__ import annotations


def jigsaw_observation_payload(call: dict, tool_response) -> dict:
    """The <tool_result> payload in the corpus layout; worker bookkeeping never reaches the model."""
    payload = {"id": call.get("call_id", "call_unknown"), "name": call.get("API_name", "unknown")}
    if not isinstance(tool_response, dict):
        payload["result"] = tool_response
        return payload
    payload["status"] = tool_response.get("status", "failed")
    if "bounding_boxes" in tool_response:
        payload["bounding_boxes"] = tool_response["bounding_boxes"]
    # ToolManager reports an unknown or failed tool as {"text": ..., "error_code": 1}.
    message = tool_response.get("message", tool_response.get("text"))
    if message is not None:
        payload["message"] = message
    # The inferencer's own failure for an unparsable call lists the images a call may name.
    if "available_images" in tool_response:
        payload["available_images"] = tool_response["available_images"]
    payload["error_code"] = tool_response.get("error_code", 1)
    return payload
