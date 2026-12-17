'''
Adapted tool interface
Implemented indexing using img_1
But round should only use one tool
'''

import os
import torch
from torch.utils.data import DataLoader,Dataset
from accelerate import Accelerator
import requests
import ast
import re
import copy
import json
import time

from typing import List, Optional, Tuple, Type, TypeVar, Union

from tool_server.utils.debug import remote_breakpoint
from ..models.abstract_model import tp_model
from .dynamic_batch_manager import DynamicBatchManager
from ..utils.utils import *
from ..utils.log_utils import get_logger
from ..utils.route_prompts import (
    continuation_prompt,
    tool_call_not_executed_message,
)
from ..utils.route_retry import trajectory_route
from ...tool_workers.tool_manager.base_manager_randomize import ToolManager
import torch.distributed as dist
from dataclasses import asdict
from PIL import Image
import io
import base64


logger = get_logger(__name__)

class BaseToolInferencer(object):
    """
    Base tool inferencer class
    Used to manage the base class for tool interaction during model inference
    """
    def __init__(
        self,
        tp_model: tp_model = None,  # Text-image processing model
        # dataset: Dataset = None,
        batch_size: int = 1,  # Batch size
        model_mode: str = "general",  # Model mode, supports general and llava_plus
        max_rounds: int = 3,  # Maximum conversation rounds
        stop_token: str = "<stop>",  # Stop token
        controller_addr: str = None,  # Controller address
        if_use_tool: bool = True,  # Whether to use tools
        if_randomize_tool: bool = False,
        min_image_size: int = 30,  # Minimum image size
        max_image_size: int = 9000,  # Maximum image size (for ratio limits when resizing images)
        max_ratio = 150,  # Maximum ratio (for ratio limits when resizing images)
        unlimited_tool_calls: bool = False,
        rl_mode: bool = False,
    ):
        # rl_mode: an RL rollout inside a training worker (UniRL's AdaEval engine). The worker owns the
        # model, its device and the process group, and hands each worker its own questions, so there is
        # no Accelerator, no data sharding, no barrier and no DataLoader worker process; finished items
        # are also handed to dataset.store_raw_item with their images, for the trajectory replay.
        self.rl_mode = bool(rl_mode)
        # Initialize accelerator
        self.min_image_size = min_image_size
        self.max_image_size = max_image_size
        self.max_ratio = max_ratio
        self.accelerator = None if self.rl_mode else Accelerator()
        self.tp_model = tp_model
        self.model_mode = model_mode # Model mode, supports general and llava_plus, but generally just general
        # Get model's conversation generation function and append conversation function
        self.generate_conversation_fn = self.tp_model.generate_conversation_fn
        self.append_conversation_fn = self.tp_model.append_conversation_fn

        # If distributed training is enabled and using CUDA but not vllm model, move model to current device and convert to bfloat16 format
        if not self.rl_mode and dist.is_initialized() and self.accelerator.device.type == "cuda" and not 'vllm_models' in str(type(self.tp_model)):
            self.tp_model = self.tp_model.to(self.accelerator.device)
            self.tp_model = self.tp_model.to(torch.bfloat16)

        self.batch_size = batch_size
        self.if_use_tool = if_use_tool
        self.if_randomize_tool = if_randomize_tool
        # When not using tools, set max_rounds to 1 to ensure completion after generating one response
        self.unlimited_tool_calls = bool(unlimited_tool_calls and if_use_tool)
        self.max_rounds = 1 if not if_use_tool else (0 if self.unlimited_tool_calls else max_rounds)
        self.stop_token = stop_token
        self.controller_addr = controller_addr
        # remote_breakpoint()
        
        # Initialize dynamic batch manager
        self.manager = DynamicBatchManager(
            batch_size=self.batch_size, 
            max_rounds=self.max_rounds, 
            stop_token=self.stop_token,
            generate_conversation_fn = self.tp_model.generate_conversation_fn,
            if_use_tool=self.if_use_tool,  # Pass if_use_tool parameter to DynamicBatchManager
            accept_direct_option_answers=bool(
                getattr(self.tp_model, "accept_direct_option_answers", False)
            ),
        )
        # Initialize tool manager
        self.tool_manager = None
        
        self.image_keys = ["image","base_image","image_to_insert"]
        self.original_image_keys = self.image_keys.copy()
        
    
        
        

    @staticmethod
    def _tool_signature(tool_cfg):
        if not tool_cfg or len(tool_cfg) != 1:
            return None
        call = tool_cfg[0]
        try:
            arguments = json.dumps(
                call.get("API_params", call.get("api_params", {})),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
        except (TypeError, ValueError):
            return None
        return call.get("API_name", call.get("api_name")), arguments

    def _final_answer_prompt_reason(self, item):
        """Return why this item should stop using tools, if applicable."""
        if getattr(self, "unlimited_tool_calls", False):
            return None
        if item.max_rounds > 0 and item.current_round >= item.max_rounds:
            return "tool_round_budget_exhausted"

        if not item.tool_cfg:
            return None
        current_signature = self._tool_signature(item.tool_cfg[-1])
        if current_signature is None or current_signature[0] != "Crop":
            return None
        previous_signatures = {
            signature
            for signature in (
                self._tool_signature(tool_cfg) for tool_cfg in item.tool_cfg[:-1]
            )
            if signature is not None
        }
        if current_signature in previous_signatures:
            return "repeated_crop_call"
        return None

    def batch_tool_response_to_next_round_input(self):
        """
        Convert tool responses to next round input
        Process each item in the current batch, adding tool responses to the conversation
        """
        current_batch = self.manager.get_current_batch()
        
        for idx,item in enumerate(current_batch):
            # Skip unprocessed items or items with status not "processing"
            if item.model_response is None or item.status != "processing":
                continue
            if self._redraw_failed_round(item):
                continue
            
            tool_cfg = item.tool_cfg[item.current_round-1]
            tool_response = item.tool_response[item.current_round-1]
            # Ensure the number of tool configs and responses matches the current round
            assert len(item.tool_cfg) == item.current_round 
            assert len(item.tool_response) == item.current_round 
            original_prompt = item.meta_data.get("text", "")
            
            if tool_response is not None:
                try:
                    # If tool response contains edited image, update current image
                    if "edited_image" in tool_response:
                        edited_image = tool_response.get("edited_image")
                        # Ensure edited image isn't too small (minimum dimension of 30px)
                        try:
                            pil_edited_image = base64_to_pil(edited_image)
                            
                            # Check dimensions and resize if necessary
                            width, height = pil_edited_image.size
                            resized = False
                            
                            if width < self.min_image_size or height < self.min_image_size:
                                # Calculate new dimensions while preserving aspect ratio
                                if width < height:
                                    new_width = 30
                                    ratio = 30 / width 
                                    ratio = ratio if ratio < self.max_ratio else self.max_ratio
                                    new_height = int(height * ratio)
                                    new_height = new_height if new_height < self.max_image_size else self.max_image_size
                                else:
                                    new_height = 30
                                    ratio = 30 / height
                                    ratio = ratio if ratio < self.max_ratio else self.max_ratio
                                    new_width = int(width * ratio)
                                    new_width = new_width if new_width < self.max_image_size else self.max_image_size
                                
                                # Resize the image
                                pil_edited_image = pil_edited_image.resize((new_width, new_height), Image.LANCZOS)
                                resized = True
                            
                            # If resized, encode back to base64
                            if resized:
                                edited_image = pil_to_base64(pil_edited_image)
                        except Exception as e:
                            logger.warning(f"Failed to resize image: {e}")
                            
                        item.current_image = edited_image

                        
               
                        # Add new edited image to history
                        assert item.image_history is not None, "item.image_history should not be None."
                        img_idx = len(item.image_history) + 1
                        img_key = f"img_{img_idx}"
                        item.image_history[img_key] = edited_image
                        
                        # Process image format based on model mode
                        if self.model_mode == "llava_plus": 
                            edited_image = base64_to_pil(edited_image)
                        if self.model_mode == "general": 
                            edited_image = edited_image

                    else:
                        edited_image = None
                    
                    # Build tool observation text without embedding large image bytes.
                    tool_response.pop("tool_reward", None)  
                    if "edited_image" in tool_response:
                        # Remove "edited_image" from tool_response
                        tool_response.pop("edited_image", None)
                        tool_response_text = f"{tool_response} New image generated and saved as: img_{len(item.image_history)}."
                    else:
                        tool_response_text = tool_response
                
                    # Build new response text based on the obtained response
                    new_round_prompt = f"{tool_response_text}\n"
                    format_tool_observation = getattr(
                        self.tp_model, "format_tool_observation", None
                    )
                    if callable(format_tool_observation):
                        new_round_prompt = format_tool_observation(
                            tool_cfg=tool_cfg,
                            tool_response=tool_response,
                            image_key=(
                                f"img_{len(item.image_history)}"
                                if edited_image is not None
                                else None
                            ),
                        )
                except:
                    # Exception handling: if error occurs while processing tool response, use original prompt
                    edited_image = None
                    new_round_prompt = original_prompt
            else:
                edited_image = None
                attempted_tool = "<tool_call>" in item.model_response[item.current_round - 1]
                if attempted_tool:
                    # A failed parse is NOT a visual observation. In particular,
                    # never let a missing closing tag invent an img_n in history.
                    failure = {
                        "status": "error",
                        "error_code": "TOOL_CALL_NOT_EXECUTED",
                        "message": tool_call_not_executed_message(),
                        "available_images": list(item.image_history or {}),
                    }
                    formatter = getattr(self.tp_model, "format_tool_observation", None)
                    new_round_prompt = (
                        formatter(tool_cfg=tool_cfg, tool_response=failure)
                        if callable(formatter)
                        else json.dumps(failure, ensure_ascii=False)
                    )
                    item.event_trace.append({
                        "round": item.current_round - 1,
                        "type": "controller",
                        "action": "tool_call_not_executed",
                        "available_images": failure["available_images"],
                    })
                else:
                    new_round_prompt = continuation_prompt(
                        bool(
                            getattr(
                                self.tp_model, "enable_image_generation", False
                            )
                        )
                    )

            final_answer_only_prompt = getattr(
                self.tp_model, "final_answer_only_prompt", None
            )
            force_reason = self._final_answer_prompt_reason(item)
            if force_reason and callable(final_answer_only_prompt):
                new_round_prompt = (
                    f"{new_round_prompt.rstrip()}\n\n"
                    f"{final_answer_only_prompt(reason=force_reason)}"
                )
                item.final_answer_prompted_after_response_count = len(
                    item.model_response
                )
                item.final_answer_prompt_reason = force_reason
                item.event_trace.append(
                    {
                        "round": item.current_round,
                        "type": "controller",
                        "action": "force_final_answer",
                        "reason": force_reason,
                    }
                )
            
            # Create new round input and add to item
            # Also add image to new_round_input
            new_round_input = dict(text=new_round_prompt,image=edited_image)
            item.new_round_input.append(new_round_input)
            # Add new input to conversation
            item.conversation = self.append_conversation_fn(
                conversation=item.conversation, text=new_round_prompt, image=edited_image, role="user"
            )

    
    def _redraw_failed_round(self, item):
        """Hand a round that would be answered with an error result or the
        continuation nudge back to the model to be drawn again
        (tp_model.redraw_round) instead of showing it a message it was never
        trained on. Returns whether the round was withdrawn; a model without
        redraws, or out of them for this round, gets the message as before."""
        redraw_round = getattr(self.tp_model, "redraw_round", None)
        if not callable(redraw_round):
            return False
        response = item.tool_response[item.current_round - 1]
        if response is None:
            attempted = "<tool_call>" in item.model_response[item.current_round - 1]
            reason = "tool_call_not_executed" if attempted else "no_action"
        elif isinstance(response, dict) and response.get("status") != "success":
            reason = "tool_failed"
        else:
            return False
        if not redraw_round(item, reason):
            return False
        item.tool_cfg.pop()
        item.tool_response.pop()
        item.current_round -= 1
        if item.current_round == 0:
            # update_item_status moves a pending item to round 1 again.
            item.status = "pending"
        return True

    def batch_get_tool_response(self):
        """Execute parsed tool calls and append ordered execution events."""
        current_batch = self.manager.get_current_batch()
        for item in current_batch:
            if item.model_response is None or item.status != "processing":
                continue

            tool_cfg = item.tool_cfg[item.current_round - 1]
            assert len(item.tool_cfg) == item.current_round
            item_id = item.meta_data["idx"]
            assert item.image_history

            if not tool_cfg:
                item.tool_response.append(None)
                continue

            assert item.status == "processing"
            api_name = tool_cfg[0].get(
                "API_name", tool_cfg[0].get("api_name", "")
            )
            started = time.perf_counter()
            try:
                assert len(tool_cfg) == 1, (
                    "Only one tool is supported for now, but got: "
                    f"{tool_cfg}"
                )
                if api_name not in self.available_models:
                    logger.error(
                        f"API_name {api_name} not in available models, "
                        f"{self.available_models}"
                    )
                    tool_response = {
                        "text": f"There is no tool names {api_name}.",
                        "status": "failed",
                    }
                    item.tool_response.append(tool_response)
                    self._record_tool_result(
                        item, api_name, tool_response, started
                    )
                    continue

                # Work on a copy so trace/config data retain img_N references
                # instead of being mutated into large base64 payloads.
                api_params = copy.deepcopy(
                    tool_cfg[0].get(
                        "api_params", tool_cfg[0].get("API_params", {})
                    )
                )
                missing_image_key = None
                for image_param in self.image_keys:
                    if image_param not in api_params:
                        continue
                    image_key = api_params[image_param]
                    image = item.image_history.get(image_key)
                    if image is None:
                        missing_image_key = image_key
                        continue
                    if getattr(self.tp_model, "lossless_tool_images", False):
                        # A protocol whose corpus rendered tool images from the original pixels (counting_1012)
                        # hands the worker a PNG; the default JPEG re-encode would perturb the returned image.
                        import base64 as _b64
                        from io import BytesIO as _BytesIO
                        _buffer = _BytesIO()
                        load_image(image).convert("RGB").save(_buffer, format="PNG")
                        api_params[image_param] = _b64.b64encode(_buffer.getvalue()).decode("utf-8")
                    else:
                        api_params[image_param] = pil_to_base64(load_image(image))

                if missing_image_key is not None:
                    logger.error(
                        f"Image {missing_image_key} not found in history for "
                        f"item {item_id}"
                    )
                    tool_response = {
                        "text": f"Image {missing_image_key} not found in history.",
                        "status": "failed",
                    }
                    item.tool_response.append(tool_response)
                    self._record_tool_result(
                        item, api_name, tool_response, started
                    )
                    continue

                tool_response = self.tool_manager.call_tool(api_name, api_params)
                tool_response = copy.deepcopy(tool_response)
                if tool_response.get("status") == "success":
                    logger.info(f"The {api_name} calls successfully!")
                else:
                    logger.info(f"The {api_name} calls failed!")
                item.tool_response.append(tool_response)
                self._record_tool_result(item, api_name, tool_response, started)
            except Exception as error:
                logger.info(
                    f"Tool {api_name} failed to answer the question, "
                    f"tool_cfg is {tool_cfg}, error: {str(error)}"
                )
                tool_response = {
                    "text": (
                        f"Tool {api_name} failed to answer the question: "
                        f"{str(error)}"
                    ),
                    "status": "failed",
                }
                item.tool_response.append(tool_response)
                self._record_tool_result(
                    item, api_name, tool_response, started, error=error
                )

    @staticmethod
    def _record_tool_result(item, api_name, response, started, error=None):
        status = (
            response.get("status", "failed")
            if isinstance(response, dict)
            else "failed"
        )
        event = {
            "round": item.current_round - 1,
            "type": "tool_result",
            "tool": api_name,
            "status": status,
            "duration_seconds": time.perf_counter() - started,
        }
        if error is not None:
            event["error"] = type(error).__name__
        item.event_trace.append(event)

    def extract_tool_call(self, text: str):
        """
        Extract tool call information from <tool_call> tags in model response text
        
        Args:
            text (str): Model response text containing tool_call
            
        Returns:
            Optional[List[Dict]]: Parsed tool call list, returns None if extraction fails
        """
        def normalize_tool_call(value):
            repairs = []
            if isinstance(value, dict) and isinstance(value.get("function"), dict):
                function = value["function"]
                value = {
                    "id": value.get("id"),
                    "name": function.get("name"),
                    "arguments": function.get("arguments", function.get("parameters")),
                }
                repairs.append("openai_function_envelope")
            if not isinstance(value, dict) or not isinstance(value.get("name"), str):
                return None
            if "arguments" in value and "parameters" not in value:
                repairs.append("arguments_to_parameters")
            parameters = value.get("arguments", value.get("parameters"))
            if isinstance(parameters, str):
                try:
                    parameters = json.loads(parameters)
                    repairs.append("json_string_parameters")
                except json.JSONDecodeError:
                    try:
                        parameters = ast.literal_eval(parameters)
                        repairs.append("python_literal_parameters")
                    except (ValueError, SyntaxError):
                        return None
            if not isinstance(parameters, dict):
                return None
            normalized = dict(value)
            normalized["parameters"] = parameters
            if repairs:
                normalized["_parser_repairs"] = repairs
            return normalized

        try:
            # Use regex to find content within <tool_call> tags
            tool_call_pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
            tool_call_match = re.search(tool_call_pattern, text, re.DOTALL)
            
            if not tool_call_match:
                # Conservative EOF repair only: the payload must be one whole
                # JSON object, not truncated JSON, prose, an array, or a second
                # call. Do not change the raw model_response/conversation.
                if text.count("<tool_call>") != 1 or "</tool_call>" in text:
                    return None
                prefix, payload = text.split("<tool_call>", 1)
                if (
                    prefix.rfind("<think>") > prefix.rfind("</think>")
                    or any(tag in prefix for tag in ("<answer>", "<response>", "<image_start>"))
                ):
                    return None

                def unique_object(pairs):
                    result = {}
                    for key, value in pairs:
                        if key in result:
                            raise ValueError("duplicate JSON key")
                        result[key] = value
                    return result

                def reject_constant(value):
                    raise ValueError(f"non-finite JSON value: {value}")

                try:
                    value = json.loads(
                        payload.strip(), object_pairs_hook=unique_object,
                        parse_constant=reject_constant,
                    )
                    # json.loads may turn a finite-looking 1e999 into inf.
                    json.dumps(value, allow_nan=False)
                except (ValueError, TypeError):
                    return None
                if (
                    not isinstance(value, dict)
                    or not set(value) <= {"id", "name", "arguments", "parameters"}
                    or ("arguments" in value) == ("parameters" in value)
                    or not isinstance(value.get("arguments", value.get("parameters")), dict)
                    or ("id" in value and not isinstance(value["id"], str))
                ):
                    return None
                normalized = normalize_tool_call(value)
                if normalized is not None:
                    normalized.setdefault("_parser_repairs", []).append(
                        "missing_tool_call_close_tag"
                    )
                    return [normalized]
                return None
                
            tool_call_content = tool_call_match.group(1).strip()
            stripped_fence = False
            if tool_call_content.startswith("```") and tool_call_content.endswith("```"):
                lines = tool_call_content.splitlines()
                if len(lines) >= 3:
                    tool_call_content = "\n".join(lines[1:-1]).strip()
                    stripped_fence = True
            
            # Try to parse entire JSON array
            try:
                # First try to parse entire content as JSON array
                if tool_call_content.startswith('[') and tool_call_content.endswith(']'):
                    json_array = json.loads(tool_call_content)
                    if isinstance(json_array, list):
                        valid_objects = []
                        for obj in json_array:
                            normalized = normalize_tool_call(obj)
                            if normalized is not None:
                                valid_objects.append(normalized)
                        if valid_objects:
                            return valid_objects
                
                # If not JSON array, try to parse as single JSON object
                if (tool_call_content.startswith('{') and tool_call_content.endswith('}')):
                    json_obj = json.loads(tool_call_content)
                    normalized = normalize_tool_call(json_obj)
                    if normalized is not None:
                        if stripped_fence:
                            normalized.setdefault("_parser_repairs", []).append(
                                "markdown_code_fence"
                            )
                        return [normalized]
            except json.JSONDecodeError as e:
                try:
                    literal = ast.literal_eval(tool_call_content)
                except (ValueError, SyntaxError):
                    pass
                else:
                    normalized = normalize_tool_call(literal)
                    if normalized is not None:
                        normalized.setdefault("_parser_repairs", []).append(
                            "python_literal_tool_call"
                        )
                        if stripped_fence:
                            normalized["_parser_repairs"].append(
                                "markdown_code_fence"
                            )
                        return [normalized]
            
            # If above methods fail, try to extract single JSON object
            json_objects = []
            # Use regex to match all JSON objects
            json_pattern = r'({[^{}]*(?:{[^{}]*}[^{}]*)*})'
            matches = re.finditer(json_pattern, tool_call_content, re.DOTALL)
            
            for match in matches:
                try:
                    json_obj = json.loads(match.group(1))
                    normalized = normalize_tool_call(json_obj)
                    if normalized is not None:
                        json_objects.append(normalized)
                except json.JSONDecodeError:
                    continue
            
            if not json_objects:
                return None
                
            return json_objects
            
        except Exception as e:
            logger.error(f"Error extracting tool call: {e}")
            return None
       
    def batch_parse_tool_config(self):
        """
        Batch parse tool configurations
        Extract tool configuration information from model responses
        """
        current_batch = self.manager.get_current_batch()
        for item in current_batch:
            if not item.model_response:
                continue
            model_response = item.model_response[item.current_round-1]
            assert len(item.model_response) == item.current_round
            
            # Skip unprocessed items or items with status not "processing"
            if model_response is None or item.status != "processing":
                continue
            
            attempted_tool = "<tool_call>" in model_response
            tool_call = None
            tool_cfg = None
            parse_error = None
            try:
                # Parse tool config based on model mode
                if self.model_mode == "general":
                    # Add debug information
                    
                    # Extract tool call information
                    tool_calls = self.extract_tool_call(model_response)
                    
                    if tool_calls is not None and len(tool_calls) > 0:
                        # Only use the first tool call, one operation per time step
                        tool_call = tool_calls[0]
                        # extract_tool_call normalizes both the unified
                        # `arguments` field and AdaEval's legacy `parameters`
                        # field to `parameters`.
                        assert 'name' in tool_call and 'parameters' in tool_call, "missing 'name' or tool arguments in the parsed tool_call."

                        raw_tool_name = tool_call['name']
                        if "missing_tool_call_close_tag" in tool_call.get("_parser_repairs", []):
                            if raw_tool_name not in self.available_models:
                                raise ValueError("repaired call names an unavailable tool")
                            # Normalization/worker validation still applies. Do
                            # not guess image IDs or redirect to another image.
                            for key in ("image", "base_image", "image_to_insert"):
                                if key in tool_call['parameters']:
                                    image_key = tool_call['parameters'][key]
                                    if not isinstance(image_key, str) or image_key not in item.image_history:
                                        raise ValueError("repaired call references an unavailable image")
                        normalize_tool_call = getattr(
                            self.tp_model, "normalize_tool_call", None
                        )
                        if callable(normalize_tool_call):
                            tool_call = normalize_tool_call(
                                tool_call,
                                image_history=item.image_history,
                            )
                        
                        # Build tool configuration
                        tool_name = tool_call['name']
                        tool_params = tool_call['parameters']
                        
                        # Build general tool configuration
                        tool_cfg = [{'API_name': tool_name,
                                    'API_params': tool_params,
                                    'call_id': tool_call.get(
                                        'id', f"call_{item.current_round:03d}"
                                    ),
                                    'original_API_name': raw_tool_name}]
                        if tool_call.get("coordinate_conversion") is not None:
                            tool_cfg[0]["coordinate_conversion"] = copy.deepcopy(
                                tool_call["coordinate_conversion"]
                            )
                    else:
                        # If no tool call extracted, set tool config to None
                        tool_cfg = None
                        if attempted_tool:
                            parse_error = "malformed_or_ambiguous_tool_call"
            except Exception as e:
                # Exception handling: if error occurs while parsing tool config, log error and set tool config to None
                logger.info(f"Failed to parse tool config: {e}.")
                tool_cfg = None
                parse_error = str(e)
                
            # Add tool configuration to data item
            item.tool_cfg.append(tool_cfg)
            if attempted_tool:
                api_name = tool_cfg[0]["API_name"] if tool_cfg else None
                arguments = (
                    copy.deepcopy(tool_cfg[0]["API_params"])
                    if tool_cfg
                    else None
                )
                tool_attempt_event = {
                        "round": item.current_round - 1,
                        "type": "tool_attempt",
                        "tool": api_name,
                        "raw_tool": (
                            tool_cfg[0].get("original_API_name", api_name)
                            if tool_cfg
                            else None
                        ),
                        "parser_repairs": (
                            list(tool_call.get("_parser_repairs", []))
                            if tool_call
                            else []
                        ),
                        "parse_error": parse_error,
                        "arguments": arguments,
                        "parse_success": tool_cfg is not None,
                        # AdaEval has a generic name/arguments envelope; the
                        # worker remains authoritative for tool-specific fields.
                        "schema_valid": bool(
                            tool_cfg
                            and api_name in self.available_models
                            and isinstance(arguments, dict)
                        ),
                        "tool_available": bool(
                            api_name and api_name in self.available_models
                        ),
                    }
                if tool_cfg and tool_cfg[0].get("coordinate_conversion") is not None:
                    tool_attempt_event["coordinate_conversion"] = copy.deepcopy(
                        tool_cfg[0]["coordinate_conversion"]
                    )
                item.event_trace.append(tool_attempt_event)
            
    def pop_qualified_items(self):
        """
        Pop qualified items
        Return items that have completed processing and remove them from current batch
        Also clean up corresponding image_history
        """
        res = []
        new_batch = []
        removed_item_ids = []
        
        for idx, item in enumerate(self.manager.get_current_batch()):
            if item.status == "finished":
                if self.rl_mode and hasattr(self.dataset, "store_raw_item"):
                    self.dataset.store_raw_item(item)
                image_history = item.image_history
                item_dict = asdict(item)
                item_dict = remove_pil_objects(item_dict)
                item_dict = remove_non_serializable(item_dict)
                item_id = item_dict["meta_data"].get("idx", str(id(item)))
                
                final_model_output = item_dict["model_response"][-1]
                final_answer = self.manager.extract_final_answer(final_model_output, task_name=self.dataset.task_name)
                item.event_trace.append(
                    {
                        "round": item.current_round,
                        "type": "final_answer",
                        "status": (
                            "failed"
                            if final_answer == "GENERATION_ERROR"
                            else "success"
                        ),
                    }
                )
                item_dict["event_trace"] = copy.deepcopy(item.event_trace)
                item_dict["final_answer"] = final_answer
                item_dict["image_history"] = image_history
                item_dict.pop("current_image", None) 
                if getattr(item, "route_retry", None) is not None:
                    item_dict = self._finish_route_attempt(item, item_dict)
                    if item_dict is None:
                        new_batch.append(item)
                        continue
                
                # Record item_id to be removed
                removed_item_ids.append(item_id)
                
                res.append(item_dict)
            else:
                new_batch.append(item)
        
        
        self.manager.dynamic_batch = new_batch
        return res
    
    def _finish_route_attempt(self, item, result):
        retry = item.route_retry
        if not retry.spent:
            route = trajectory_route(item.conversation, item.event_trace, result["final_answer"])
            retry.record(route, result)
            if self.tp_model.next_route_attempt(item):
                return None
        return retry.result()

    def batch_inference(self, dataset):
        """
        Batch inference function
        Process all items in the dataset, execute model inference and tool calls
        
        Args:
            dataset: Dataset to process
        """
        self.dataset = dataset
        # Create data loader with batch size of 1, 2 worker threads, using collate_fn to ensure single data item is returned each time
        self.dataloader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=0 if self.rl_mode else 2,
            collate_fn=lambda x: x[0]  # Ensure one data item is returned each time
        )

        # If distributed training is enabled and not using vLLM model, prepare data loader with accelerator
        if not self.rl_mode and dist.is_initialized() and not 'vllm_models' in str(type(self.tp_model)):
            self.dataloader = self.accelerator.prepare(self.dataloader)

        # Convert data loader to iterator and set model to evaluation mode
        self.dataloader_iter = iter(self.dataloader)
        self.tp_model.eval()
        # Create progress bar
        progress_bar = tqdm_rank0(len(self.dataloader), desc="Model Responding")

        # If data loader is empty and not using vLLM model, wait for all processes to complete and return
        if len(self.dataloader) == 0 and not 'vllm_models' in str(type(self.tp_model)):
            if not self.rl_mode:
                self.accelerator.wait_for_everyone()
            return
            
        # Add data items from data loader to manager and show progress with progress bar
        self.manager.append_item_to_full(self.dataloader_iter, progress_bar=progress_bar)

        # Get current batch and generate responses using model
        current_batch = self.manager.get_current_batch()
        self.tp_model.generate(current_batch) # Batch responses obtained
        # Update status in manager
        self.manager.update_item_status()
        
        # Main loop: process all batches
        while len(current_batch) > 0:
            try:
                # Pop all items that have completed processing
                results = self.pop_qualified_items()
                # Store results in dataset
                for res in results:
                    idx = res["meta_data"]["idx"]
                    self.dataset.store_results(dict(idx=idx,results=res))

                # If not using tools, directly process next batch of data
                if not self.if_use_tool:
                    # Refill current batch
                    self.manager.append_item_to_full(self.dataloader_iter, progress_bar=progress_bar)
                    
                    # Get updated current batch and generate new responses
                    current_batch = self.manager.get_current_batch()
                    if len(current_batch) > 0:
                        self.tp_model.generate(current_batch)
                        # Update status
                        self.manager.update_item_status()
                    continue
                
                # Below is the workflow when using tools
                # Parse tool configuration
                self.batch_parse_tool_config()
                # Get tool responses
                self.batch_get_tool_response()
                # Convert tool responses to next round input
                self.batch_tool_response_to_next_round_input()
                
                # Refill current batch
                self.manager.append_item_to_full(self.dataloader_iter, progress_bar=progress_bar)
                
                # Get updated current batch and generate new responses
                current_batch = self.manager.get_current_batch()
                if len(current_batch) > 0:
                    self.tp_model.generate(current_batch)
                    # Update status, should update current_batch until completion
                    self.manager.update_item_status()

            except StopIteration:
                # Exit loop when iterator is exhausted
                break
                
        # Ensure all items have been processed
        assert len(self.manager.get_current_batch()) == 0
        # If not using vLLM model, wait for all processes to complete
        if not self.rl_mode and not 'vllm_models' in str(type(self.tp_model)):
            self.accelerator.wait_for_everyone()
    
    def set_tool_selection(self, tool_selection: Union[List, str, None]) -> None:
        if isinstance(tool_selection, list):
            self.tool_selection = tool_selection
        elif isinstance(tool_selection, str):
            self.tool_selection = [tool for tool in tool_selection.split(",") if tool]
        elif tool_selection is None:
            # No tool selected (an empty --tool-selection): serve no tool.
            self.tool_selection = []
        else:
            raise ValueError("tool_selection should be a list or a comma-separated string.")
        self.tool_manager = ToolManager(controller_url_location=self.controller_addr, tools=self.tool_selection, randomize=self.if_randomize_tool)
        
        self.available_models = self.tool_manager.available_tools
        
        set_tool_system_prompt = getattr(
            self.tp_model, "set_tool_system_prompt", None
        )
        if callable(set_tool_system_prompt):
            missing_tools = [
                tool for tool in self.tool_selection
                if tool not in self.available_models
            ]
            if missing_tools:
                raise RuntimeError(
                    "AdaEval ToolManager did not initialize all requested "
                    f"tools: {missing_tools}"
                )
            tool_instructions = self.tool_manager.get_tool_instructions()
            missing_definitions = [
                tool for tool in self.tool_selection
                if tool not in tool_instructions
            ]
            if missing_definitions:
                raise RuntimeError(
                    "AdaEval ToolManager returned no definitions for requested "
                    f"tools: {missing_definitions}"
                )
            set_tool_system_prompt(
                tool_definitions=tool_instructions,
                tool_names=list(tool_instructions),
            )
            self.system_prompt = self.tp_model.system_prompt
        else:
            self.system_prompt = self.tool_manager.get_tool_prompt(
                prompt_type="one_tool_call"
            )
            self.tp_model.set_system_prompt(self.system_prompt)
        
        if self.if_randomize_tool:
            self.original_to_randomized = self.tool_manager.original_to_randomized
            self.image_keys = [self.original_to_randomized.get(k, k) for k in self.original_image_keys]
            self.available_models = [self.original_to_randomized.get(k, k) for k in self.available_models]
        else:
            self.original_to_randomized = None
