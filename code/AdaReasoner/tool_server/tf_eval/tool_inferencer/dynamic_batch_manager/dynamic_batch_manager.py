from dataclasses import dataclass, field, asdict
from typing import Dict, Sequence, Optional,List
from tool_server.tf_eval.utils.log_utils import get_logger
from ...utils.utils import *
from PIL import Image
import re

logger = get_logger(__name__)

@dataclass
class DynamicBatchItem:
    max_rounds: int  # 0 means unlimited external interaction rounds.
    current_round : int
    status: str = "pending" # pending, processing, finished
    meta_data: Dict = field(default = None)
    conversation: object = field(default = None)
    model_response: List[str] = field(default_factory=list)
    tool_cfg :  List[str] = field(default_factory=list)
    tool_response :  List[str] = field(default_factory=list)
    new_round_input :  List[str] = field(default_factory=list)
    current_image : Image = field(default=None)
    image_history: Dict = field(default_factory=list)
    generated_image_keys: List[str] = field(default_factory=list)
    event_trace: List[Dict] = field(default_factory=list)
    final_answer_prompted_after_response_count: Optional[int] = None
    final_answer_prompt_reason: Optional[str] = None
    


class DynamicBatchManager():
    def __init__(
        self,
        batch_size: int,
        stop_token: str = "<stop>",
        max_rounds: int = 3,
        generate_conversation_fn = None,
        if_use_tool: bool = True,
        accept_direct_option_answers: bool = False,
    ):
        self.dynamic_batch = []
        self.batch_size = batch_size
        self.stop_token = stop_token
        self.max_rounds = max_rounds
        self.generate_conversation_fn = generate_conversation_fn
        self.if_use_tool = if_use_tool
        self.accept_direct_option_answers = accept_direct_option_answers

    @staticmethod
    def _extract_direct_option_answer(response: str) -> Optional[str]:
        """Extract a bare V* option even when response tags are omitted."""
        if not isinstance(response, str):
            return None
        # Models sometimes keep a training-time <think> block but follow the
        # user's V* instruction by returning only ``(A)`` outside that block.
        visible = re.sub(
            r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE
        ).strip()
        match = re.fullmatch(
            r"(?:the\s+(?:correct\s+)?answer\s+is\s*)?\(?([A-D])\)?[.)]?",
            visible,
            flags=re.IGNORECASE,
        )
        return match.group(1).upper() if match else None

    @classmethod
    def _is_direct_option_answer(cls, response: str) -> bool:
        return cls._extract_direct_option_answer(response) is not None
    
    def extract_final_answer(self, final_response: str, task_name: str):
        # AdaEval-native models use <response>; unified BAGEL generation SFT
        # uses <answer>.  Accept both so either valid decoding route reaches the
        # same task scorer.
        direct_option = self._extract_direct_option_answer(final_response)
        if direct_option is not None:
            return direct_option
        response_content = final_response
        if "<response>" in final_response and "</response>" in final_response:
            # Extract content from <response> tag
            response_content = final_response.split("<response>")[-1].split("</response>")[0].strip()
        elif "<answer>" in final_response and "</answer>" in final_response:
            response_content = final_response.split("<answer>")[-1].split("</answer>")[0].strip()
        else:
            response_content = final_response.strip()
        # If it's a web task, don't extract boxed content
        logger.debug(f"DEBUG: task_name: {task_name}")
        if "web" not in task_name:
            logger.debug(f"DEBUG: task_name is not web, extracting boxed content")
            if "\\boxed{" in response_content:
                # If contains \boxed{}, extract the content inside
                response_content = response_content.split("\\boxed{")[-1].split("}")[0].strip()
                return response_content
            else:
                return response_content
        else:
            logger.debug(f"DEBUG: task_name is web, not extracting boxed content")
            return response_content
        
    
    def append_item(self, meta_data: Dict):
        # breakpoint()
        # print(f"DEBUG: append_item called, meta_data idx: {meta_data.get('idx', 'N/A')}")
        if len(self.dynamic_batch) < self.batch_size:
            # breakpoint()
            candidate_item = DynamicBatchItem(
                max_rounds=self.max_rounds,
                current_round=0,
                meta_data=meta_data,
                status="pending"
            )
            # print(f"DEBUG: Starting to generate conversation")
            if self.if_use_tool:
                few_shot = meta_data.get("tool_few_shot", None)
            else:
                few_shot = None
                
            candidate_item.conversation = self.generate_conversation_fn(
                text = meta_data["text"], 
                images = meta_data["images"],
                role = "user",
                few_shot = few_shot,
            )
            
            image_history = {}
            for idx,image in enumerate(meta_data["images"]):
                image_history[f"img_{idx+1}"] = image
                
            candidate_item.image_history = image_history
                
            # print(f"DEBUG: conversation generated successfully")
            self.dynamic_batch.append(candidate_item)
            # print(f"DEBUG: Successfully added to dynamic_batch, current length: {len(self.dynamic_batch)}")
        else:
            raise ValueError("Batch is full")
    
    
    def append_item_to_full(self, dataloader, progress_bar=None):
        print(f"DEBUG: append_item_to_full started, current batch size: {len(self.dynamic_batch)}, batch_size limit: {self.batch_size}")
        items_added = 0
        while len(self.dynamic_batch) < self.batch_size:
            try:
                data_item = next(dataloader)
                # print(f"DEBUG: Successfully retrieved data item from dataloader, idx: {data_item.get('idx', 'N/A')}")
                self.append_item(data_item)
                items_added += 1
                # print(f"DEBUG: Successfully added data item, current batch size: {len(self.dynamic_batch)}")
                if progress_bar:
                    progress_bar.update(1)
            except StopIteration as e:
                logger.debug(f"DEBUG: dataloader iteration completed, total items added: {items_added}")
                break
            except Exception as e:
                logger.exception(f"Failed to initialize an evaluation item: {e}")
                raise
        logger.debug(f"DEBUG: append_item_to_full completed, final batch size: {len(self.dynamic_batch)}")
        
    

    def get_current_batch(self):
        return self.dynamic_batch
    
    
    # Caution: Only model.generate can call this function
    def update_item_status(self):
        for i, item in enumerate(self.dynamic_batch):
            has_final_answer_tag = False
            has_direct_option_answer = False
            forced_final_attempt_complete = False

            if item.model_response:
                latest_response = item.model_response[-1]
                has_final_answer_tag = (
                    "<response>" in latest_response
                    or "<answer>" in latest_response
                )
                has_direct_option_answer = (
                    self.accept_direct_option_answers
                    and self._is_direct_option_answer(latest_response)
                )
                forced_final_attempt_complete = (
                    item.final_answer_prompted_after_response_count is not None
                    and len(item.model_response)
                    > item.final_answer_prompted_after_response_count
                )

            if has_direct_option_answer and not any(
                event.get("type") == "controller"
                and event.get("action") == "accept_direct_option_answer"
                for event in item.event_trace
            ):
                item.event_trace.append(
                    {
                        "round": max(len(item.model_response) - 1, 0),
                        "type": "controller",
                        "action": "accept_direct_option_answer",
                    }
                )

            if (
                forced_final_attempt_complete
                and not has_final_answer_tag
                and not has_direct_option_answer
                and not any(
                    event.get("type") == "controller"
                    and event.get("action") == "stop_after_final_answer_prompt"
                    for event in item.event_trace
                )
            ):
                item.event_trace.append(
                    {
                        "round": max(len(item.model_response) - 1, 0),
                        "type": "controller",
                        "action": "stop_after_final_answer_prompt",
                        "reason": item.final_answer_prompt_reason,
                        "status": "noncompliant",
                    }
                )
            
            old_status = item.status
            old_round = item.current_round

            # RL rollouts (ThinkMorphBagel rl_record) end a question whose last text was cut.
            if getattr(item, "rl_truncated", None) and item.status != "finished":
                item.status = "finished"
            elif item.status == "pending":
                # If not using tools, or reached max_rounds, or response contains <response>...</response>, set to finished
                if (
                    not self.if_use_tool
                    or (item.max_rounds > 0 and item.current_round >= item.max_rounds)
                    or has_final_answer_tag
                    or has_direct_option_answer
                    or forced_final_attempt_complete
                ):
                    item.status = "finished"
                else:
                    item.current_round += 1
                    item.status = "processing"
            elif item.status == "processing":
                # If not using tools, or reached max_rounds, or response contains <response>...</response>, set to finished
                if (
                    not self.if_use_tool
                    or (item.max_rounds > 0 and item.current_round >= item.max_rounds)
                    or has_final_answer_tag
                    or has_direct_option_answer
                    or forced_final_attempt_complete
                ):
                    item.status = "finished"
                else:
                    item.current_round += 1
            elif item.status == "finished":
                pass
            else:
                raise ValueError(f"Invalid status {item.status}")
            
            # Add status change log
            if old_status != item.status or old_round != item.current_round:
                logger.debug(f"DEBUG: Item {item.meta_data.get('idx', 'N/A')} status updated: {old_status}({old_round}) -> {item.status}({item.current_round}), has_final_answer_tag={has_final_answer_tag}, if_use_tool={self.if_use_tool}")
        
    
