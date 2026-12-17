"""Execute production control methods without importing GPU/native dependencies."""
import ast
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Dict, List, Optional
import unittest

ROOT = Path(__file__).resolve().parents[2]
MANAGER = ROOT / 'AdaReasoner/tool_server/tf_eval/tool_inferencer/dynamic_batch_manager/dynamic_batch_manager.py'
INFERENCER = ROOT / 'AdaReasoner/tool_server/tf_eval/tool_inferencer/base_inferencer.py'


def control_classes():
    tree = ast.parse(MANAGER.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    ns = dict(dataclass=dataclass, field=field, Dict=Dict, List=List, Optional=Optional,
              Image=object, re=re, logger=SimpleNamespace(debug=lambda *a: None))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(MANAGER), 'exec'), ns)
    base = next(n for n in ast.parse(INFERENCER.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'BaseToolInferencer')
    base.body = [n for n in base.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('_tool_signature', '_final_answer_prompt_reason')]
    ns['json'] = json
    exec(compile(ast.Module(body=[base], type_ignores=[]), str(INFERENCER), 'exec'), ns)
    return ns['DynamicBatchManager'], ns['DynamicBatchItem'], ns['BaseToolInferencer']


class UnlimitedToolTests(unittest.TestCase):
    def setUp(self):
        self.Manager, self.Item, self.Controller = control_classes()

    def test_unlimited_rounds_continue_beyond_six_and_stop_at_answer(self):
        manager = self.Manager(batch_size=1, max_rounds=0, accept_direct_option_answers=True)
        item = self.Item(max_rounds=0, current_round=0, model_response=['<tool_call>{}</tool_call>'])
        manager.dynamic_batch = [item]
        item.meta_data = {'idx': 'test'}
        for expected in range(1, 101):
            manager.update_item_status()
            self.assertEqual(item.current_round, expected)
            self.assertEqual(item.status, 'processing')
        item.model_response.append('<answer>B</answer>')
        manager.update_item_status()
        self.assertEqual(item.status, 'finished')

    def test_unlimited_still_accepts_direct_option(self):
        manager = self.Manager(batch_size=1, max_rounds=0, accept_direct_option_answers=True)
        item = self.Item(max_rounds=0, current_round=20, status='processing', model_response=['C'])
        manager.dynamic_batch = [item]
        item.meta_data = {'idx': 'test'}
        manager.update_item_status()
        self.assertEqual(item.status, 'finished')

    def test_limited_mode_still_stops_at_six(self):
        manager = self.Manager(batch_size=1)
        item = self.Item(max_rounds=6, current_round=6, status='processing', model_response=['continue'])
        manager.dynamic_batch = [item]
        item.meta_data = {'idx': 'test'}
        manager.update_item_status()
        self.assertEqual(item.status, 'finished')

    def test_unlimited_does_not_force_final_on_repeat_or_budget(self):
        controller = self.Controller()
        call = [{'API_name': 'Crop', 'API_params': {'image': 'img_1', 'coordinates': [0, 0, 1, 1]}}]
        item = self.Item(max_rounds=6, current_round=20, tool_cfg=[call, call])
        controller.unlimited_tool_calls = True
        self.assertIsNone(controller._final_answer_prompt_reason(item))
        controller.unlimited_tool_calls = False
        self.assertEqual(controller._final_answer_prompt_reason(item), 'tool_round_budget_exhausted')
        item.current_round = 2
        self.assertEqual(controller._final_answer_prompt_reason(item), 'repeated_crop_call')

    def test_unlimited_mode_does_not_disable_no_tool_termination(self):
        manager = self.Manager(batch_size=1, max_rounds=0, if_use_tool=False)
        item = self.Item(max_rounds=0, current_round=0, model_response=['answer'])
        manager.dynamic_batch = [item]
        item.meta_data = {'idx': 'test'}
        manager.update_item_status()
        self.assertEqual(item.status, 'finished')


if __name__ == '__main__':
    unittest.main()
