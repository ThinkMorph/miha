"""CPU-only loader contract tests; no Torch/model download/GPU required."""
import ast
from pathlib import Path
from types import SimpleNamespace
import time
import traceback
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / 'AdaReasoner/tool_server/tool_workers/online_workers/molmo_point_worker.py'


class MolmoLoadingTest(unittest.TestCase):
    def setUp(self):
        tree = ast.parse(WORKER.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'MolmoPointWorker')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'init_model')
        self.torch = SimpleNamespace(cuda=Mock(), bfloat16=object(), float16=object(), float32=object())
        self.factory = Mock()
        self.quantization = Mock()
        self.processor = Mock()
        namespace = dict(torch=self.torch, time=time, traceback=traceback, logger=Mock(),
                         AutoModelForCausalLM=self.factory, AutoProcessor=self.processor,
                         BitsAndBytesConfig=self.quantization)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(WORKER), 'exec'), namespace)
        self.load = namespace['init_model']
        self.worker = SimpleNamespace(
            args=SimpleNamespace(model_dtype='bfloat16', model_device_map='cuda:0', limit_model_concurrency=1),
            model_name='Point', model_path='/fixture/model', load_4bit=False, load_8bit=False)

    def test_bf16_is_explicit_without_quantization_or_auto_offload(self):
        self.load(self.worker)
        kwargs = self.factory.from_pretrained.call_args.kwargs
        self.assertIs(kwargs['torch_dtype'], self.torch.bfloat16)
        self.assertEqual(kwargs['device_map'], {'': 'cuda:0'})
        self.assertIsNone(kwargs['quantization_config'])
        self.quantization.assert_not_called()
        self.worker.model.eval.assert_called_once()
        self.assertFalse(self.worker.model._supports_default_dynamic_cache())

    def test_legacy_auto_quantized_path_remains_available(self):
        self.worker.args.model_dtype = 'auto'
        self.worker.args.model_device_map = 'auto'
        self.worker.load_4bit = True
        self.load(self.worker)
        kwargs = self.factory.from_pretrained.call_args.kwargs
        self.assertEqual(kwargs['torch_dtype'], 'auto')
        self.assertEqual(kwargs['device_map'], 'auto')
        self.assertIs(kwargs['quantization_config'], self.quantization.return_value)
        self.assertTrue(self.quantization.call_args.kwargs['load_in_4bit'])

    def test_invalid_dtype_fails_before_model_load(self):
        self.worker.args.model_dtype = 'bf16_typo'
        with self.assertRaisesRegex(ValueError, 'Unsupported Molmo model_dtype'):
            self.load(self.worker)
        self.factory.from_pretrained.assert_not_called()

    def test_original_load_exception_is_not_hidden(self):
        self.factory.from_pretrained.side_effect = RuntimeError('fixture load failure')
        with self.assertRaisesRegex(RuntimeError, 'fixture load failure'):
            self.load(self.worker)


if __name__ == '__main__':
    unittest.main()
