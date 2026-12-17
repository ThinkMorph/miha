from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "ThinkMorph"))

from train.checkpoint_utils import (  # noqa: E402
    cast_floating_state_dict_,
    resolve_checkpoint_float_dtype,
)
def sample_state_dict():
    return {
        "float32": torch.tensor([1.25], dtype=torch.float32),
        "float64": torch.tensor([2.5], dtype=torch.float64),
        "bfloat16": torch.tensor([3.0], dtype=torch.bfloat16),
        "integer": torch.tensor([4], dtype=torch.int64),
        "boolean": torch.tensor([True], dtype=torch.bool),
    }


def assert_bfloat16_model_state(state_dict):
    assert state_dict["float32"].dtype == torch.bfloat16
    assert state_dict["float64"].dtype == torch.bfloat16
    assert state_dict["bfloat16"].dtype == torch.bfloat16
    assert state_dict["integer"].dtype == torch.int64
    assert state_dict["boolean"].dtype == torch.bool


class CheckpointDtypeTest(unittest.TestCase):
    def test_thinkmorph_casts_only_floating_tensors_to_bfloat16(self):
        state_dict = sample_state_dict()
        returned = cast_floating_state_dict_(state_dict, torch.bfloat16)

        self.assertIs(returned, state_dict)
        assert_bfloat16_model_state(state_dict)

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model.safetensors"
            save_file(state_dict, checkpoint)
            with safe_open(checkpoint, framework="pt", device="cpu") as saved:
                self.assertEqual(saved.get_slice("float32").get_dtype(), "BF16")
                self.assertEqual(saved.get_slice("float64").get_dtype(), "BF16")
                self.assertEqual(saved.get_slice("integer").get_dtype(), "I64")

    def test_thinkmorph_checkpoint_dtype_validation(self):
        self.assertEqual(resolve_checkpoint_float_dtype("bfloat16"), torch.bfloat16)
        self.assertEqual(resolve_checkpoint_float_dtype("FLOAT32"), torch.float32)
        with self.assertRaisesRegex(ValueError, "Unsupported checkpoint model dtype"):
            resolve_checkpoint_float_dtype("float16")

if __name__ == "__main__":
    unittest.main()
