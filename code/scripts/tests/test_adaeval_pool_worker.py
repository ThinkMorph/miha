"""Resident pool worker (scripts/adaeval_pool_worker.py) on the real AdaEval pipeline.

The evaluator, tool inferencer, dataset and V* scoring are the real ones; only
BAGEL is replaced by a fake whose answer letter is drawn from the global torch
RNG, the way sampled decoding draws. That makes every trajectory depend on the
seed a question sees, so identical outputs mean identical random streams.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


WORKER = _load("adaeval_pool_worker_under_test", REPO_ROOT / "scripts/adaeval_pool_worker.py")
RUNNER = _load("visual_search_sharded_for_pool", REPO_ROOT / "scripts/run_adaeval_visual_search_sharded.py")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

import tool_server.tf_eval.evaluator as evaluator_module  # noqa: E402
import tool_server.tf_eval.tasks as tasks_module  # noqa: E402
import tool_server.tf_eval.tasks.vstar.task as vstar_task  # noqa: E402
from tool_server.tf_eval.models.thinkmorph_bagel import ThinkMorphBagel  # noqa: E402

QUESTIONS = 6


class _IdentityVaeTransform:
    @staticmethod
    def resize_transform(image):
        return image


class _RandomAnswerInferencer:
    vae_transform = _IdentityVaeTransform()

    @staticmethod
    def init_gen_context():
        return {"events": []}

    @staticmethod
    def update_context_text(text, context):
        context["events"].append(("text", text))
        return context

    @staticmethod
    def update_context_image(image, context, vae=True, vit=True):
        context["events"].append(("image", image.size))
        return context

    @staticmethod
    def gen_text(context, **kwargs):
        del context, kwargs
        draw = torch.rand(4).tolist()
        return f"<answer>{'ABCD'[int(draw[0] * 4)]}</answer><!--{draw}-->"


class _Loads:
    models = 0
    data = 0


def _fake_model(**kwargs):
    _Loads.models += 1
    adapter = object.__new__(ThinkMorphBagel)
    adapter.enable_image_generation = kwargs["enable_image_generation"]
    adapter.tool_prompt_protocol = kwargs["tool_prompt_protocol"]
    adapter.crop_coordinate_mode = kwargs["crop_coordinate_mode"]
    adapter.route_policy = kwargs["route_policy"]
    adapter.accept_direct_option_answers = kwargs["accept_direct_option_answers"]
    adapter.inferencer = _RandomAnswerInferencer()
    adapter.model = torch.nn.Identity()
    adapter.system_prompt = None
    adapter.generation_config = {}
    adapter.generation_timeout_seconds = 0
    adapter.max_internal_image_rounds = 3
    adapter.image_generation_config = {}
    adapter.image_seed_base = int(kwargs["image_seed_base"])
    adapter.text_do_sample = kwargs.get("text_do_sample")
    adapter.text_temperature = kwargs.get("text_temperature")
    adapter.text_sampling_seed = kwargs.get("text_sampling_seed")
    return adapter


def _fake_data():
    _Loads.data += 1
    return [
        {
            "idx": f"vstar_{index}",
            "image": Image.new("RGB", (32, 24), (index * 40, 0, 0)),
            "text": f"Question {index}?\n(A) a\n(B) b\n(C) c\n(D) d",
            "answer": "ABCD"[index % 4],
            "category": ("direct_attributes", "relative_position")[index % 2],
            "question_id": index,
        }
        for index in range(QUESTIONS)
    ]


def _config(root, seed, shards, shard, checkpoint="/fake/model.safetensors"):
    args = RUNNER.parse_args([
        "--mode", "unified", "--tool-prompt-protocol", "four_mode_0917",
        "--output-root", str(root), "--checkpoint", checkpoint,
        "--base-model-path", "/fake/base", "--batch-size", "2",
        "--num-shards", str(shards), "--cuda-devices", ",".join(["pool"] * shards),
        "--do-sample", "--temperature", "1.0", "--sampling-seed", str(seed),
    ])
    config = RUNNER.build_shard_config(args, shard, args.output_root / f"shard_{shard}")
    return json.loads(json.dumps(config))


def _answers(root):
    rows = {}
    for checkpoint in sorted(Path(root).glob("shard_*/vstar.checkpoint.jsonl")):
        for line in checkpoint.read_text().splitlines():
            result = json.loads(line)["results"]
            rows[result["idx"]] = result["results"]["model_response"]
    return rows


class PoolWorkerTests(unittest.TestCase):
    def setUp(self):
        _Loads.models = _Loads.data = 0
        self.patches = [
            mock.patch.object(evaluator_module, "get_model", lambda name: _fake_model),
            mock.patch.object(vstar_task, "load_data_function", _fake_data),
            mock.patch.object(tasks_module, "get_task_functions", tasks_module.get_task_functions),
            mock.patch.object(evaluator_module, "get_task_functions", evaluator_module.get_task_functions),
        ]
        for patch in self.patches:
            patch.start()
        WORKER.cache_task_data()
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.directory.cleanup()

    def test_resident_units_match_fresh_processes(self):
        seeds = {"sample_0": 20260924, "sample_1": 20260925}
        units = [(name, shard) for name in seeds for shard in range(3)]
        order = [units[i] for i in (4, 0, 2, 5, 1, 3)]  # interleave samples and shards
        resident = WORKER.ResidentEvaluator(_config(self.root / "pool/sample_0", seeds["sample_0"], 3, 0))
        for name, shard in order:
            resident.run_unit(_config(self.root / "pool" / name, seeds[name], 3, shard))
        self.assertEqual(_Loads.models, 1)
        self.assertEqual(_Loads.data, 1)

        for name, seed in seeds.items():
            fresh = WORKER.ResidentEvaluator(_config(self.root / "fresh" / name, seed, 1, 0))
            fresh.run_unit(_config(self.root / "fresh" / name, seed, 1, 0))
            pooled, alone = _answers(self.root / "pool" / name), _answers(self.root / "fresh" / name)
            self.assertEqual(sorted(pooled), [f"vstar_{i}" for i in range(QUESTIONS)])
            self.assertEqual(pooled, alone)
        self.assertNotEqual(_answers(self.root / "pool/sample_0"), _answers(self.root / "pool/sample_1"))

    def test_resumed_unit_only_runs_missing_questions(self):
        config = _config(self.root / "s", 7, 2, 1)
        resident = WORKER.ResidentEvaluator(config)
        resident.run_unit(config)
        checkpoint = self.root / "s/shard_1/vstar.checkpoint.jsonl"
        lines = checkpoint.read_text().splitlines()
        checkpoint.write_text(lines[0] + "\n")
        resident.run_unit(config)
        self.assertEqual(sorted(checkpoint.read_text().splitlines()), sorted(lines))

    def test_unit_for_another_checkpoint_is_refused(self):
        resident = WORKER.ResidentEvaluator(_config(self.root / "a", 1, 2, 0))
        with self.assertRaisesRegex(ValueError, "different model"):
            resident.run_unit(_config(self.root / "b", 1, 2, 0, checkpoint="/other/model.safetensors"))

    def test_serve_protocol(self):
        config_path = self.root / "unit.json"
        config_path.write_text(json.dumps(_config(self.root / "p", 3, 2, 0)))
        resident = WORKER.ResidentEvaluator(json.loads(config_path.read_text()))
        replies = []

        class Reply:
            def write(self, text):
                replies.append(json.loads(text))

            def flush(self):
                pass

        commands = [json.dumps({"unit": str(config_path)}) + "\n", "\n", json.dumps({"exit": True}) + "\n",
                    json.dumps({"unit": "never read"}) + "\n"]
        WORKER.serve(resident, commands, Reply())
        self.assertEqual([r["event"] for r in replies], ["ready", "done"])
        self.assertEqual(replies[1]["unit"], str(config_path))


if __name__ == "__main__":
    unittest.main()
