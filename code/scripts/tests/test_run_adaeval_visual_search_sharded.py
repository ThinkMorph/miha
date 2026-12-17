import argparse
import ast
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/run_adaeval_visual_search_sharded.py"
SPEC = importlib.util.spec_from_file_location("visual_search_sharded", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)

from tool_server.visual_search_protocol import (
    CROP_COORDINATE_MODE_ABSOLUTE,
    CROP_COORDINATE_MODE_RELATIVE,
    normalize_crop_tool_call,
    normalize_legacy_grounding_tool_call,
)


class ShardedVisualSearchConfigTest(unittest.TestCase):
    def test_new_output_accepts_protocol_and_matching_resume_is_allowed(self):
        with tempfile.TemporaryDirectory() as directory:
            args = MODULE.parse_args(['--mode', 'tool_only', '--output-root', directory])
            MODULE.validate_resume_protocol(args)
            root = Path(directory)
            (root / 'shard_0').mkdir()
            (root / 'shard_0/vstar.checkpoint.jsonl').write_text('{}\n')
            (root / 'run_manifest.json').write_text(json.dumps({
                'tool_prompt_protocol': args.tool_prompt_protocol,
                'crop_coordinate_mode': args.crop_coordinate_mode,
                'tool_parser_sha256': MODULE.tool_parser_sha256(),
            }))
            MODULE.validate_resume_protocol(args)

    def test_old_results_cannot_be_silently_resumed_with_new_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = MODULE.parse_args(['--mode', 'tool_only', '--output-root', directory])
            (root / 'shard_0').mkdir()
            saved = root / 'shard_0/vstar.checkpoint.jsonl'
            saved.write_text('{}\n')
            with self.assertRaisesRegex(ValueError, 'new output directory'):
                MODULE.validate_resume_protocol(args)
            for override in ({'tool_prompt_protocol': 'ada_native_tools'},
                             {'tool_parser_sha256': 'old'},
                             {'crop_coordinate_mode': 'other'}):
                manifest = {
                    'tool_prompt_protocol': args.tool_prompt_protocol,
                    'crop_coordinate_mode': args.crop_coordinate_mode,
                    'tool_parser_sha256': MODULE.tool_parser_sha256(), **override,
                }
                (root / 'run_manifest.json').write_text(json.dumps(manifest))
                with self.assertRaisesRegex(ValueError, 'new output directory'):
                    MODULE.validate_resume_protocol(args)
            self.assertEqual(saved.read_text(), '{}\n')

    def test_unlimited_tool_flag_is_explicit_and_preserves_image_budget(self):
        args = MODULE.parse_args(['--mode', 'unified', '--output-root', '/tmp/unlimited-test',
                                  '--unlimited-tool-calls'])
        cfg = MODULE.build_shard_config(args, 0, Path('/tmp/unlimited-test/shard_0'))
        self.assertTrue(cfg['model_args']['unlimited_tool_calls'])
        self.assertEqual(cfg['model_args']['max_rounds'], 0)
        self.assertEqual(cfg['model_args']['model_args']['max_internal_image_rounds'], 3)

    def test_default_tool_budget_is_twelve_rounds(self):
        args = MODULE.parse_args(['--mode', 'tool_only', '--output-root', '/tmp/limited-test'])
        cfg = MODULE.build_shard_config(args, 0, Path('/tmp/limited-test/shard_0'))
        self.assertFalse(cfg['model_args']['unlimited_tool_calls'])
        self.assertEqual(cfg['model_args']['max_rounds'], 12)

    def test_tool_budget_is_overridable_and_recorded_in_the_manifest(self):
        args = MODULE.parse_args(['--mode', 'tool_only', '--output-root', '/tmp/limited-test',
                                  '--max-tool-rounds', '20'])
        cfg = MODULE.build_shard_config(args, 0, Path('/tmp/limited-test/shard_0'))
        self.assertEqual(cfg['model_args']['max_rounds'], 20)

    def test_budget_can_never_silently_become_the_unlimited_sentinel(self):
        # max_rounds == 0 means "no budget" to the evaluator, so a 0 here must
        # be rejected rather than quietly disabling every termination rule.
        for argv in (['--max-tool-rounds', '0'], ['--max-tool-rounds', '-1']):
            with self.assertRaises(SystemExit):
                MODULE.parse_args(['--mode', 'tool_only', '--output-root',
                                   '/tmp/limited-test', *argv])

    def test_budget_and_unlimited_cannot_both_be_requested(self):
        with self.assertRaises(SystemExit):
            MODULE.parse_args(['--mode', 'tool_only', '--output-root', '/tmp/limited-test',
                               '--max-tool-rounds', '20', '--unlimited-tool-calls'])

    def make_args(self, mode="tool_only"):
        return argparse.Namespace(
            mode=mode,
            tasks=["vstar"],
            num_shards=2,
            max_samples=4,
            batch_size=1,
            base_model_path=Path("/models/base"),
            checkpoint=Path(f"/models/{mode}"),
            max_memory_per_gpu="76GiB",
            tool_prompt_protocol="unified",
            crop_coordinate_mode=CROP_COORDINATE_MODE_ABSOLUTE,
            tool_selection=["Crop"],
            verbosity="INFO",
        )

    def test_tool_and_unified_default_to_training_time_crop_surface(self):
        expected = "Crop"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for mode in ("tool_only", "unified"):
                config = MODULE.build_shard_config(
                    self.make_args(mode), 0, root / mode / "shard_0"
                )
                self.assertEqual(config["task_args"]["tool_selection"], expected)
                self.assertIsNone(config["script_args"]["controller_addr"])
                self.assertTrue(
                    config["model_args"]["model_args"]["cpu_stage_single_gpu"]
                )
                self.assertEqual(
                    config["model_args"]["model_args"]["crop_coordinate_mode"],
                    CROP_COORDINATE_MODE_ABSOLUTE,
                )

    def test_relative_mode_is_forwarded_to_each_model_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.make_args()
            args.crop_coordinate_mode = CROP_COORDINATE_MODE_RELATIVE
            config = MODULE.build_shard_config(
                args, 0, Path(directory) / "shard_0"
            )
        self.assertEqual(
            config["model_args"]["model_args"]["crop_coordinate_mode"],
            CROP_COORDINATE_MODE_RELATIVE,
        )

    def test_checked_in_tool_configs_use_training_time_crop_surface(self):
        expected_line = "tool_selection: Crop"
        config_root = (
            REPO_ROOT
            / "AdaReasoner/tool_server/tf_eval/examples/configs/visual_search"
        )
        for name in (
            "tool_only_full.yaml",
            "tool_only_parity.yaml",
            "unified_full.yaml",
            "unified_parity.yaml",
        ):
            lines = [line.strip() for line in (config_root / name).read_text().splitlines()]
            self.assertIn(expected_line, lines, name)

    def test_shards_have_isolated_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.make_args()
            first = MODULE.build_shard_config(args, 0, root / "shard_0")
            second = MODULE.build_shard_config(args, 1, root / "shard_1")
            self.assertEqual(first["task_args"]["num_shards"], 2)
            self.assertEqual(first["task_args"]["shard_index"], 0)
            self.assertEqual(second["task_args"]["shard_index"], 1)
            self.assertNotEqual(
                first["task_args"]["save_to_ckpt"]["vstar"],
                second["task_args"]["save_to_ckpt"]["vstar"],
            )

    def test_configs_are_json_serializable(self):
        with tempfile.TemporaryDirectory() as directory:
            config = MODULE.build_shard_config(
                self.make_args("unified"), 1, Path(directory) / "shard_1"
            )
            json.dumps(config)

    def test_legacy_grounding_normalizes_to_canonical_crop(self):
        normalized = normalize_legacy_grounding_tool_call(
            {
                "id": "call_001",
                "name": "grounding",
                "parameters": {
                    "bbox_2d": [0.1, 0.2, 0.5, 0.8],
                    "source": "original_image",
                },
            },
            image_sizes={"img_1": (200, 100)},
        )
        self.assertEqual(normalized["name"], "Crop")
        self.assertEqual(normalized["normalized_from"], "grounding")
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_1", "coordinates": "[20,20,100,80]"},
        )

    def test_legacy_grounding_maps_observation_to_image_history(self):
        normalized = normalize_legacy_grounding_tool_call(
            {
                "name": "grounding",
                "parameters": {
                    "bbox_2d": [0.0, 0.0, 1.0, 1.0],
                    "source": "observation_1",
                },
            },
            image_sizes={"img_1": (200, 100), "img_2": (80, 40)},
        )
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_2", "coordinates": "[0,0,80,40]"},
        )

    def test_relative_crop_uses_referenced_original_image_size(self):
        normalized = normalize_crop_tool_call(
            {
                "id": "call_001",
                "name": "Crop",
                "parameters": {
                    "image": "img_1",
                    "coordinates": "[0.85,0.75,0.95,0.9]",
                },
            },
            image_sizes={"img_1": (1933, 1500)},
            coordinate_mode=CROP_COORDINATE_MODE_RELATIVE,
        )
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_1", "coordinates": "[1643,1125,1836,1350]"},
        )
        self.assertEqual(
            normalized["coordinate_conversion"]["source_image_size"],
            {"width": 1933, "height": 1500},
        )

    def test_relative_crop_uses_recursive_img_2_size(self):
        normalized = normalize_crop_tool_call(
            {
                "name": "Crop",
                "parameters": {
                    "image": "img_2",
                    "coordinates": [0.25, 0.1, 0.75, 0.9],
                },
            },
            image_sizes={"img_1": (1933, 1500), "img_2": (200, 100)},
            coordinate_mode=CROP_COORDINATE_MODE_RELATIVE,
        )
        self.assertEqual(
            normalized["parameters"],
            {"image": "img_2", "coordinates": "[50,10,150,90]"},
        )

    def test_absolute_mode_leaves_canonical_crop_unchanged(self):
        call = {
            "name": "Crop",
            "parameters": {
                "image": "img_1",
                "coordinates": "[20,20,100,80]",
            },
        }
        self.assertIs(
            normalize_crop_tool_call(
                call,
                image_sizes={"img_1": (200, 100)},
                coordinate_mode=CROP_COORDINATE_MODE_ABSOLUTE,
            ),
            call,
        )

    def test_relative_crop_rejects_out_of_range_coordinates(self):
        with self.assertRaisesRegex(ValueError, "must satisfy"):
            normalize_crop_tool_call(
                {
                    "name": "Crop",
                    "parameters": {
                        "image": "img_1",
                        "coordinates": "[0.8,0.7,1.2,0.9]",
                    },
                },
                image_sizes={"img_1": (200, 100)},
                coordinate_mode=CROP_COORDINATE_MODE_RELATIVE,
            )


class RolloutSpeedOptionTest(unittest.TestCase):
    SPEED = ["--batched-generation", "--fast-decode", "graphs", "--context-cache-gib", "8", "--fast-draw", "fused"]

    def parse(self, directory, *extra, mode="unified"):
        return MODULE.parse_args(["--mode", mode, "--output-root", directory, *extra])

    def test_speed_options_reach_each_model_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.parse(directory, *self.SPEED)
            self.assertEqual(MODULE.generation_batching(args),
                             {"batched_generation": True, "fast_decode": "graphs", "context_cache_gib": 8.0})
            self.assertEqual(MODULE.drawing_record(args), {"fast_draw": "fused"})
            config = MODULE.build_shard_config(args, 1, Path(directory) / "shard_1")
            model_args = config["model_args"]["model_args"]
            self.assertEqual((model_args["fast_decode"], model_args["context_cache_gib"], model_args["fast_draw"]),
                             ("graphs", 8.0, "fused"))
            json.dumps(config)

    def test_every_fast_draw_level_is_accepted(self):
        tree = ast.parse((REPO_ROOT / "ThinkMorph/modeling/bagel/fast_draw.py").read_text())  # it imports torch
        levels = next(ast.literal_eval(node.value) for node in tree.body
                      if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "FAST_DRAW_LEVELS")
        with tempfile.TemporaryDirectory() as directory:
            for level in levels:
                with self.subTest(level=level):
                    args = self.parse(directory, "--fast-draw", level)
                    self.assertEqual(MODULE.drawing_record(args), {"fast_draw": level})

    def test_without_them_the_model_arguments_are_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.parse(directory)
            self.assertEqual(MODULE.drawing_record(args), {})
            self.assertEqual(MODULE.drawing_record(argparse.Namespace()), {})
            model_args = MODULE.build_shard_config(args, 0, Path(directory) / "shard_0")["model_args"]["model_args"]
            self.assertFalse({"batched_generation", "fast_decode", "context_cache_gib", "fast_draw"} & set(model_args))

    def test_they_are_rejected_without_their_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode, extra in (
                ("unified", ["--fast-decode", "lean"]),
                ("unified", ["--batched-generation", "--fast-decode", "nosync"]),
                ("unified", ["--context-cache-gib", "8"]),
                ("unified", ["--batched-generation", "--context-cache-gib", "0"]),
                ("unified", ["--fast-draw", "lean"]),
                ("tool_only", ["--fast-draw", "nosync"]),
            ):
                with self.subTest(mode=mode, extra=extra), self.assertRaises(SystemExit):
                    self.parse(directory, *extra, mode=mode)

    def test_a_run_resumes_only_with_the_context_cache_it_started_with(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "shard_0").mkdir()
            (root / "shard_0/vstar.checkpoint.jsonl").write_text("{}\n")
            for recorded, extra, resumes in (
                ({}, [], True),
                ({"context_cache_gib": 8.0}, ["--context-cache-gib", "8"], True),
                ({}, ["--context-cache-gib", "8"], False),
                ({"context_cache_gib": 8.0}, [], False),
                ({"context_cache_gib": 8.0}, ["--context-cache-gib", "4"], False),
            ):
                args = self.parse(directory, "--batched-generation", *extra)
                (root / "run_manifest.json").write_text(json.dumps({
                    "tool_prompt_protocol": args.tool_prompt_protocol,
                    "crop_coordinate_mode": args.crop_coordinate_mode,
                    "tool_parser_sha256": MODULE.tool_parser_sha256(),
                    "decoding": MODULE.decoding_record(args),
                    **recorded,
                }))
                with self.subTest(recorded=recorded, extra=extra):
                    if resumes:
                        MODULE.validate_resume_protocol(args)
                    else:
                        with self.assertRaisesRegex(ValueError, "context_cache_gib"):
                            MODULE.validate_resume_protocol(args)


if __name__ == "__main__":
    unittest.main()
